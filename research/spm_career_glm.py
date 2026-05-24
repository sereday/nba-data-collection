"""
Predicts combined_rating from career box-score stats using H2O GLM with WLS
(weights = 1/combined_se^2, lambda=0, compute_p_values=True).
Saves model coefficients to results/spm_career_glm_coefs.csv and predicted ratings for all
players in career_stats to results/spm_career_glm_career_scores.csv.

Usage:
    python research/spm_career_glm.py
    python research/spm_career_glm.py --gpm results/gpm_results_custom.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

PREDICTORS = [
    # Per-36 production
    "FGM_36", "FGA_36", "FTM_36", "FTA_36", "FG3M_36", "FG3A_36",
    "PTS_36", "REB_36", "AST_36", "STL_36", "BLK_36", "TOV_36", "PF_36",
    # Per-game production
    "career_ppg", "career_rpg", "career_apg", "career_spg", "career_bpg", "career_mpg",
    # Volume
    "ln_career_gp",
    # Counterpart per-game stats
    "cntr_MIN_pg", "cntr_FGM_pg", "cntr_FGA_pg", "cntr_FG3M_pg", "cntr_FG3A_pg",
    "cntr_FTM_pg", "cntr_FTA_pg", "cntr_OREB_pg", "cntr_DREB_pg", "cntr_REB_pg",
    "cntr_AST_pg", "cntr_STL_pg", "cntr_BLK_pg", "cntr_TOV_pg", "cntr_PF_pg",
    "cntr_PTS_pg", "cntr_PLUS_MINUS_pg",
]


def load_data(gpm_path: Path) -> pd.DataFrame:
    gpm = pd.read_csv(gpm_path)
    career = pd.read_csv(ROOT / "data" / "career_stats.csv")

    career["PLAYER_ID"] = career["PLAYER_ID"].astype(str)
    gpm["player_id"] = gpm["player_id"].astype(str)

    merged = gpm.merge(career, left_on="player_id", right_on="PLAYER_ID", how="left", suffixes=("", "_career"))
    for col in PREDICTORS:
        if col not in merged.columns and f"{col}_career" in merged.columns:
            merged[col] = merged[f"{col}_career"]

    merged["ln_career_gp"] = np.log(merged["career_gp"].clip(lower=1))

    before = len(merged)
    merged = merged.dropna(subset=["combined_rating", "combined_se"])
    merged = merged[merged["combined_se"] > 0]
    print(f"Dropped {before - len(merged)} rows with null/zero combined_se or combined_rating")
    print(f"Merged dataset: {len(merged)} players")
    return merged


def run_glm(df: pd.DataFrame):
    try:
        import h2o
        from h2o.estimators import H2OGeneralizedLinearEstimator
    except ImportError:
        raise ImportError("h2o not installed — pip install h2o (requires Java 8+)")

    try:
        import psutil
        mem_gb = int(psutil.virtual_memory().total / 1024**3 * 0.75)
        h2o.init(max_mem_size=f"{mem_gb}g", nthreads=-1)
    except Exception as e:
        raise RuntimeError(f"H2O init failed: {e}")

    present = [p for p in PREDICTORS if p in df.columns]
    missing_cols = [p for p in PREDICTORS if p not in df.columns]
    if missing_cols:
        print(f"  Predictors not in data: {missing_cols}")

    model_df = df[present + ["combined_rating", "combined_se"]].copy()
    for col in present:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")
    model_df = model_df.dropna(subset=present)
    model_df["_weight"] = 1.0 / model_df["combined_se"].astype(float) ** 2

    print(f"  Fitting on {len(model_df)} players, {len(present)} predictors")

    h2o_frame = h2o.H2OFrame(model_df[present + ["combined_rating", "_weight"]])
    glm = H2OGeneralizedLinearEstimator(
        family="gaussian",
        lambda_=0,
        compute_p_values=True,
        remove_collinear_columns=True,
    )
    glm.train(x=present, y="combined_rating", weights_column="_weight", training_frame=h2o_frame)

    coef_df = glm.coef_with_p_values().as_data_frame()
    coef_df = coef_df.rename(columns={"names": "name"})

    r2 = glm.r2()
    n = len(model_df)
    k = len(present)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)

    return glm.coef(), coef_df, present, {"r2": r2, "adj_r2": adj_r2, "n": n}


def save_coefs(coef_df: pd.DataFrame, model_stats: dict, out_path: Path) -> None:
    out = coef_df.rename(columns={
        "name":         "predictor",
        "coefficients": "coefficient",
        "std_error":    "std_error",
        "z_value":      "z_stat",
        "p_value":      "p_value",
    }).copy()

    # Confidence intervals from z-scores (lambda=0, so no regularization bias)
    if "std_error" in out.columns:
        out["ci_lower"] = out["coefficient"] - 1.96 * out["std_error"]
        out["ci_upper"] = out["coefficient"] + 1.96 * out["std_error"]

    out = out.sort_values("p_value").round(6)
    out_path.parent.mkdir(exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"\nCoefficients saved -> {out_path}")
    print(f"\n{'Predictor':<25} {'Coef':>10} {'SE':>10} {'p-value':>10}")
    print("-" * 60)
    for _, row in out.iterrows():
        sig = "***" if row.p_value < 0.001 else "**" if row.p_value < 0.01 else "*" if row.p_value < 0.05 else ""
        print(f"{row.predictor:<25} {row.coefficient:>10.4f} {row.std_error:>10.4f} {row.p_value:>10.4f} {sig}")

    print(f"\nR2: {model_stats['r2']:.4f}  |  Adj R2: {model_stats['adj_r2']:.4f}  |  N: {model_stats['n']}")


def score_career(coef_dict: dict, predictors: list[str], gpm_path: Path, out_path: Path) -> None:
    career = pd.read_csv(ROOT / "data" / "career_stats.csv")
    career["PLAYER_ID"] = career["PLAYER_ID"].astype(str)
    career["ln_career_gp"] = np.log(career["career_gp"].clip(lower=1))

    gpm = pd.read_csv(gpm_path)
    gpm["player_id"] = gpm["player_id"].astype(str)
    actual_cols = ["player_id"] + [c for c in ("combined_rating", "combined_se") if c in gpm.columns]
    gpm_deduped = gpm[actual_cols].drop_duplicates("player_id")
    career = career.merge(gpm_deduped, left_on="PLAYER_ID", right_on="player_id", how="left")

    score_df = career[["PLAYER_ID", "PLAYER_NAME"]].copy()
    for col in predictors:
        score_df[col] = pd.to_numeric(career.get(col), errors="coerce")

    intercept = coef_dict.get("Intercept", 0.0)

    def _partial_predict(row):
        val = intercept
        for p in predictors:
            if not pd.isna(row[p]):
                val += coef_dict[p] * row[p]
        return val

    score_df["predicted_rating"] = score_df.apply(_partial_predict, axis=1)
    score_df["n_missing_predictors"] = score_df[predictors].isna().sum(axis=1)

    n_partial = (score_df["n_missing_predictors"] > 0).sum()
    if n_partial:
        print(f"  {n_partial} players scored with partial predictors (missing features contribute 0)")

    actual_present = [c for c in ("combined_rating", "combined_se") if c in career.columns]
    out = career[["PLAYER_ID", "PLAYER_NAME"] + actual_present].merge(
        score_df[["PLAYER_ID", "predicted_rating", "n_missing_predictors"]], on="PLAYER_ID", how="left"
    )

    out = out.sort_values("predicted_rating", ascending=False).round(4)
    out_path.parent.mkdir(exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"\nCareer scores saved -> {out_path}  ({len(out)} players)")
    print(out.head(10).to_string(index=False))


def main(gpm_path: Path) -> None:
    print(f"GPM file: {gpm_path}")
    df = load_data(gpm_path)
    coef_dict, coef_df, predictors, model_stats = run_glm(df)
    save_coefs(coef_df, model_stats, ROOT / "results" / "spm_career_glm_coefs.csv")
    score_career(coef_dict, predictors, gpm_path, ROOT / "results" / "spm_career_glm_career_scores.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpm",
        default=str(ROOT / "results" / "gpm_results_all_players_noprior.csv"),
        help="Path to GPM results CSV",
    )
    args = parser.parse_args()
    main(Path(args.gpm))

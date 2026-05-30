import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from config import get_output_directory, get_output_format, load_dataframe

_ROOT = Path(__file__).resolve().parent.parent


def _run_rapm_validate(job: dict, results: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rapm_path = _ROOT / "data" / "rapm_30y.csv"
    if not rapm_path.exists():
        print(f"  RAPM validation skipped: {rapm_path} not found (run: python research/rapm_import.py)")
        return results.copy(), {}

    threshold = float(job.get("rapm_signal_threshold", 0.53))
    rapm = pd.read_csv(rapm_path)

    # Select xRAPM metrics and standard errors
    cols_to_keep = [
        "name_match_id", "offense", "offense_se", 
        "defense", "defense_se", "total", "total_se"
    ]
    rapm = rapm[rapm["name_signal"] > threshold][
        [c for c in cols_to_keep if c in rapm.columns]
    ].copy()
    
    rapm["player_id"] = rapm["name_match_id"].astype(str)
    rapm = rapm.rename(columns={
        "offense": "rapm_offense", "offense_se": "rapm_offense_se",
        "defense": "rapm_defense", "defense_se": "rapm_defense_se",
        "total": "rapm_total", "total_se": "rapm_total_se"
    })

    merged = results.copy()
    merged["player_id"] = merged["player_id"].astype(str)
    merged = merged.merge(rapm.drop(columns=["name_match_id"]), on="player_id", how="left")

    matched = merged.dropna(subset=["rapm_total"])
    metrics = {}
    if len(matched) > 0:
        for gpm_col, key in [
            ("offensive_rating", "offense"),
            ("defensive_rating", "defense"),
            ("combined_rating",  "total"),
        ]:
            diff = matched[gpm_col] - matched[f"rapm_{key}"]
            metrics[f"rmse_{key}"] = round(float((diff ** 2).mean() ** 0.5), 4)
            metrics[f"corr_{key}"] = round(float(matched[gpm_col].corr(matched[f"rapm_{key}"])), 4)
        metrics["n_players_matched"] = int(len(matched))

    print(f"  RAPM validation: {len(matched)}/{len(results)} matched (signal > {threshold})")
    return merged, metrics


SPOTLIGHT_PLAYERS = {
    "MJ":  "Michael Jordan",
    "OR":  "Oscar Robertson",
    "NJ":  "Nikola Jokic",
    "GM":  "George Mikan",
    "LJ":  "LeBron James",
    "KG":  "Kevin Garnett",
    "DR":  "David Robinson",
    "KAJ": "Kareem Abdul-Jabbar",
    "KD":  "Kevin Duckworth",
    "RM":  "Ron Mercer",
    "HW":  "Hakim Warrick",
    "PM":  "Pete Maravich",
    "JW":  "James Wiseman",
}


def _lookup_spotlight(merged: pd.DataFrame) -> dict:
    if "player_name" not in merged.columns:
        return {}
    name_col = merged["player_name"].fillna("").str.lower()
    out = {}
    for _initials, full_name in SPOTLIGHT_PLAYERS.items():
        mask = name_col == full_name.lower()
        row = merged[mask]
        key = full_name.replace(" ", "_")
        out[key] = round(float(row["combined_rating"].iloc[0]), 4) if not row.empty else None
    return out


def _extract_glm_actual_params(glm, glm_kwargs: dict, metrics: dict) -> None:
    actual = getattr(glm, "actual_params", {})
    for key, metric_name in [("lambda", "glm_lambda_actual"), ("alpha", "glm_alpha_actual")]:
        val = actual.get(key)
        if val is not None:
            v = val[0] if isinstance(val, list) else float(val)
            metrics[metric_name] = round(float(v), 6)


def _migrate_top10_history(history_path) -> None:
    """Normalise spotlight columns: strip 'spotlight.' prefix, drop duplicates."""
    df = pd.read_csv(history_path)
    df.columns = [c.strip() for c in df.columns]

    # Step 1: rename old initials → full names (spotlight.MJ → spotlight.Michael_Jordan)
    initials_rename = {f"spotlight.{init}": f"spotlight.{name.replace(' ', '_')}"
                       for init, name in SPOTLIGHT_PLAYERS.items()}
    df = df.rename(columns={old: new for old, new in initials_rename.items()
                             if old in df.columns and new not in df.columns})

    # Step 2: strip 'spotlight.' prefix; if bare name already exists, drop the prefixed duplicate
    prefixed = [c for c in df.columns if c.startswith("spotlight.")]
    drop, rename = [], {}
    for col in prefixed:
        bare = col[len("spotlight."):]
        if bare in df.columns:
            drop.append(col)
        else:
            rename[col] = bare
    if drop or rename:
        df = df.drop(columns=drop).rename(columns=rename)
        df.to_csv(history_path, index=False)
        print(f"  Migrated spotlight columns: stripped prefix from {len(rename)}, "
              f"dropped {len(drop)} duplicate(s)")


def _append_top10_history(summary: dict, run_id: str) -> None:
    results_dir = _ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    history_path = results_dir / "top10_history.csv"

    if history_path.exists():
        _migrate_top10_history(history_path)

    row = {
        "run_id":        run_id,
        "run_name":      summary.get("run_name", ""),
        "run_timestamp": summary.get("run_timestamp", ""),
    }
    row.update({f"param.{k}": v for k, v in summary.get("params", {}).items()})
    row.update({f"metric.{k}": v for k, v in summary.get("metrics", {}).items()})
    row.update(summary.get("spotlight", {}))
    for i, player in enumerate(summary.get("top10_combined", []), 1):
        row[f"gpm_{i}"] = player.get("player_name")

    new_df = pd.DataFrame([row])
    if history_path.exists():
        existing = pd.read_csv(history_path)
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined.to_csv(history_path, index=False)
    else:
        new_df.to_csv(history_path, index=False)
    print(f"  Top-10 history appended → {history_path}")


def _build_run_summary(job: dict, merged: pd.DataFrame, metrics: dict) -> dict:
    GLM_TRACK = ["family", "max_active_predictors",
                 "offset_column", "weights_column", "beta_constraints"]
    glm_kwargs = job.get("glm_kwargs", {})

    default_track = ["min_threshold", "feature_type", "min_games", "min_total_games",
                     "off_def_split", "ptdiff_type", "ptdiff_exponent", "pace_adjustment",
                     "season_start", "season_end", "rapm_signal_threshold"]
    extra_track = job.get("mlflow_track_params", [])
    params = {k: job.get(k) for k in dict.fromkeys(default_track + extra_track)}
    params.update({f"glm_{k}": glm_kwargs.get(k) for k in GLM_TRACK})

    has_name = "player_name" in merged.columns
    has_mpg = "career_mpg" in merged.columns
    top10 = merged.nlargest(10, "combined_rating")[
        ["player_id", "offensive_rating", "defensive_rating", "combined_rating"]
        + (["player_name"] if has_name else [])
        + (["career_mpg"] if has_mpg else [])
    ].copy()
    if not has_name:
        top10["player_name"] = top10["player_id"]
    else:
        top10["player_name"] = top10["player_name"].fillna(top10["player_id"])

    if "career_mpg" in merged.columns:
        corr_df = merged[["combined_rating", "career_mpg"]].dropna()
        if len(corr_df) > 1:
            metrics["corr_combined_career_mpg"] = round(float(corr_df["combined_rating"].corr(corr_df["career_mpg"])), 4)

    spotlight = _lookup_spotlight(merged)

    summary = {
        "run_timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "params":         params,
        "metrics":        metrics,
        "spotlight":      spotlight,
        "top10_combined": top10[
            ["player_id", "player_name", "offensive_rating", "defensive_rating", "combined_rating"]
            + (["career_mpg"] if has_mpg else [])
        ].round(4).to_dict(orient="records"),
    }

    results_dir = _ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    rows = (
        [{"key": f"params.{k}",   "value": v} for k, v in params.items()]
        + [{"key": f"metrics.{k}", "value": v} for k, v in metrics.items()]
        + [{"key": f"spotlight.{k}", "value": v} for k, v in spotlight.items()]
        + [{"key": f"top10.{i+1}.{k}", "value": v}
           for i, p in enumerate(summary["top10_combined"])
           for k, v in p.items()]
    )
    pd.DataFrame(rows).to_csv(results_dir / "run_summary.csv", index=False)
    print(f"  Run summary saved → {results_dir}/run_summary.json/.csv")
    return summary


def _log_to_mlflow(job: dict, summary: dict) -> str | None:
    try:
        import mlflow
    except ImportError:
        print("  MLflow not installed — skipping (pip install mlflow)")
        return None

    tracking_uri = job.get("mlflow_tracking_uri")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    try:
        mlflow.set_experiment(job.get("mlflow_experiment", "nba-gpm"))
    except Exception as e:
        if "out-of-date database schema" in str(e) and tracking_uri:
            import subprocess
            print("  MLflow schema out of date — attempting upgrade...")
            result = subprocess.run(["mlflow", "db", "upgrade", tracking_uri], capture_output=True, text=True)
            if result.returncode != 0:
                # Migration chain broken (old revision unknown) — reset the db
                import re as _re
                db_path = _re.sub(r"^sqlite:///", "", tracking_uri)
                if db_path and not db_path.startswith("http"):
                    import os as _os
                    _os.rename(db_path, db_path + ".old")
                    print(f"  MLflow upgrade failed — reset {db_path} (old copy kept as .old)")
            mlflow.set_experiment(job.get("mlflow_experiment", "nba-gpm"))
        else:
            raise

    p = summary.get("params", {})
    custom_name = job.get("run_name", "").strip()
    if custom_name:
        existing = [r.info.run_name for r in mlflow.search_runs(
            experiment_names=[job.get("mlflow_experiment", "nba-gpm")],
            output_format="list",
        )] if mlflow.search_runs else []
        run_name = (
            f"{custom_name} ({datetime.now().strftime('%m-%d %H:%M')})"
            if custom_name in existing else custom_name
        )
    else:
        run_name = (
            f"{p.get('season_start', '?')}→{p.get('season_end', '?')} | "
            f"{p.get('feature_type', '?')}={p.get('min_threshold', '?')} | "
            f"min_g={p.get('min_games', '?')} | "
            f"{p.get('glm_family', '?')}"
        )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v) if v is not None else "null"
                           for k, v in summary.get("params", {}).items()})

        # RAPM validation metrics + numeric params for evaluation comparison
        rapm_metrics = {k: float(v) for k, v in summary.get("metrics", {}).items()
                        if isinstance(v, (int, float))}
        # Always-present numeric params
        always_numeric = ["glm_max_active_predictors", "min_games", "min_threshold",
                          "off_def_split", "pace_adjustment"]
        # Nullable GLM params — log -1 when null so the column always appears in evaluation view
        nullable_glm = ["glm_lambda_", "glm_alpha", "glm_offset_column",
                        "glm_beta_constraints", "glm_weights_column"]
        params_dict = summary.get("params", {})
        param_metrics = {}
        for k in always_numeric:
            if params_dict.get(k) is not None:
                param_metrics[k] = float(params_dict[k])
        for k in nullable_glm:
            param_metrics[k] = float(params_dict[k]) if params_dict.get(k) is not None else -1.0
        all_metrics = {**rapm_metrics, **param_metrics}
        if all_metrics:
            mlflow.log_metrics(all_metrics)

        # glm_family is a string — log as tag so it appears in the runs list
        glm_family = params_dict.get("glm_family")
        if glm_family:
            mlflow.set_tag("glm_family", str(glm_family))

        # Spotlight players
        spotlight = summary.get("spotlight", {})
        if spotlight:
            mlflow.log_metrics({k: float(v) for k, v in spotlight.items() if v is not None})

        for rel in ["results/gpm_results.csv", "results/run_summary.json", "results/run_summary.csv"]:
            path = _ROOT / rel
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path=rel.split("/")[0])

        run_id = mlflow.active_run().info.run_id

    tracking_uri_display = mlflow.get_tracking_uri()
    print(f"  MLflow run: {run_id}")
    print(f"  View: mlflow ui --backend-store-uri {tracking_uri_display}  → http://localhost:5000")
    return run_id



def _parse_min_float(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if ":" in s:
        try:
            return int(s.split(":")[0]) + int(s.split(":")[1]) / 60.0
        except (ValueError, IndexError):
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _compute_player_prior_features(player_df: pd.DataFrame, prior_features: list,
                                    mpg_cap: float, gp_cap: int) -> pd.DataFrame:
    """Aggregate player game logs → per-player prior features (lnoddMPG, ln_gp)."""
    df = player_df.copy()
    min_col = "MIN_filled" if "MIN_filled" in df.columns else "MIN"
    df["_min_f"] = df[min_col].apply(_parse_min_float)

    agg = df.groupby("PLAYER_ID").agg(
        career_gp=("GAME_ID", "nunique"),
        total_min=("_min_f", "sum"),
    ).reset_index()

    career_mpg = (agg["total_min"] / agg["career_gp"].clip(lower=1)).clip(upper=mpg_cap)
    mpg_safe = career_mpg.clip(lower=0.1, upper=mpg_cap - 0.1)
    agg["lnoddMPG"] = np.log(mpg_safe / (48.5 - mpg_safe))

    if "ln_gp" in prior_features:
        agg["ln_gp"] = np.log(agg["career_gp"].clip(lower=1, upper=gp_cap))

    agg["PLAYER_ID"] = agg["PLAYER_ID"].astype(str)
    return agg


def _build_prior_offset(job: dict, design_df: pd.DataFrame, player_df: pd.DataFrame,
                         h2o, H2OGeneralizedLinearEstimator) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Train a player-level prior GLM (lnoddMPG → combined_rating) on an external results
    file, score current-run players, then assemble a per-game pm_pred_offset column.

    Prior training: fits prior features against combined_rating from prior_file.
    Prior scoring: applies fitted coefficients (no intercept) to current-run player features.
    Offset assembly: per-game offset = Σ(PM_pred × design_value) via matrix multiply.

    Returns (design_df with 'pm_pred_offset' column, scored current-player DataFrame).
    """
    prior_features = job.get("prior_features", ["lnoddMPG"])
    mpg_cap = float(job.get("prior_mpg_cap", 30))
    gp_cap = int(job.get("prior_gp_cap", 400))
    off_def_split = bool(job.get("off_def_split", True))
    prior_file = job.get("prior_file", "gpm_results_all_players_noprior.csv")

    if off_def_split:
        print("  Prior offset not yet implemented for off_def_split=True — skipping")
        return design_df, None

    prior_path = Path(prior_file) if os.path.isabs(prior_file) else _ROOT / "results" / prior_file
    if not prior_path.exists():
        raise RuntimeError(f"Prior file not found: {prior_path} — set prior_file in job_request.json")

    print(f"  Prior offset: file={prior_path.name}, features={prior_features}, mpg_cap={mpg_cap}, gp_cap={gp_cap}")

    # --- load and prepare prior training data ---
    with open(prior_path) as _f:
        _lines = _f.readlines()
    _header_row = next((i for i, l in enumerate(_lines) if "player_id" in l), 0)
    prior_file_df = pd.read_csv(prior_path, skiprows=_header_row)
    for col in ("player_id", "career_mpg", "combined_rating"):
        if col not in prior_file_df.columns:
            raise RuntimeError(f"Prior file missing required column '{col}': {prior_path}")

    mpg = prior_file_df["career_mpg"].clip(lower=0.1, upper=mpg_cap - 0.1)
    prior_file_df["lnoddMPG"] = np.log(mpg / (48.5 - mpg))

    if "ln_gp" in prior_features:
        gp_col = next((c for c in ("career_gp", "games_played", "qualified_games")
                       if c in prior_file_df.columns), None)
        if gp_col:
            prior_file_df["ln_gp"] = np.log(prior_file_df[gp_col].clip(lower=1, upper=gp_cap))
        else:
            print("  WARNING: ln_gp requested but no GP column found in prior file — dropping ln_gp")

    feat_cols_used = [f for f in prior_features if f in prior_file_df.columns]
    if not feat_cols_used:
        raise RuntimeError("No prior features available in prior file — check prior_features config")

    train_df = prior_file_df[feat_cols_used + ["combined_rating"]].dropna()
    print(f"  Prior training rows: {len(train_df)}")

    # --- train intermediate GLM: prior features → combined_rating ---
    h2o_prior = h2o.H2OFrame(train_df)
    if h2o_prior["combined_rating"].isfactor()[0]:
        h2o_prior["combined_rating"] = h2o_prior["combined_rating"].asnumeric()

    prior_glm = H2OGeneralizedLinearEstimator(
        family="gaussian",
        alpha=0.0,
        lambda_=0.0,
        standardize=True,
        intercept=True,
        remove_collinear_columns=True,
    )
    print("  Training prior GLM...")
    prior_glm.train(x=feat_cols_used, y="combined_rating", training_frame=h2o_prior)

    coefs = prior_glm.coef()
    print(f"  Prior coefs: { {k: round(v, 4) for k, v in coefs.items() if k != 'Intercept'} }")

    # --- score current-run players (no intercept — keeps offset zero-centred per lineup) ---
    current_df = _compute_player_prior_features(player_df, prior_features, mpg_cap, gp_cap)
    current_df["PM_pred"] = sum(
        coefs.get(feat, 0.0) * current_df[feat]
        for feat in feat_cols_used
        if feat in current_df.columns
    )
    pm_pred_lookup = current_df.set_index("PLAYER_ID")["PM_pred"]

    # --- assemble per-game offset via matrix multiply ---
    p_cols = [c for c in design_df.columns if c.startswith("P_")]
    if not p_cols:
        raise RuntimeError("No P_ columns in design matrix — prior offset requires off_def_split=False")

    player_ids = [col[2:] for col in p_cols]

    nan_pred = current_df["PM_pred"].isna().sum()
    if nan_pred > 0:
        bad = current_df[current_df["PM_pred"].isna()]["PLAYER_ID"].tolist()
        raise RuntimeError(f"{nan_pred} players have NaN PM_pred (bad career_mpg?): {bad[:10]}")

    missing = [pid for pid in player_ids if pid not in pm_pred_lookup.index]
    if missing:
        raise RuntimeError(
            f"{len(missing)} player(s) in design matrix have no PM_pred entry "
            f"— player data may not cover all seasons in the design matrix.\n"
            f"  First missing: {missing[:10]}"
        )

    pm_pred_vector = np.array([pm_pred_lookup[pid] for pid in player_ids])
    offset = design_df[p_cols].values @ pm_pred_vector

    design_df = design_df.copy()
    design_df["pm_pred_offset"] = offset
    s = pd.Series(offset)
    print(f"  pm_pred_offset: mean={s.mean():.3f}, std={s.std():.3f}, range=[{s.min():.3f}, {s.max():.3f}]")

    return design_df, current_df


def run_gpm_stage(job) -> dict | None:
    output_dir = get_output_directory(job)
    for ext in ["parquet", "csv"]:
        design_matrix_path = os.path.join(output_dir, f"design_matrix.{ext}")
        if os.path.exists(design_matrix_path):
            break
    else:
        raise RuntimeError(f"Design matrix not found in {output_dir} — run features stage first")

    print(f"Loading design matrix from {design_matrix_path}...")

    try:
        import h2o
        from h2o.estimators import H2OGeneralizedLinearEstimator
    except ImportError:
        print("H2O is not installed. Install with: pip install h2o (also requires Java 8+)")
        return None

    try:
        import psutil
        mem_gb = int(psutil.virtual_memory().total / 1024**3 * 0.75)
        h2o.init(max_mem_size=f"{mem_gb}g")
    except Exception as e:
        print(f"Failed to initialize H2O. Ensure Java 8+ is installed and available on PATH.\nError: {e}")
        return None

    use_prior = bool(job.get("use_prior", False))
    prior_df = None

    summary = None
    try:
        if use_prior:
            print("Loading design matrix into pandas for prior computation...")
            if design_matrix_path.endswith(".parquet"):
                design_df = pd.read_parquet(design_matrix_path)
            else:
                design_df = pd.read_csv(design_matrix_path, low_memory=False)

            for stem in ("imputed_player_data", "cleaned_player_data"):
                player_prior_df = load_dataframe(output_dir / stem)
                if player_prior_df is not None:
                    break
            else:
                raise RuntimeError("No player data found for prior computation — run impute or clean stage")

            design_df, prior_df = _build_prior_offset(job, design_df, player_prior_df, h2o, H2OGeneralizedLinearEstimator)
            print("Converting to H2O frame...")
            h2o_frame = h2o.H2OFrame(design_df)
        else:
            print("Importing into H2O...")
            h2o_frame = h2o.import_file(design_matrix_path)

        off_def_split = bool(job.get("off_def_split", True))
        o_cols = [c for c in h2o_frame.columns if c.startswith("O_")]
        d_cols = [c for c in h2o_frame.columns if c.startswith("D_")]
        p_cols = [c for c in h2o_frame.columns if c.startswith("P_")]
        home_col = ["home"] if "home" in h2o_frame.columns else []
        predictors = (o_cols + d_cols + home_col) if off_def_split else (p_cols + home_col)
        response = "team_pts"

        if h2o_frame[response].isfactor()[0]:
            h2o_frame[response] = h2o_frame[response].asnumeric()

        print(f"H2OFrame: {h2o_frame.shape[0]} rows, {len(predictors)} predictors")

        raw_glm = job.get("glm_kwargs", {})
        glm_kwargs = {k: v for k, v in raw_glm.items() if not k.endswith("_note") and v is not None}
        if use_prior and "pm_pred_offset" in h2o_frame.columns:
            glm_kwargs["offset_column"] = "pm_pred_offset"
        if "season_weight" in h2o_frame.columns and "weights_column" not in glm_kwargs:
            glm_kwargs["weights_column"] = "season_weight"
            print("  Auto-wired season_weight as GLM weights_column")
        glm = H2OGeneralizedLinearEstimator(**glm_kwargs)
        print("Training GLM...")
        glm.train(x=predictors, y=response, training_frame=h2o_frame)

        if glm_kwargs.get("compute_p_values", False):
            coef_df = glm.coef_with_p_values().as_data_frame()
            coef_df = coef_df.rename(columns={"names": "name"})
        else:
            coef_df = pd.DataFrame(list(glm.coef().items()), columns=["name", "coefficients"])

        if off_def_split:
            off = coef_df[coef_df["name"].str.startswith("O_")].copy()
            off["player_id"] = off["name"].str[2:]
            off = off.rename(columns={"coefficients": "offensive_rating", "std_error": "offensive_se"})
            off = off[["player_id", "offensive_rating", "offensive_se"]]

            dff = coef_df[coef_df["name"].str.startswith("D_")].copy()
            dff["player_id"] = dff["name"].str[2:]
            dff = dff.rename(columns={"coefficients": "defensive_rating", "std_error": "defensive_se"})
            dff = dff[["player_id", "defensive_rating", "defensive_se"]]

            results = pd.merge(off, dff, on="player_id", how="outer")
            results["combined_rating"] = results["offensive_rating"] - results["defensive_rating"]
        else:
            combined = coef_df[coef_df["name"].str.startswith("P_")].copy()
            combined["player_id"] = combined["name"].str[2:]
            combined = combined.rename(columns={"coefficients": "combined_rating", "std_error": "combined_se"})
            combined["offensive_rating"] = np.nan
            combined["defensive_rating"] = np.nan
            se_cols = ["combined_se"] if "combined_se" in combined.columns else []
            results = combined[["player_id", "offensive_rating", "defensive_rating", "combined_rating"] + se_cols]

        # Join player names from source data
        for stem in ("imputed_player_data", "cleaned_player_data"):
            names_df = load_dataframe(output_dir / stem, columns=["PLAYER_ID", "PLAYER_NAME"])
            if names_df is not None:
                names_df = names_df.drop_duplicates("PLAYER_ID")
                names_df["PLAYER_ID"] = names_df["PLAYER_ID"].astype(str)
                results = results.merge(names_df, left_on="player_id", right_on="PLAYER_ID", how="left").drop(columns=["PLAYER_ID"])
                results = results.rename(columns={"PLAYER_NAME": "player_name"})
                break

        # Join games played
        gp = load_dataframe(output_dir / "player_games")
        if gp is not None:
            gp["PLAYER_ID"] = gp["PLAYER_ID"].astype(str)
            results = results.merge(gp, left_on="player_id", right_on="PLAYER_ID", how="left").drop(columns=["PLAYER_ID"])

        # Join qualified games (games meeting min_threshold)
        qg = load_dataframe(output_dir / "player_qualified_games")
        if qg is not None:
            qg["PLAYER_ID"] = qg["PLAYER_ID"].astype(str)
            results = results.merge(qg, left_on="player_id", right_on="PLAYER_ID", how="left").drop(columns=["PLAYER_ID"])

        # Join career stats (all columns)
        career = load_dataframe(output_dir / "career_stats")
        if career is not None:
            career["PLAYER_ID"] = career["PLAYER_ID"].astype(str)
            # Drop PLAYER_NAME from career if already present in results to avoid _x/_y collision
            if "player_name" in results.columns and "PLAYER_NAME" in career.columns:
                career = career.drop(columns=["PLAYER_NAME"])
            results = results.merge(career, left_on="player_id", right_on="PLAYER_ID", how="left").drop(columns=["PLAYER_ID"])

        # Join prior PM_pred per player
        if prior_df is not None and "PM_pred" in prior_df.columns:
            pm_col = prior_df[["PLAYER_ID", "PM_pred"]].copy()
            pm_col["PLAYER_ID"] = pm_col["PLAYER_ID"].astype(str)
            results = results.merge(pm_col, left_on="player_id", right_on="PLAYER_ID", how="left").drop(columns=["PLAYER_ID"])

        # Enrich with RAPM metrics
        results, metrics = _run_rapm_validate(job, results)
        _extract_glm_actual_params(glm, glm_kwargs, metrics)

        # Reorder columns: name first, then id, sorted descending by combined_rating
        name_col = ["player_name"] if "player_name" in results.columns else []
        other_cols = [c for c in results.columns if c not in name_col + ["player_id"]]
        results = results[name_col + ["player_id"] + other_cols].sort_values(
            "combined_rating", ascending=False
        ).reset_index(drop=True)

        intercept_row = coef_df[coef_df["name"] == "Intercept"]
        home_row      = coef_df[coef_df["name"] == "home"]
        if not intercept_row.empty:
            metrics["intercept"]        = round(float(intercept_row["coefficients"].values[0]), 4)
            print(f"\nIntercept: {metrics['intercept']:.4f}")
        if not home_row.empty:
            metrics["home_coefficient"] = round(float(home_row["coefficients"].values[0]), 4)
            print(f"Home coefficient: {metrics['home_coefficient']:.4f}")
        metrics["n_players"] = len(results)

        # CV metrics (only present when nfolds > 0)
        nfolds = glm_kwargs.get("nfolds", 0)
        if nfolds and int(nfolds) > 0:
            try:
                cv_m = glm.cross_validation_metrics()
                metrics["cv_rmse"] = round(float(cv_m.rmse()), 4)
                metrics["cv_r2"]   = round(float(cv_m.r2()),   4)
                metrics["cv_mae"]  = round(float(cv_m.mae()),  4)
                print(f"CV RMSE: {metrics['cv_rmse']:.4f}  R²: {metrics['cv_r2']:.4f}  MAE: {metrics['cv_mae']:.4f}")
            except Exception as e:
                print(f"  CV metrics unavailable: {e}")

        disp_name = name_col + ["player_id"]
        if off_def_split:
            print("\nTop 10 Offensive Ratings:")
            print(results.nlargest(10, "offensive_rating")[disp_name + ["offensive_rating", "offensive_se"]].to_string(index=False))
            print("\nTop 10 Defensive Ratings (lower = better at suppressing opponent scoring):")
            print(results.nsmallest(10, "defensive_rating")[disp_name + ["defensive_rating", "defensive_se"]].to_string(index=False))
            print("\nTop 10 Combined Ratings (offensive - defensive):")
            print(results.head(10)[disp_name + ["offensive_rating", "defensive_rating", "combined_rating"]].to_string(index=False))
        else:
            se_col = ["combined_se"] if "combined_se" in results.columns else []
            print("\nTop 10 Combined Ratings (signed home−road coefficient):")
            print(results.head(10)[disp_name + ["combined_rating"] + se_col].to_string(index=False))

        rapm_cols = [c for c in ["rapm_offense", "rapm_defense", "rapm_total"] if c in results.columns]
        if rapm_cols:
            matched = results.dropna(subset=["rapm_total"]).head(20)
            gp_col = ["games_played"] if "games_played" in results.columns else []
            print(f"\nGPM vs xRAPM — top 20 by GPM combined ({len(matched)} matched):")
            print(matched[disp_name + ["combined_rating"] + gp_col + rapm_cols].to_string(index=False))

        season_label = job.get("season_weight_target")
        if season_label:
            results.insert(0, "season", season_label)

        results_dir = _ROOT / "results"
        results_dir.mkdir(exist_ok=True)
        results.to_csv(results_dir / "gpm_results.csv", index=False)
        print(f"\nResults saved to {results_dir / 'gpm_results.csv'}")

        run_name = job.get("run_name", "").strip()
        if run_name:
            named_path = results_dir / f"gpm_results_{run_name}.csv"
            results.to_csv(named_path, index=False)
            print(f"  Named copy saved → {named_path}")

        summary = _build_run_summary(job, results, metrics)
        summary["run_name"] = job.get("run_name", "")
        _append_top10_history(summary, summary.get("run_timestamp", ""))
        run_id = _log_to_mlflow(job, summary)
        if run_id:
            summary["mlflow_run_id"] = run_id
            summary["mlflow_tracking_uri"] = job.get("mlflow_tracking_uri", "http://localhost:5000")

        history_path = _ROOT / "results" / "top10_history.csv"
        if history_path.exists():
            from src.sheets import push_results
            push_results(results, pd.read_csv(history_path),
                         spreadsheet_id=job.get("google_sheets_id"))

    finally:
        try:
            h2o.cluster().shutdown()
        except Exception:
            pass

    return summary

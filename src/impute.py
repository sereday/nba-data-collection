import os
import numpy as np
import pandas as pd

import glob

from config import get_output_directory, get_output_format, save_dataframe

IMPUTABLE_STATS = ["MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS"]


def _parse_min(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            return int(parts[0]) + int(parts[1]) / 60.0
        except (ValueError, IndexError):
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _load_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")
    return pd.read_csv(path, low_memory=False)


def _load_parquet_or_csv(base_path):
    parquet_path = base_path + ".parquet"
    csv_path = base_path + ".csv"
    if os.path.exists(parquet_path):
        return pd.read_parquet(parquet_path)
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path, low_memory=False)
    raise FileNotFoundError(f"Required file not found: {base_path}(.parquet|.csv)")


def _save(df, path, fmt):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fmt == "parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def _save_debug_sample(df, path, n=200):
    if df is None or df.empty:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sample = df.sample(min(n, len(df)), random_state=42)
    sample.to_csv(path, index=False)
    print(f"  Debug sample ({len(sample)} rows) → {path}")


def _save_debug_describe(df, cols, path):
    present = [c for c in cols if c in df.columns]
    if not present:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df[present].describe().to_csv(path)
    print(f"  Debug describe → {path}")


def _aggregate_logs(df, group_keys):
    df = df.copy()
    df["MIN"] = df["MIN"].apply(_parse_min)
    # 0 means minutes weren't tracked (early-era games), not that the player played 0 min
    df["MIN"] = df["MIN"].replace(0.0, np.nan)

    present_stats = [s for s in IMPUTABLE_STATS if s in df.columns]

    agg = {s: "sum" for s in present_stats}
    agg["GAME_ID"] = "count"
    count_agg = {s: lambda x: x.notna().sum() for s in present_stats}

    sums = df.groupby(group_keys, as_index=False)[present_stats + ["GAME_ID"]].agg(
        {**{s: "sum" for s in present_stats}, "GAME_ID": "nunique"}
    )
    sums = sums.rename(columns={s: f"{s}_log_sum" for s in present_stats})
    sums = sums.rename(columns={"GAME_ID": "GP_log"})

    counts = df.groupby(group_keys, as_index=False)[present_stats].agg(
        {s: lambda x: x.notna().sum() for s in present_stats}
    )
    counts = counts.rename(columns={s: f"{s}_log_count" for s in present_stats})

    merged = sums.merge(counts, on=group_keys)
    return merged, present_stats


def _load_season_stats(season_plan, data_dir, suffix, output_format):
    frames = []
    flags = []
    for season, season_type in season_plan:
        base = os.path.join(data_dir, f"{season}_{season_type}_{suffix}")
        if output_format == "parquet" and os.path.exists(base + ".parquet"):
            df = pd.read_parquet(base + ".parquet")
        elif os.path.exists(base + ".csv"):
            df = pd.read_csv(base + ".csv", low_memory=False)
        else:
            continue
        df["season"] = season
        df["season_type"] = season_type
        for col in df.columns:
            if df[col].isna().all():
                flags.append({
                    "step": f"_load_season_stats:{suffix}",
                    "file": f"{season}_{season_type}_{suffix}",
                    "season": season,
                    "season_type": season_type,
                    "column": col,
                    "issue": "all-NA column — will cause dtype FutureWarning on concat",
                })
        frames.append(df)
    if flags:
        validations_dir = os.path.join(os.path.dirname(data_dir), "validations")
        os.makedirs(validations_dir, exist_ok=True)
        flag_path = os.path.join(validations_dir, f"concat_allna_flags_{suffix}.csv")
        pd.DataFrame(flags).to_csv(flag_path, index=False)
        print(f"  Flagged {len(flags)} all-NA columns → {flag_path}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _compute_imputed(agg_df, season_stats_df, group_keys, present_stats, debug_dir=None, label=""):
    stat_cols = [s for s in present_stats if s in season_stats_df.columns]

    season_stats_clean = season_stats_df.copy()
    if "MIN" in season_stats_clean.columns:
        season_stats_clean["MIN"] = season_stats_clean["MIN"].apply(_parse_min)

    rename_season = {s: f"{s}_season" for s in stat_cols}
    rename_season["GP"] = "GP_season"
    season_stats_clean = season_stats_clean.rename(columns=rename_season)

    season_cols = group_keys + [c for c in season_stats_clean.columns if c in list(rename_season.values())]
    season_stats_clean = season_stats_clean[season_cols]

    merged = agg_df.merge(season_stats_clean, on=group_keys, how="inner")

    for s in present_stats:
        if s not in stat_cols:
            merged[f"{s}_imp"] = 0.0
            continue
        missing_stat = np.clip(merged[f"{s}_season"] - merged[f"{s}_log_sum"], 0, None)
        missing_gp = np.clip(merged["GP_season"] - merged[f"{s}_log_count"], 0, None)
        imp = np.where(missing_gp > 0, missing_stat / missing_gp.replace(0, np.nan), 0.0)
        merged[f"{s}_imp"] = imp

    # Save full intermediate before filtering — shows all components side by side
    if debug_dir:
        _save_debug_sample(merged, os.path.join(debug_dir, f"{label}_03_merged_intermediate_sample.csv"))
        imp_cols_only = [f"{s}_imp" for s in present_stats if f"{s}_imp" in merged.columns]
        _save_debug_describe(merged, imp_cols_only, os.path.join(debug_dir, f"{label}_05_imp_describe.csv"))

    imp_cols = group_keys + [f"{s}_imp" for s in present_stats if f"{s}_imp" in merged.columns]
    return merged[imp_cols]


def _apply_imputed(cleaned_df, imp_df, group_keys, present_stats):
    df = cleaned_df.merge(imp_df, on=group_keys, how="left")
    for s in present_stats:
        imp_col = f"{s}_imp"
        if imp_col not in df.columns:
            continue
        raw = df[s] if s in df.columns else pd.Series(np.nan, index=df.index)
        if s == "MIN":
            raw = pd.to_numeric(raw, errors="coerce").replace(0.0, np.nan)
        # null imp_col means player had no season stats match — leave filled null so errors are visible
        df[f"{s}_filled"] = np.where(raw.notna(), raw, df[imp_col])
    drop_cols = [f"{s}_imp" for s in present_stats if f"{s}_imp" in df.columns]
    df = df.drop(columns=drop_cols)
    return df


def _run_player_impute(season_plan, data_dir, cleaned_df, output_format):
    group_keys_agg = ["PLAYER_ID", "TEAM_ID", "season", "season_type"]
    debug_dir = os.path.join(os.path.dirname(data_dir), "debug_inspections", "impute")

    if cleaned_df is None or cleaned_df.empty:
        raise RuntimeError("cleaned_player_data is empty or missing — run clean stage first")

    agg_df, present_stats = _aggregate_logs(cleaned_df, group_keys_agg)
    _save_debug_sample(agg_df, os.path.join(debug_dir, "player_01_agg_logs_sample.csv"))
    validations_dir = os.path.join(os.path.dirname(data_dir), "validations")
    os.makedirs(validations_dir, exist_ok=True)
    agg_df.to_csv(os.path.join(validations_dir, "player_agg_logs.csv"), index=False)
    print(f"  Saved full player agg logs ({len(agg_df):,} rows) → validations/player_agg_logs.csv")

    season_stats_df = _load_season_stats(season_plan, data_dir, "player_season_stats", output_format)
    if season_stats_df.empty:
        raise RuntimeError("No player season stats loaded — check that player_season_stats files exist in the data directory")
    ext = "parquet" if output_format == "parquet" else "csv"
    _save(season_stats_df, os.path.join(data_dir, f"player_season_stats_combined.{ext}"), output_format)
    print(f"  Saved combined player season stats ({len(season_stats_df):,} rows) → data/player_season_stats_combined.{ext}")
    _save_debug_sample(season_stats_df, os.path.join(debug_dir, "player_02_season_stats_sample.csv"))

    has_team_id = season_stats_df["TEAM_ID"].notna() if "TEAM_ID" in season_stats_df.columns else pd.Series(False, index=season_stats_df.index)
    season_stats_df = season_stats_df[has_team_id]

    if season_stats_df.empty:
        raise RuntimeError("Player season stats loaded but none have a TEAM_ID — data quality issue")

    join_keys = ["PLAYER_ID", "TEAM_ID", "season", "season_type"]
    imp_df = _compute_imputed(agg_df, season_stats_df, join_keys, present_stats, debug_dir=debug_dir, label="player")
    _save_debug_sample(imp_df, os.path.join(debug_dir, "player_04_imp_values_sample.csv"))

    result = _apply_imputed(cleaned_df, imp_df, join_keys, present_stats)
    _save_debug_sample(result, os.path.join(debug_dir, "player_06_result_sample.csv"))

    save_dataframe(result, os.path.join(data_dir, "imputed_player_data"))
    print(f"Saved imputed player data → {data_dir}/imputed_player_data.parquet + .csv")


def _run_team_impute(season_plan, data_dir, output_format):
    debug_dir = os.path.join(os.path.dirname(data_dir), "debug_inspections", "impute")
    frames = []
    for season, season_type in season_plan:
        base = os.path.join(data_dir, f"{season}_{season_type}_teams")
        if output_format == "parquet" and os.path.exists(base + ".parquet"):
            df = pd.read_parquet(base + ".parquet")
        elif os.path.exists(base + ".csv"):
            df = pd.read_csv(base + ".csv", low_memory=False)
        else:
            continue
        df["season"] = season
        df["season_type"] = season_type
        frames.append(df)

    if not frames:
        raise RuntimeError("No team game log files found — check that player_season_stats files exist in the data directory")

    team_logs = pd.concat(frames, ignore_index=True)

    group_keys_agg = ["TEAM_ID", "season", "season_type"]
    agg_df, present_stats = _aggregate_logs(team_logs, group_keys_agg)
    _save_debug_sample(agg_df, os.path.join(debug_dir, "team_01_agg_logs_sample.csv"))

    season_stats_df = _load_season_stats(season_plan, data_dir, "team_season_stats", output_format)
    if season_stats_df.empty:
        raise RuntimeError("No team season stats loaded — check that player_season_stats files exist in the data directory")
    _save_debug_sample(season_stats_df, os.path.join(debug_dir, "team_02_season_stats_sample.csv"))

    join_keys = ["TEAM_ID", "season", "season_type"]
    imp_df = _compute_imputed(agg_df, season_stats_df, join_keys, present_stats, debug_dir=debug_dir, label="team")
    _save_debug_sample(imp_df, os.path.join(debug_dir, "team_04_imp_values_sample.csv"))

    result = _apply_imputed(team_logs, imp_df, join_keys, present_stats)
    _save_debug_sample(result, os.path.join(debug_dir, "team_06_result_sample.csv"))

    save_dataframe(result, os.path.join(data_dir, "imputed_team_data"))
    print(f"Saved imputed team data → {data_dir}/imputed_team_data.parquet + .csv")


def _detect_season_plan(data_dir) -> list[tuple[str, str]]:
    """Detect (season, season_type) pairs from player_season_stats files on disk."""
    suffix = "_player_season_stats"
    found = set()
    for ext in (".csv", ".parquet"):
        for path in glob.glob(os.path.join(str(data_dir), f"*{suffix}{ext}")):
            stem = os.path.basename(path)[:-len(ext)]
            if not stem.endswith(suffix):
                continue
            prefix = stem[:-len(suffix)]
            if len(prefix) > 8 and prefix[7] == "_":
                found.add((prefix[:7], prefix[8:]))
    return sorted(found)


def run_impute_stage(job):
    data_dir = get_output_directory(job)
    output_format = get_output_format(job)
    season_plan = _detect_season_plan(data_dir)
    if not season_plan:
        raise RuntimeError("No player_season_stats files found in data dir — run import first")

    cleaned_base = os.path.join(data_dir, "cleaned_player_data")
    cleaned_df = _load_parquet_or_csv(cleaned_base)

    _run_player_impute(season_plan, data_dir, cleaned_df, output_format)
    _run_team_impute(season_plan, data_dir, output_format)

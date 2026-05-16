"""NBA data cleaning module.

This module handles loading collected data, merging datasets, and producing cleaned player-level data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from config import get_output_directory, get_output_format, save_dataframe


def run_clean_stage(job: Dict[str, Any]) -> None:
    output_dir = get_output_directory(job)
    output_format = get_output_format(job)

    print("Running clean stage using all available saved data files")
    print(f"Output format: {output_format}\n")

    # Load all data files from the output directory
    all_player_dfs = []
    all_team_dfs = []
    all_bio_dfs = []
    all_roster_dfs = []
    all_player_season_dfs = []
    all_team_season_dfs = []

    if not output_dir.exists():
        print(f"Output directory does not exist: {output_dir}")
        return

    for filepath in sorted(output_dir.iterdir()):
        if filepath.suffix not in {".csv", ".parquet"}:
            continue

        parts = filepath.stem.split("_")

        # Parse filename: either {season}_{season_type}_{data_type} or {season}_{data_type}
        # data_type may contain underscores (e.g. "player_season_stats")
        data_type = None
        season_type = None

        # Try season-type-aware format first: need at least 3 parts
        if len(parts) >= 3:
            for i in range(len(parts) - 1, 1, -1):
                potential_data_type = "_".join(parts[i:])
                if potential_data_type in {"players", "teams", "player_bios", "player_season_stats", "team_season_stats"}:
                    data_type = potential_data_type
                    season_type = parts[i - 1]
                    season = "_".join(parts[:i - 1])
                    break

        # Try season-only format: {season}_rosters
        if data_type is None and len(parts) >= 2:
            potential_data_type = "_".join(parts[1:])
            if potential_data_type == "rosters":
                data_type = potential_data_type
                season_type = None
                season = parts[0]

        if data_type is None:
            continue

        if filepath.suffix == ".csv":
            df = pd.read_csv(filepath)
        else:
            df = pd.read_parquet(filepath)

        df["season"] = season
        df["season_type"] = season_type

        if data_type == "players":
            all_player_dfs.append(df)
        elif data_type == "teams":
            all_team_dfs.append(df)
        elif data_type == "player_bios":
            all_bio_dfs.append(df)
        elif data_type == "rosters":
            all_roster_dfs.append(df)
        elif data_type == "player_season_stats":
            all_player_season_dfs.append(df)
        elif data_type == "team_season_stats":
            all_team_season_dfs.append(df)

    if not all_player_dfs:
        print("No player data found, skipping clean stage.")
        return

    # Concatenate all player data across seasons and types
    player_df = pd.concat(all_player_dfs, ignore_index=True)

    # Concatenate all roster data
    if all_roster_dfs:
        roster_df = pd.concat(all_roster_dfs, ignore_index=True)
        # Join on PLAYER_ID + season to avoid fan-out when a player has roster records
        # from multiple seasons (each game would otherwise match every season's roster row).
        player_df = player_df.merge(roster_df, on=['PLAYER_ID', 'season'], how='left', suffixes=('', '_roster'))
        before = len(player_df)
        player_df = player_df.drop_duplicates(subset=['PLAYER_ID', 'TEAM_ID', 'GAME_ID'])
        after = len(player_df)
        if before != after:
            print(f"  Dropped {before - after:,} duplicate rows after roster join")
    else:
        print("No roster data found, proceeding without roster join.")

    # Keep bio data available but don't join it to player data
    if all_bio_dfs:
        bio_df = pd.concat(all_bio_dfs, ignore_index=True)
        print(f"Bio data available with {len(bio_df)} records (not joined to player data)")
    else:
        print("No bio data found.")

    # Concatenate season stats data
    if all_player_season_dfs:
        player_season_df = pd.concat(all_player_season_dfs, ignore_index=True)
        print(f"Player season stats available with {len(player_season_df)} records")
    else:
        print("No player season stats found.")

    if all_team_season_dfs:
        team_season_df = pd.concat(all_team_season_dfs, ignore_index=True)
        print(f"Team season stats available with {len(team_season_df)} records")
    else:
        print("No team season stats found.")

    # Concatenate all team data
    if all_team_dfs:
        team_df = pd.concat(all_team_dfs, ignore_index=True)

        # Create opp_id map
        team_grouped = team_df.groupby('GAME_ID')['TEAM_ID'].agg(['min', 'max']).reset_index()
        opp_map1 = team_grouped.rename(columns={'min': 'TEAM_ID', 'max': 'OPP_ID'})
        opp_map2 = team_grouped.rename(columns={'max': 'TEAM_ID', 'min': 'OPP_ID'})
        opp_map = pd.concat([opp_map1, opp_map2], ignore_index=True)
        opp_gm_map = {f"{row['GAME_ID']}_{row['TEAM_ID']}": row['OPP_ID'] for _, row in opp_map.iterrows()}

        # Add opp_id to team_df
        team_df['opp_id'] = team_df.apply(lambda row: opp_gm_map.get(f"{row['GAME_ID']}_{row['TEAM_ID']}", None), axis=1)

        # Join player_df with team_df on TEAM_ID and GAME_ID, prefix team stats with tm_
        tm_cols = [col for col in team_df.columns if col not in ['GAME_ID', 'TEAM_ID', 'season', 'season_type']]
        tm_rename = {col: f"tm_{col}" for col in tm_cols}
        team_df_tm = team_df.rename(columns=tm_rename)
        player_df = player_df.merge(team_df_tm, on=['GAME_ID', 'TEAM_ID'], how='left', suffixes=('', '_tm'))

        # Join again on opp_id, prefix with opp_
        opp_rename = {col: f"opp_{col}" for col in tm_cols}
        team_df_opp = team_df.rename(columns=opp_rename)
        team_df_opp = team_df_opp.rename(columns={'TEAM_ID': 'opp_id'})
        player_df = player_df.merge(team_df_opp, left_on=['GAME_ID', 'tm_opp_id'], right_on=['GAME_ID', 'opp_id'], how='left', suffixes=('', '_opp'))

    # Derive is_home from MATCHUP once so downstream stages don't need text parsing
    if "MATCHUP" in player_df.columns:
        player_df["is_home"] = (~player_df["MATCHUP"].str.contains("@", regex=False)).astype("int8")

    # Drop redundant columns
    redundant_cols = [
        'tm_VIDEO_AVAILABLE', 'tm_SEASON_ID', 'tm_TEAM_ABBREVIATION', 'tm_TEAM_NAME',
        'tm_GAME_DATE', 'tm_MATCHUP', 'tm_WL', 'season_tm', 'season_type_tm', 'tm_opp_id',
        'opp_VIDEO_AVAILABLE', 'opp_SEASON_ID', 'opp_GAME_DATE', 'opp_MATCHUP', 'opp_WL',
        'season_opp', 'season_type_opp', 'opp_opp_id', 'season_type_roster',
    ]
    player_df = player_df.drop(columns=[col for col in redundant_cols if col in player_df.columns], errors='ignore')

    # Save the cleaned data as both parquet (pipeline/git) and csv (validation)
    save_dataframe(player_df, output_dir / "cleaned_player_data")

    results_dir = output_dir.parent / "results"
    _build_counterpart_stats(player_df, output_dir, results_dir)


def _parse_min_val(val) -> float:
    """Parse a MIN value that may be 'MM:SS' string or a plain float."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return 0.0
    s = str(val).strip()
    if s in ("", "<NA>", "nan"):
        return 0.0
    if ":" in s:
        try:
            parts = s.split(":")
            return int(parts[0]) + int(parts[1]) / 60.0
        except (ValueError, IndexError):
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _build_counterpart_stats(player_df: pd.DataFrame, output_dir: Path, results_dir: Path) -> None:
    """
    For each player-game, join to opponent players at the same POSITION and record their stats.

    Saves three outputs:
    - data/counterpart_game_stats (.parquet + .csv): one row per player-counterpart-game pair
    - results/counterpart_season_stats.csv: aggregated per player × season × season_type
    - data/counterpart_career_stats (.parquet + .csv): aggregated across full career (joined to
      career_stats by _build_career_summary in features.py)
    """
    STAT_COLS = ["MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA",
                 "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS", "PLUS_MINUS"]

    required = {"PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID", "season", "season_type", "POSITION"}
    missing = required - set(player_df.columns)
    if missing:
        print(f"  counterpart_stats: missing columns {missing}, skipping")
        return

    # Keep only rows with a non-null, non-empty position
    has_pos = player_df[
        player_df["POSITION"].notna() &
        (~player_df["POSITION"].astype(str).isin(["", "<NA>", "nan", "None"]))
    ].copy()

    # Normalize to primary position (e.g. "G-F" → "G") for broader matching
    has_pos["POSITION"] = has_pos["POSITION"].astype(str).str.split("-").str[0].str.strip()

    # Checkpoint 1: position coverage by season — tells you immediately which eras are dark
    coverage = (
        player_df.groupby(["season", "season_type"])
        .apply(lambda g: pd.Series({
            "total_rows": len(g),
            "rows_with_position": g["POSITION"].notna().sum(),
        }), include_groups=False)
        .reset_index()
    )
    coverage["pct_with_position"] = (coverage["rows_with_position"] / coverage["total_rows"] * 100).round(1)
    results_dir.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(results_dir / "counterpart_position_coverage.csv", index=False)
    print(f"  counterpart_stats: position coverage saved → {results_dir}/counterpart_position_coverage.csv")

    if len(has_pos) == 0:
        print("  counterpart_stats: no records with position data, skipping")
        return

    print(f"  counterpart_stats: {len(has_pos):,} player-game records with position data")

    available_stats = [c for c in STAT_COLS if c in has_pos.columns]

    for col in available_stats:
        if col == "MIN":
            has_pos[col] = has_pos[col].apply(_parse_min_val)
        else:
            has_pos[col] = pd.to_numeric(has_pos[col], errors="coerce").fillna(0)

    id_cols   = ["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID", "season", "season_type", "POSITION"]
    left      = has_pos[id_cols + available_stats].copy()

    cntr_stat_cols = [f"cntr_{s}" for s in available_stats]
    right = (
        left[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID", "POSITION"] + available_stats]
        .rename(columns={
            "PLAYER_ID":   "cntr_PLAYER_ID",
            "PLAYER_NAME": "cntr_PLAYER_NAME",
            "TEAM_ID":     "cntr_TEAM_ID",
            **{s: f"cntr_{s}" for s in available_stats},
        })
    )

    # Join on GAME_ID + POSITION; keep only cross-team pairs
    merged = left.merge(right, on=["GAME_ID", "POSITION"])
    merged = merged[merged["TEAM_ID"] != merged["cntr_TEAM_ID"]].copy()
    merged = merged.drop(columns=["cntr_TEAM_ID"])

    if len(merged) == 0:
        print("  counterpart_stats: no cross-team position matches found, skipping")
        return

    print(f"  counterpart_stats: {len(merged):,} player-counterpart game pairs")
    save_dataframe(merged, output_dir / "counterpart_game_stats")

    # --- Season-level aggregation ---
    agg_dict = {col: (col, "sum") for col in cntr_stat_cols}
    agg_dict["cntr_games"] = ("cntr_PLAYER_ID", "count")
    season_agg = (
        merged
        .groupby(["PLAYER_ID", "PLAYER_NAME", "season", "season_type", "POSITION"])
        .agg(**agg_dict)
        .reset_index()
    )
    for col in cntr_stat_cols:
        season_agg[f"{col}_pg"] = (season_agg[col] / season_agg["cntr_games"]).round(3)

    season_agg = season_agg.sort_values(["season", "season_type", "PLAYER_ID"]).reset_index(drop=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    season_agg.to_csv(results_dir / "counterpart_season_stats.csv", index=False)
    print(f"  counterpart_stats: season-level ({len(season_agg):,} rows) → {results_dir}/counterpart_season_stats.csv")

    # --- Career-level aggregation ---
    career_agg = (
        merged
        .groupby("PLAYER_ID")
        .agg(**agg_dict)
        .reset_index()
    )
    for col in cntr_stat_cols:
        career_agg[f"{col}_pg"] = (career_agg[col] / career_agg["cntr_games"]).round(3)

    career_agg["PLAYER_ID"] = career_agg["PLAYER_ID"].astype(str)
    save_dataframe(career_agg, output_dir / "counterpart_career_stats")
    print(f"  counterpart_stats: career-level ({len(career_agg):,} players) → {output_dir}/counterpart_career_stats")

    # Checkpoint 2: players in game data but absent from counterpart career stats
    all_players = (
        player_df.groupby(["PLAYER_ID", "PLAYER_NAME"])
        .agg(total_games=("GAME_ID", "nunique"), seasons=("season", "nunique"))
        .reset_index()
    )
    all_players["PLAYER_ID"] = all_players["PLAYER_ID"].astype(str)
    missing_cntr = all_players[~all_players["PLAYER_ID"].isin(career_agg["PLAYER_ID"])].copy()
    missing_cntr = missing_cntr.sort_values("total_games", ascending=False)
    missing_cntr.to_csv(results_dir / "counterpart_coverage_missing.csv", index=False)
    print(f"  counterpart_stats: {len(missing_cntr):,} players with no counterpart data → {results_dir}/counterpart_coverage_missing.csv")
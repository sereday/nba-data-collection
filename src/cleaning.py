"""NBA data cleaning module.

This module handles loading collected data, merging datasets, and producing cleaned player-level data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

from config import get_output_directory, get_output_format, save_dataframe, load_dataframe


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
        raise RuntimeError(f"No player game log files found in {output_dir} — run NBA_IMPORT to fetch players/teams data")

    # Concatenate all player data across seasons and types
    player_df = pd.concat([d for d in all_player_dfs if not d.empty], ignore_index=True)

    # Concatenate all roster data
    if all_roster_dfs:
        roster_df = pd.concat([d for d in all_roster_dfs if not d.empty], ignore_index=True)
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

    # Fill missing POSITION from aggregated rosters.parquet (has broader player coverage than
    # per-season files, which only cover teams fetched in that run).
    pos_before = player_df["POSITION"].notna().sum() if "POSITION" in player_df.columns else 0
    agg_roster = load_dataframe(str(output_dir / "rosters"))
    if agg_roster is not None and "POSITION" in agg_roster.columns:
        season_col = "SEASON" if "SEASON" in agg_roster.columns else "season"
        agg_roster = agg_roster.rename(columns={season_col: "_agg_season"})
        # Normalise integer year (1946) → YYYY-YY string ("1946-47")
        def _norm_season(val):
            try:
                y = int(float(str(val).split("-")[0]))
                return f"{y}-{str(y + 1)[-2:]}"
            except (ValueError, TypeError):
                return str(val)
        agg_roster["season"] = agg_roster["_agg_season"].apply(_norm_season)
        agg_pos = (
            agg_roster[["PLAYER_ID", "season", "POSITION"]]
            .drop_duplicates(subset=["PLAYER_ID", "season"])
        )
        if "POSITION" not in player_df.columns:
            player_df["POSITION"] = pd.NA
        missing_mask = player_df["POSITION"].isna() | player_df["POSITION"].astype(str).isin(["", "<NA>", "nan", "None"])
        player_df = player_df.merge(
            agg_pos.rename(columns={"POSITION": "_pos_fill"}),
            on=["PLAYER_ID", "season"],
            how="left",
        )
        player_df.loc[missing_mask, "POSITION"] = player_df.loc[missing_mask, "_pos_fill"]
        player_df = player_df.drop(columns=["_pos_fill"])
        pos_after = player_df["POSITION"].notna().sum()
        filled = pos_after - pos_before
        print(f"  POSITION fill from rosters.parquet: {pos_before:,} → {pos_after:,} rows (+{filled:,} filled)")

        # Debug: position coverage by season so sparse eras are visible
        cov = (
            player_df.groupby("season")["POSITION"]
            .apply(lambda x: f"{x.notna().sum()}/{len(x)} ({x.notna().sum()/len(x)*100:.0f}%)")
        )
        print("  POSITION coverage by season:")
        for s, v in cov.items():
            print(f"    {s}: {v}")
    else:
        print("  rosters.parquet not found — POSITION limited to per-season roster files and game logs")

    # Keep bio data available but don't join it to player data
    if all_bio_dfs:
        bio_df = pd.concat([d for d in all_bio_dfs if not d.empty], ignore_index=True)
        print(f"Bio data available with {len(bio_df)} records (not joined to player data)")
    else:
        print("No bio data found.")

    # Concatenate season stats data
    if all_player_season_dfs:
        player_season_df = pd.concat([d for d in all_player_season_dfs if not d.empty], ignore_index=True)
        print(f"Player season stats available with {len(player_season_df)} records")
    else:
        print("No player season stats found.")

    if all_team_season_dfs:
        team_season_df = pd.concat([d for d in all_team_season_dfs if not d.empty], ignore_index=True)
        print(f"Team season stats available with {len(team_season_df)} records")
    else:
        print("No team season stats found.")

    # Concatenate all team data
    if all_team_dfs:
        team_df = pd.concat([d for d in all_team_dfs if not d.empty], ignore_index=True)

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
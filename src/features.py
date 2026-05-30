import json
import os

import numpy as np
import pandas as pd

from config import get_output_directory, get_output_format, get_target_stat, save_dataframe, load_dataframe

STOP_AFTER_OPTIONS = ["load", "pivots", "join", "matrix"]


def _parse_min(val):
    if pd.isna(val):
        return 0.0
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            return int(parts[0]) + int(parts[1]) / 60.0
        except (ValueError, IndexError):
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _build_pivot(df, is_home: int, prefix: str, min_threshold: float, feature_type: str,
                 target_col: str = None, player_universe: list = None, game_universe: list = None):
    min_col = "MIN_filled" if "MIN_filled" in df.columns else "MIN"
    side = df[df["is_home"] == is_home].copy()
    side["MIN_float"] = side[min_col].apply(_parse_min)

    if feature_type == "pct":
        side["MIN_pct"] = side["MIN_float"] / 48.0
        qualified = side[side["MIN_pct"] >= min_threshold]
    else:
        qualified = side[side["MIN_float"] >= min_threshold]

    qualified = qualified[
        ["GAME_ID", "PLAYER_ID"] + (["MIN_pct"] if feature_type == "pct" else [])
    ].drop_duplicates(subset=["GAME_ID", "PLAYER_ID"])

    # Use caller-supplied universes (ensures identical index/columns across pivots) or derive locally
    all_games   = list(game_universe)   if game_universe   is not None else sorted(qualified["GAME_ID"].unique())
    all_players = list(player_universe) if player_universe is not None else sorted(qualified["PLAYER_ID"].unique())
    game_idx    = {g: i for i, g in enumerate(all_games)}
    player_idx  = {p: i for i, p in enumerate(all_players)}

    # Only keep rows whose game AND player are both in the respective universes
    q = qualified[qualified["GAME_ID"].isin(game_idx) & qualified["PLAYER_ID"].isin(player_idx)]
    row_idx = q["GAME_ID"].map(game_idx).values
    col_idx = q["PLAYER_ID"].map(player_idx).values

    if feature_type == "pct":
        data = np.zeros((len(all_games), len(all_players)), dtype=np.float32)
        data[row_idx, col_idx] = q["MIN_pct"].values
    else:
        data = np.zeros((len(all_games), len(all_players)), dtype=np.int8)
        data[row_idx, col_idx] = 1

    pivot = pd.DataFrame(data, index=all_games, columns=[f"{prefix}_{p}" for p in all_players])
    pivot.index.name = "GAME_ID"
    if target_col is not None:
        pts = side.groupby("GAME_ID")[target_col].first().reindex(pivot.index).rename(target_col)
        pivot = pd.concat([pivot, pts], axis=1)
    return pivot


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def _build_qualified_games(home_pivot: pd.DataFrame, road_pivot: pd.DataFrame, prefix: str) -> pd.DataFrame:
    def _counts(pivot):
        cols = [c for c in pivot.columns if c.startswith(f"{prefix}_")]
        counts = (pivot[cols] != 0).sum()
        counts.index = [c[len(prefix) + 1:] for c in counts.index]
        return counts

    home_q = _counts(home_pivot).rename("qualified_home")
    road_q = _counts(road_pivot).rename("qualified_road")
    qg = pd.concat([home_q, road_q], axis=1).fillna(0).astype(int).reset_index()
    qg.columns = ["PLAYER_ID", "qualified_home", "qualified_road"]
    qg["qualified_total"] = qg["qualified_home"] + qg["qualified_road"]
    return qg


def _save_debug(info: dict, debug_dir: str, filename: str) -> None:
    os.makedirs(debug_dir, exist_ok=True)

    json_path = os.path.join(debug_dir, filename)
    with open(json_path, "w") as f:
        json.dump(info, f, indent=2)

    csv_path = json_path.replace(".json", ".csv")
    flat = _flatten(info)
    pd.DataFrame(flat.items(), columns=["key", "value"]).to_csv(csv_path, index=False)

    print(f"  [debug] saved {csv_path}")


def run_features_stage(job):
    out_dir = get_output_directory(job)
    min_threshold = float(job.get("min_threshold", 24.0))
    feature_type  = job.get("feature_type", "minutes")
    min_games      = int(job.get("min_games", 0))
    target_stat    = get_target_stat(job)
    off_def_split  = bool(job.get("off_def_split", True))
    debug          = bool(job.get("debug_features", False))
    stop_after     = job.get("debug_stop_after", "matrix")
    debug_dir      = os.path.join(str(out_dir), "..", "debug")

    if stop_after not in STOP_AFTER_OPTIONS:
        raise ValueError(f"debug_stop_after must be one of {STOP_AFTER_OPTIONS}")

    # --- load ---
    needed = {"GAME_ID", "PLAYER_ID", "TEAM_ID", "GAME_DATE", "is_home", "MATCHUP",
              "season", "season_type", "MIN", "MIN_filled", target_stat}
    df = load_dataframe(os.path.join(out_dir, "imputed_player_data"), columns=list(needed))
    if df is None:
        df = load_dataframe(os.path.join(out_dir, "cleaned_player_data"), columns=list(needed))
    if df is None:
        raise FileNotFoundError(f"No imputed or cleaned player data found in {out_dir}")
    src = str(out_dir)

    for numeric_col in [target_stat, "MIN", "MIN_filled"]:
        if numeric_col in df.columns:
            df[numeric_col] = pd.to_numeric(df[numeric_col], errors="coerce").astype(float)

    if "is_home" not in df.columns:
        if "MATCHUP" not in df.columns:
            raise ValueError("cleaned data has neither 'is_home' nor 'MATCHUP' — re-run the clean stage")
        print("  'is_home' missing — deriving from MATCHUP (re-run clean stage to fix permanently)")
        df["is_home"] = (~df["MATCHUP"].str.contains("@", regex=False)).astype("int8")
    df = df.drop(columns=["MATCHUP"], errors="ignore")

    if debug:
        _save_debug({
            "step": "load",
            "source": src,
            "shape": list(df.shape),
            "columns": df.columns.tolist(),
            "missing_needed": list(needed - set(df.columns)),
            "games": int(df["GAME_ID"].nunique()),
            "players": int(df["PLAYER_ID"].nunique()),
            "is_home_counts": df["is_home"].value_counts().to_dict() if "is_home" in df.columns else "missing",
        }, debug_dir, "features_01_load.json")

    if not job.get("preseason", True) and "season_type" in df.columns:
        before = df["GAME_ID"].nunique()
        df = df[df["season_type"] != "Preseason"]
        print(f"  preseason filter: {df['GAME_ID'].nunique()}/{before} games kept")

    training_season_start = job.get("training_season_start")
    if training_season_start and "season" in df.columns:
        before = df["GAME_ID"].nunique()
        df = df[df["season"] >= training_season_start]
        print(f"  training_season_start filter: {df['GAME_ID'].nunique()}/{before} games kept (>= {training_season_start})")

    training_season_end = job.get("training_season_end")
    if training_season_end and "season" in df.columns:
        before = df["GAME_ID"].nunique()
        df = df[df["season"] <= training_season_end]
        print(f"  training_season_end filter: {df['GAME_ID'].nunique()}/{before} games kept (<= {training_season_end})")

    # Build season→weight map before pivots consume the df; applied to matrix after build.
    # season_weight_target is auto-set by the iteration loop (season_run_start/end); not user-configured.
    season_wt = job.get("season_wt")
    season_weight_target = job.get("season_weight_target")
    _game_weight: dict | None = None
    if season_wt is not None and season_weight_target and "season" in df.columns and "GAME_ID" in df.columns:
        season_wt = float(season_wt)
        season_weight_map = {
            s: season_wt if s == season_weight_target else 1.0
            for s in df["season"].unique()
        }
        n_target = (df["season"] == season_weight_target).sum()
        print(f"  season_wt={season_wt}: target={season_weight_target} ({n_target:,} rows × {season_wt}), all other seasons × 1.0")
        _game_weight = df.groupby("GAME_ID")["season"].first().map(season_weight_map).to_dict()

    if job.get("pace_adjustment", False):
        raise NotImplementedError(
            "pace_adjustment is not yet ready — blocked on team_season_stats data quality issues. "
            "Implementation plan: compute per-game pace from team_season_stats via research/pace_estimate.py, "
            "then divide tm_PTS by game-average pace_est before building pivots. "
            "See pace_adjustment__note in job_request.json."
        )

    if stop_after == "load":
        print("Stopped after: load")
        return

    # --- games played ---
    games_played = (
        df.groupby("PLAYER_ID")["GAME_ID"].nunique()
        .rename("games_played")
        .reset_index()
    )
    save_dataframe(games_played, os.path.join(out_dir, "player_games"))

    if min_games > 0:
        eligible = games_played.loc[games_played["games_played"] >= min_games, "PLAYER_ID"]
        before = df["PLAYER_ID"].nunique()
        df = df[df["PLAYER_ID"].isin(eligible)]
        print(f"  min_games filter: {len(eligible)}/{before} players kept (>= {min_games} games)")

    if off_def_split:
        # --- pivots (split) ---
        # Home row:  O_ = home qualified players,  D_ = road qualified players,  target = home pts
        # Road row:  O_ = road qualified players,  D_ = home qualified players,  target = road pts

        # Shared game universe: only games with qualified players on both sides
        min_col = "MIN_filled" if "MIN_filled" in df.columns else "MIN"
        df["_MIN_float"] = df[min_col].apply(_parse_min)
        qualified_games_home = set(df[(df["is_home"] == 1) & (df["_MIN_float"] >= min_threshold)]["GAME_ID"])
        qualified_games_road = set(df[(df["is_home"] == 0) & (df["_MIN_float"] >= min_threshold)]["GAME_ID"])
        shared_games = sorted(qualified_games_home & qualified_games_road)
        df = df.drop(columns=["_MIN_float"])
        print(f"  shared game universe: {len(shared_games)} games ({len(qualified_games_home)} home-qualified, {len(qualified_games_road)} road-qualified)")

        home_off = _build_pivot(df, is_home=1, prefix="O", target_col="tm_PTS", min_threshold=min_threshold, feature_type=feature_type, game_universe=shared_games)
        road_off = _build_pivot(df, is_home=0, prefix="O", target_col="tm_PTS", min_threshold=min_threshold, feature_type=feature_type, game_universe=shared_games)
        home_def = _build_pivot(df, is_home=0, prefix="D", min_threshold=min_threshold, feature_type=feature_type, game_universe=shared_games)
        road_def = _build_pivot(df, is_home=1, prefix="D", min_threshold=min_threshold, feature_type=feature_type, game_universe=shared_games)

        if debug:
            _save_debug({
                "step": "pivots",
                "mode": "off_def_split",
                "home_off": {"shape": list(home_off.shape), "games": len(home_off), "players": sum(c.startswith("O_") for c in home_off.columns)},
                "road_off": {"shape": list(road_off.shape), "games": len(road_off), "players": sum(c.startswith("O_") for c in road_off.columns)},
                "home_def": {"shape": list(home_def.shape), "games": len(home_def), "players": sum(c.startswith("D_") for c in home_def.columns)},
                "road_def": {"shape": list(road_def.shape), "games": len(road_def), "players": sum(c.startswith("D_") for c in road_def.columns)},
                "note": "home_def uses road players (is_home=0); road_def uses home players (is_home=1)",
            }, debug_dir, "features_02_pivots.json")

        if stop_after == "pivots":
            print("Stopped after: pivots")
            return

        # --- join (split) ---
        home_rows = pd.concat([home_off, home_def], axis=1).copy()
        home_rows.rename(columns={"tm_PTS": "team_pts"}, inplace=True)
        home_rows["home"] = 1
        road_rows = pd.concat([road_off, road_def], axis=1).copy()
        road_rows.rename(columns={"tm_PTS": "team_pts"}, inplace=True)
        road_rows["home"] = 0

        if debug:
            _save_debug({
                "step": "join",
                "mode": "off_def_split",
                "home_rows": {
                    "shape": list(home_rows.shape),
                    "null_team_pts": int(home_rows["team_pts"].isna().sum()),
                    "o_cols": sum(c.startswith("O_") for c in home_rows.columns),
                    "d_cols": sum(c.startswith("D_") for c in home_rows.columns),
                },
                "road_rows": {
                    "shape": list(road_rows.shape),
                    "null_team_pts": int(road_rows["team_pts"].isna().sum()),
                    "o_cols": sum(c.startswith("O_") for c in road_rows.columns),
                    "d_cols": sum(c.startswith("D_") for c in road_rows.columns),
                },
            }, debug_dir, "features_03_join.json")

        if stop_after == "join":
            print("Stopped after: join")
            return

        # --- matrix (split) ---
        matrix = pd.concat([home_rows, road_rows]).reset_index()
        matrix["team_pts"] = pd.to_numeric(matrix["team_pts"], errors="coerce")
        null_pts = matrix["team_pts"].isna().sum()
        if null_pts:
            print(f"  WARNING: dropping {null_pts} rows with null team_pts")
            matrix = matrix[matrix["team_pts"].notna()]

        if debug:
            o_cols = [c for c in matrix.columns if c.startswith("O_")]
            d_cols = [c for c in matrix.columns if c.startswith("D_")]
            _save_debug({
                "step": "matrix",
                "mode": "off_def_split",
                "shape": list(matrix.shape),
                "rows": len(matrix),
                "o_cols": len(o_cols),
                "d_cols": len(d_cols),
                "null_team_pts": int(matrix["team_pts"].isna().sum()),
                "home_row_count": int((matrix.get("home", pd.Series()) == 1).sum()),
                "road_row_count": int((matrix.get("home", pd.Series()) == 0).sum()),
                "players_only_home": len(set(o_cols) - set(d_cols)),
                "players_only_road": len(set(d_cols) - set(o_cols)),
            }, debug_dir, "features_04_matrix.json")

        save_dataframe(_build_qualified_games(home_off, road_off, "O"),
                       os.path.join(out_dir, "player_qualified_games"))
        print(f"Design matrix shape: {matrix.shape}")
        print(f"O cols: {sum(c.startswith('O_') for c in matrix.columns)}  D cols: {sum(c.startswith('D_') for c in matrix.columns)}")

    else:
        ptdiff_type     = job.get("ptdiff_type", "diff")
        ptdiff_exponent = float(job.get("ptdiff_exponent", 1.0))

        # --- game-level target for ALL games (before pivots, so no NaN from missing side) ---
        home_pts_all = df[df["is_home"] == 1].groupby("GAME_ID")[target_stat].first()
        road_pts_all = df[df["is_home"] == 0].groupby("GAME_ID")[target_stat].first()

        if ptdiff_type == "ratio":
            # Scale by 100 so coefficients are in the same ballpark as a diff-based model
            game_target = ((home_pts_all / road_pts_all.replace(0, np.nan)) ** ptdiff_exponent) * 100
        else:
            game_target = home_pts_all - road_pts_all

        # --- shared player + game universes ---
        def _qualifying_ids(is_home):
            min_col = "MIN_filled" if "MIN_filled" in df.columns else "MIN"
            side = df[df["is_home"] == is_home].copy()
            side["MIN_float"] = side[min_col].apply(_parse_min)
            if feature_type == "pct":
                return set(side[side["MIN_float"] / 48.0 >= min_threshold]["PLAYER_ID"].unique()), \
                       set(side[side["MIN_float"] / 48.0 >= min_threshold]["GAME_ID"].unique())
            return set(side[side["MIN_float"] >= min_threshold]["PLAYER_ID"].unique()), \
                   set(side[side["MIN_float"] >= min_threshold]["GAME_ID"].unique())

        home_players, home_games = _qualifying_ids(1)
        road_players, road_games = _qualifying_ids(0)

        all_players = sorted(home_players | road_players)
        all_game_ids = sorted(home_games | road_games)
        print(f"  Combined player universe: {len(all_players)} players, {len(all_game_ids)} games")

        # --- pivots (combined, one row per game) ---
        # Both pivots share identical index (all_game_ids) and columns (all_players).
        # home_lineup[game, player] = 1 if player was a qualifying home player in that game.
        # road_lineup[game, player] = 1 if player was a qualifying road player in that game.
        home_lineup = _build_pivot(df, is_home=1, prefix="P", target_col=None,
                                   min_threshold=min_threshold, feature_type=feature_type,
                                   player_universe=all_players, game_universe=all_game_ids)
        road_lineup = _build_pivot(df, is_home=0, prefix="P", target_col=None,
                                   min_threshold=min_threshold, feature_type=feature_type,
                                   player_universe=all_players, game_universe=all_game_ids)

        assert home_lineup.shape == road_lineup.shape, (
            f"Pivot shape mismatch: home={home_lineup.shape}, road={road_lineup.shape}"
        )
        assert list(home_lineup.columns) == list(road_lineup.columns), "Pivot column mismatch"
        assert list(home_lineup.index) == list(road_lineup.index), "Pivot index mismatch"

        if debug:
            _save_debug({
                "step": "pivots",
                "mode": "combined",
                "home_lineup": {"shape": list(home_lineup.shape), "games": len(home_lineup), "players": len(all_players)},
                "road_lineup": {"shape": list(road_lineup.shape), "games": len(road_lineup), "players": len(all_players)},
                "ptdiff_exponent": ptdiff_exponent,
                "note": "home players +1, road players -1; shared game+player universe, guaranteed same shape",
            }, debug_dir, "features_02_pivots.json")

        if stop_after == "pivots":
            print("Stopped after: pivots")
            return

        # --- join (combined) ---
        # home_lineup and road_lineup have identical index and columns — subtract is element-wise.
        # Result: +1 where player was on home team, -1 where on road team, 0 otherwise.
        signed = home_lineup.subtract(road_lineup)
        signed["team_pts"] = game_target.reindex(home_lineup.index)

        if debug:
            _save_debug({
                "step": "join",
                "mode": "combined",
                "signed_shape": list(signed.shape),
                "null_team_pts": int(signed["team_pts"].isna().sum()),
                "p_cols": sum(c.startswith("P_") for c in signed.columns),
            }, debug_dir, "features_03_join.json")

        if stop_after == "join":
            print("Stopped after: join")
            return

        # --- matrix (combined) ---
        matrix = signed.reset_index()
        matrix["team_pts"] = pd.to_numeric(matrix["team_pts"], errors="coerce")
        null_pts = matrix["team_pts"].isna().sum()
        if null_pts:
            print(f"  WARNING: dropping {null_pts} rows with null team_pts")
            matrix = matrix[matrix["team_pts"].notna()]

        if debug:
            p_cols = [c for c in matrix.columns if c.startswith("P_")]
            _save_debug({
                "step": "matrix",
                "mode": "combined",
                "shape": list(matrix.shape),
                "rows": len(matrix),
                "p_cols": len(p_cols),
                "null_team_pts": int(matrix["team_pts"].isna().sum()),
            }, debug_dir, "features_04_matrix.json")

        save_dataframe(_build_qualified_games(home_lineup, road_lineup, "P"),
                       os.path.join(out_dir, "player_qualified_games"))
        print(f"Design matrix shape: {matrix.shape}")
        print(f"P cols (signed home−road): {sum(c.startswith('P_') for c in matrix.columns)}")

    if _game_weight is not None and "GAME_ID" in matrix.columns:
        matrix["season_weight"] = matrix["GAME_ID"].map(_game_weight).fillna(1.0)
        print(f"  season_weight column added (range [{matrix['season_weight'].min():.4f} … {matrix['season_weight'].max():.4f}])")

    save_dataframe(matrix, os.path.join(out_dir, "design_matrix"))
    _build_career_summary(job, out_dir)


def _build_career_summary(job: dict, out_dir: str) -> None:
    """Aggregate player_season_stats and bio data across all seasons into a career summary."""
    data_dir = get_output_directory(job)
    season_types = job.get("season_types", ["Regular"])
    use_type = "Regular" if "Regular" in season_types else season_types[0]

    files = sorted(data_dir.glob(f"*_{use_type}_player_season_stats.csv"))
    if not files:
        raise RuntimeError(f"career_summary: no player_season_stats files found in {data_dir} — run NBA_IMPORT to fetch player_season_stats")

    # Stats that are per-season totals and should be summed to career totals
    COUNT_COLS = ["GP", "W", "L", "MIN", "FGM", "FGA", "FG3M", "FG3A",
                  "FTM", "FTA", "OREB", "DREB", "REB", "AST", "TOV",
                  "STL", "BLK", "BLKA", "PF", "PFD", "PTS", "DD2", "TD3"]
    # Rate/redundant cols — recomputed from career totals or not meaningful cross-season
    SKIP_COLS = {"NICKNAME", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_COUNT",
                 "WNBA_FANTASY_PTS", "W_PCT", "FG_PCT", "FG3_PCT", "FT_PCT",
                 "NBA_FANTASY_PTS", "PLUS_MINUS", "AGE"}

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df = df.drop(columns=[c for c in df.columns if c.endswith("_RANK") or c in SKIP_COLS], errors="ignore")
            # Ensure season column present (parse from filename if missing)
            if "season" not in df.columns:
                df["season"] = f.name.split("_")[0]
            dfs.append(df)
        except Exception:
            pass

    if not dfs:
        return

    all_seasons = pd.concat(dfs, ignore_index=True)
    all_seasons["MIN"] = all_seasons["MIN"].apply(_parse_min)
    for col in COUNT_COLS:
        if col in all_seasons.columns:
            all_seasons[col] = pd.to_numeric(all_seasons[col], errors="coerce").fillna(0)

    # Player name: last non-null entry per player
    name_df = (all_seasons[all_seasons["PLAYER_NAME"].notna()]
               .groupby("PLAYER_ID")["PLAYER_NAME"].last().reset_index())

    # Seasons played count
    if "season" in all_seasons.columns:
        seasons_df = all_seasons.groupby("PLAYER_ID")["season"].nunique().reset_index()
        seasons_df.columns = ["PLAYER_ID", "seasons_played"]
    else:
        seasons_df = None

    present_counts = [c for c in COUNT_COLS if c in all_seasons.columns]
    career = all_seasons.groupby("PLAYER_ID", as_index=False)[present_counts].sum()

    # Post-era minute buckets and per-era stat totals for normalizing BLK/STL/TOV
    if "season" in all_seasons.columns:
        post73 = all_seasons[all_seasons["season"] >= "1973-74"]
        post77 = all_seasons[all_seasons["season"] >= "1977-78"]
        min_post73 = post73.groupby("PLAYER_ID")["MIN"].sum().rename("minutes_post73").reset_index()
        min_post77 = post77.groupby("PLAYER_ID")["MIN"].sum().rename("minutes_post77").reset_index()
        career = career.merge(min_post73, on="PLAYER_ID", how="left")
        career = career.merge(min_post77, on="PLAYER_ID", how="left")
        career["minutes_post73"] = career["minutes_post73"].fillna(0).round(1)
        career["minutes_post77"] = career["minutes_post77"].fillna(0).round(1)
        # Era-specific totals for per-36 denominators
        if "BLK" in all_seasons.columns:
            blk73 = post73.groupby("PLAYER_ID")["BLK"].sum().rename("_BLK_post73").reset_index()
            career = career.merge(blk73, on="PLAYER_ID", how="left")
        if "STL" in all_seasons.columns:
            stl73 = post73.groupby("PLAYER_ID")["STL"].sum().rename("_STL_post73").reset_index()
            career = career.merge(stl73, on="PLAYER_ID", how="left")
        if "TOV" in all_seasons.columns:
            tov77 = post77.groupby("PLAYER_ID")["TOV"].sum().rename("_TOV_post77").reset_index()
            career = career.merge(tov77, on="PLAYER_ID", how="left")
    else:
        career["minutes_post73"] = 0.0
        career["minutes_post77"] = 0.0

    # Computed career rates
    career["career_gp"] = career["GP"].astype(int)
    career["career_min"] = career["MIN"].round(1)
    career["career_mpg"] = (career["MIN"] / career["GP"]).round(2)
    career["career_ppg"] = (career["PTS"] / career["GP"]).round(2)
    career["career_rpg"] = (career["REB"] / career["GP"]).round(2)
    career["career_apg"] = (career["AST"] / career["GP"]).round(2)
    career["career_spg"] = (career["STL"] / career["GP"]).round(2)
    career["career_bpg"] = (career["BLK"] / career["GP"]).round(2)
    career["career_pfpg"] = (career["PF"] / career["GP"]).round(2)
    career["career_tovpg"] = (career["TOV"] / career["GP"]).round(2)
    career["career_ftapg"] = (career["FTA"] / career["GP"]).round(2)
    career["career_fgapg"] = (career["FGA"] / career["GP"]).round(2)
    career["career_fga3pg"] = (career["FG3A"] / career["GP"]).round(2)
    career["W_PCT"] = (career["W"] / career["GP"]).round(4)
    career["FG_PCT"] = (career["FGM"] / career["FGA"]).round(4)
    career["FG3_PCT"] = (career["FG3M"] / career["FG3A"]).round(4)
    career["FT_PCT"] = (career["FTM"] / career["FTA"]).round(4)

    # Per-36 using career_min: FGM, FGA, FTM, FTA, FG3M, FG3A, REB, AST, PTS, PF
    _per36_base = ["FGM", "FGA", "FTM", "FTA", "FG3M", "FG3A", "REB", "AST", "PTS", "PF"]
    for stat in _per36_base:
        if stat in career.columns:
            career[f"{stat}_36"] = (
                (career[stat] / career["MIN"] * 36)
                .replace([np.inf, -np.inf], np.nan)
                .round(2)
            )

    # Per-36 using post-73 minutes: BLK_36, STL_36
    for stat, col in [("BLK", "_BLK_post73"), ("STL", "_STL_post73")]:
        if col in career.columns:
            career[f"{stat}_36"] = (
                (career[col] / career["minutes_post73"] * 36)
                .replace([np.inf, -np.inf], np.nan)
                .round(2)
            )
            career = career.drop(columns=[col])

    # Per-36 using post-77 minutes: TOV_36
    if "_TOV_post77" in career.columns:
        career["TOV_36"] = (
            (career["_TOV_post77"] / career["minutes_post77"] * 36)
            .replace([np.inf, -np.inf], np.nan)
            .round(2)
        )
        career = career.drop(columns=["_TOV_post77"])

    # Conditional shot sums: only seasons where attempts >= makes (data quality filter)
    for make_col, att_col in [("FGM", "FGA"), ("FG3M", "FG3A"), ("FTM", "FTA")]:
        if make_col in all_seasons.columns and att_col in all_seasons.columns:
            valid = all_seasons[all_seasons[att_col] >= all_seasons[make_col]]
            sums = (
                valid.groupby("PLAYER_ID")[[make_col, att_col]]
                .sum()
                .rename(columns={make_col: f"{make_col}_valid", att_col: f"{att_col}_valid"})
                .reset_index()
            )
            career = career.merge(sums, on="PLAYER_ID", how="left")

    career = career.merge(name_df, on="PLAYER_ID", how="left")
    if seasons_df is not None:
        career = career.merge(seasons_df, on="PLAYER_ID", how="left")

    # Join bio data (most recent season's entry per player)
    bio_files = sorted(data_dir.glob(f"*_{use_type}_player_bios.csv"))
    if bio_files:
        bio_dfs = []
        for f in bio_files:
            try:
                bio_dfs.append(pd.read_csv(f, low_memory=False))
            except Exception:
                pass
        if bio_dfs:
            all_bios = pd.concat(bio_dfs, ignore_index=True)
            # Drop cols already computed or duplicated from season stats
            bio_skip = {"PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GP", "PTS", "REB", "AST"}
            all_bios = all_bios.drop(columns=[c for c in bio_skip if c in all_bios.columns], errors="ignore")
            latest_bio = all_bios.groupby("PLAYER_ID").last().reset_index()
            career = career.merge(latest_bio, on="PLAYER_ID", how="left")

    # Join counterpart career stats (built during the clean stage)
    cntr_career = load_dataframe(os.path.join(str(out_dir), "counterpart_career_stats"))
    if cntr_career is not None:
        cntr_career["PLAYER_ID"] = cntr_career["PLAYER_ID"].astype(str)
        career["PLAYER_ID"] = career["PLAYER_ID"].astype(str)
        career = career.merge(cntr_career, on="PLAYER_ID", how="left")
        print(f"  Joined counterpart career stats ({len(cntr_career):,} players)")

    # Season-specific minutes for single-season runs
    target_season = job.get("season_weight_target")
    if target_season and "season" in all_seasons.columns:
        season_rows = all_seasons[all_seasons["season"] == target_season]
        if not season_rows.empty:
            season_agg = season_rows.groupby("PLAYER_ID", as_index=False).agg(
                season_gp=("GP", "sum"),
                season_min=("MIN", "sum"),
            )
            season_agg["season_min"] = season_agg["season_min"].round(1)
            season_agg["season_mpg"] = (season_agg["season_min"] / season_agg["season_gp"].clip(lower=1)).round(2)
            career = career.merge(season_agg, on="PLAYER_ID", how="left")

    # Put identifiers first
    id_cols = [c for c in ["PLAYER_ID", "PLAYER_NAME"] if c in career.columns]
    other_cols = [c for c in career.columns if c not in id_cols]
    career = career[id_cols + other_cols]

    save_dataframe(career, os.path.join(out_dir, "career_stats"))
    print(f"  Career summary: {len(career)} players, {len(career.columns)} columns saved → {out_dir}/career_stats")

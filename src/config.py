"""Configuration utilities for the NBA data pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

DEFAULT_OUTPUT_DIR = Path("data")
DEFAULT_OUTPUT_FORMAT = "csv"
DEFAULT_PIPELINE_STAGES = ["collect"]


def normalize_stage(stage: Any) -> str:
    """Normalize a stage name to lowercase and stripped."""
    return str(stage).strip().lower()


def load_job_request(filepath: str = "job_request.json") -> Dict[str, Any]:
    """Load configuration from a JSON job request file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Job request file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_output_directory(job: Dict[str, Any]) -> Path:
    """Get the output directory from job config."""
    return Path(job.get("output_dir", DEFAULT_OUTPUT_DIR))


def get_output_format(job: Dict[str, Any]) -> str:
    """Get the output format from job config."""
    return str(job.get("output_format", DEFAULT_OUTPUT_FORMAT)).lower()


def get_requested_stages(job: Dict[str, Any]) -> list[str]:
    """Get the requested pipeline stages from job config."""
    stages = job.get("stages", DEFAULT_PIPELINE_STAGES)
    return [normalize_stage(stage) for stage in stages]




def generate_seasons(start_season: str, end_season: str) -> list[str]:
    """Generate an inclusive season list from start to end."""
    start_year = int(start_season.split("-")[0])
    end_year = int(end_season.split("-")[0])
    return [f"{year}-{str(year + 1)[-2:]}" for year in range(start_year, end_year + 1)]


def save_dataframe(df, path_stem) -> None:
    """Write df as both .parquet (pipeline/git) and .csv (validation). path_stem has no extension."""
    from pathlib import Path
    import pandas as pd
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    # Parquet via pyarrow cannot handle object columns that mix strings and floats (e.g. NaN-promoted
    # string columns).  Cast object columns to pandas StringDtype so pyarrow sees a proper null-aware
    # string array.  Use a copy so the CSV retains the original dtypes.
    pq_df = df.copy()
    for col in pq_df.select_dtypes("object").columns:
        pq_df[col] = pq_df[col].astype("string")
    pq_df.to_parquet(stem.with_suffix(".parquet"), index=False)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    print(f"  Saved → {stem}.parquet + .csv")


def load_dataframe(path_stem, columns=None):
    """Read from .parquet (preferred) then .csv fallback. path_stem has no extension."""
    from pathlib import Path
    import pandas as pd
    stem = Path(path_stem)
    parquet = stem.with_suffix(".parquet")
    csv = stem.with_suffix(".csv")
    if parquet.exists():
        return pd.read_parquet(parquet, columns=columns)
    if csv.exists():
        return pd.read_csv(csv, usecols=(lambda c: c in set(columns)) if columns else None, low_memory=False)
    return None


def get_target_stat(job: Dict[str, Any]) -> str:
    """Get the target stat column for the design matrix (e.g. tm_PTS, opp_PTS)."""
    return str(job.get("target_stat", "tm_PTS"))


def build_season_plan(job: Dict[str, Any]) -> list[str]:
    """Build the list of seasons to process from job config.
    Order is controlled by season_order: 'desc' (default, most recent first) or 'asc'."""
    ascending = str(job.get("season_order", "desc")).lower() == "asc"
    if "season_start" in job and "season_end" in job:
        seasons = generate_seasons(job["season_start"], job["season_end"])
        return seasons if ascending else list(reversed(seasons))
    if "seasons" in job:
        seasons = list(job["seasons"])
        return seasons if ascending else list(reversed(seasons))
    raise ValueError("job_request.json must define either season_start/season_end or seasons")

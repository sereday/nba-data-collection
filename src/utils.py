import os
import tempfile
from pathlib import Path

import pandas as pd


def df2xl(df: pd.DataFrame) -> None:
    """Save a DataFrame to a temp CSV and open it in Excel.
    Tries tmp.csv, then tmp1.csv, then tmp2.csv if a file is locked."""
    tmp_dir = Path(tempfile.gettempdir())
    for name in ["tmp.csv", "tmp1.csv", "tmp2.csv"]:
        path = tmp_dir / name
        try:
            df.to_csv(path, index=False)
            os.startfile(str(path))
            return
        except PermissionError:
            continue
    print("df2xl: all temp files are open (tmp.csv, tmp1.csv, tmp2.csv)")

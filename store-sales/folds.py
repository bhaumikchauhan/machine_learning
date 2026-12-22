"""The validation windows (decision 1 in feature_notes.md), shared by every notebook.

01_folds.ipynb builds folds.csv; later notebooks do:
    from folds import load_folds, split
"""
from pathlib import Path

import pandas as pd

FOLDS_CSV = Path(__file__).parent / "folds.csv"


def load_folds(path: Path = FOLDS_CSV) -> pd.DataFrame:
    """The 8 windows: fold (0 = oldest), start_date, end_date (both inclusive)."""
    return pd.read_csv(path, parse_dates=["start_date", "end_date"])


def split(train: pd.DataFrame, folds: pd.DataFrame, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training rows (every day before the window) and validation rows (the window) of one fold."""
    row = folds.loc[folds["fold"] == fold].iloc[0]
    start = row.start_date
    end = row.end_date

    d = train["date"]
    train_data = train.loc[(d < start)]
    validation_data = train.loc[(d >= start) & (d <= end)]

    return train_data, validation_data

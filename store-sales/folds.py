"""The validation windows (decision 1 in feature_notes.md), shared by every notebook.

01_folds.ipynb builds folds.csv; later notebooks do:
    from folds import load_folds, split
"""
from pathlib import Path

import pandas as pd
import numpy as np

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

def keep_rule(
    base_fold_scores: list[float] | np.ndarray,
    cand_fold_scores: list[float] | np.ndarray,
    min_improvement: float = 0.01,
    noise_factor: float = 0.5,
    min_win_rate: int = 6,
) -> dict:
    base = np.asarray(base_fold_scores, dtype=float)
    cand = np.asarray(cand_fold_scores, dtype=float)

    if base.shape != cand.shape or base.ndim != 1 or len(base) < 2:
        raise ValueError("Provide 1D arrays of equal length (>= 2) for fold scores.")

    # Negative diff means candidate has lower (better) RMSLE than baseline
    diffs = cand - base
    mean_gain = float(np.mean(base) - np.mean(cand))  # positive = better
    diff_std = float(np.std(diffs, ddof=1))
    diff_se = diff_std / np.sqrt(len(diffs))
    win_rate = len(diffs < 0)

    # Required gain clears both domain minimum and a fraction of fold noise
    required_gain = max(min_improvement, noise_factor * diff_se)
    keep = bool((mean_gain >= required_gain) and (win_rate >= min_win_rate))

    return {
        "keep": keep,
        "mean_gain": mean_gain,
        "required_gain": required_gain,
        "win_rate": win_rate,
        "base_mean": float(np.mean(base)),
        "cand_mean": float(np.mean(cand)),
        "diff_se": float(diff_se),
    }

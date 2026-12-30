"""The validation windows (decision 1 in feature_notes.md), shared by every notebook.

01_folds.ipynb builds folds.csv; later notebooks do:
    from store_sales import load_folds, split, rmsle, run_cv, keep_rule
"""
from pathlib import Path

import pandas as pd
import numpy as np

HERE = Path(__file__).parent
FOLDS_CSV = HERE / "folds.csv"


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


def rmsle(actual, predicted):
    # sq((from 1 to n((log(predicted + 1) - log(actual + 1))^2))/n)

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    predicted = clip_negatives(predicted)

    log_actual = np.log1p(actual)
    log_pred = np.log1p(predicted)
    return np.sqrt(np.mean((log_pred - log_actual) ** 2))

def clip_negatives(predicted, to_print = True):
    less_than_0_predicted = predicted[predicted < 0]

    if len(less_than_0_predicted) > 0:
        if to_print:
            print("Negative value predicted. Clipping it to 0")
            print(f"Number of negative predictions: {len(less_than_0_predicted)}")
            print(f"Most negative value: {less_than_0_predicted.min()}")
        predicted = np.maximum(predicted, 0)
    return predicted


def run_cv(model, train, folds, return_predictions = False):
    result = []
    oof_parts = []
    cols_to_keep = ["date", "store_nbr", "family", "sales"]

    for fold in folds["fold"]:
        train_data, validation_data = split(train, folds, fold)
        val_data_without_sales = validation_data.drop(columns="sales")
        preds = model(train_data, val_data_without_sales)
        assert len(preds) == len(val_data_without_sales)
        assert ~np.isnan(preds).any()   
        score = rmsle(validation_data["sales"], preds)
        result.append({"fold" : fold, "rmsle" : score})
        out_val = validation_data[cols_to_keep].copy()
        out_val["fold"] = fold
        out_val["prediction"] = clip_negatives(np.asarray(preds), False)

        oof_parts.append(out_val)

    if not return_predictions:
        return pd.DataFrame(result)
    else:
        return (pd.DataFrame(result), pd.concat(oof_parts, axis=0))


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
    win_rate = len([x for x in diffs if x < 0])

    # Required gain clears both domain minimum and a fraction of fold noise
    required_gain = max(min_improvement, noise_factor * diff_se)
    keep = bool((mean_gain >= required_gain) and (win_rate >= min_win_rate))
    result = {
        "keep": keep,
        "mean_gain": mean_gain,
        "required_gain": required_gain,
        "win_rate": win_rate,
        "base_mean": float(np.mean(base)),
        "cand_mean": float(np.mean(cand)),
        "diff_se": float(diff_se),
    }
    print(f"keep rule: {result}")
    return result

"""Step 1 of plan.md: look at the data, one finding at a time.

Run from store-sales/:  venv\\Scripts\\python.exe data_analysis.py dates
"""
import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "kaggle"


def load_train() -> pd.DataFrame:
    return pd.read_csv(DATA / "train.csv", parse_dates=["date"])


def dates(train: pd.DataFrame) -> None:
    """Finding 1: the date range, and days missing for every series."""
    first, last = train["date"].min(), train["date"].max()
    all_days = pd.date_range(first, last, freq="D")
    present = pd.DatetimeIndex(train["date"].unique())
    missing = all_days.difference(present)
    rows_per_day = train.groupby("date").size()

    print(f"rows: {len(train):,}  series: {train.groupby(['store_nbr', 'family']).ngroups:,}")
    print(f"dates: {first.date()} to {last.date()}  ({len(all_days):,} calendar days, {len(present):,} present)")
    print(f"rows per present day: {sorted(rows_per_day.unique())}")
    print(f"missing days ({len(missing)}): {[d.date().isoformat() for d in missing]}")


def zero_series(train: pd.DataFrame) -> None:
    """Finding 2: series that never sell, start late, or stop selling before the end."""
    keys = ["store_nbr", "family"]
    selling = train[train["sales"] > 0]
    first_sale = selling.groupby(keys)["date"].min()
    last_sale = selling.groupby(keys)["date"].max()
    all_series = train.groupby(keys).size().index
    never = all_series.difference(first_sale.index)
    start, end = train["date"].min(), train["date"].max()

    late = first_sale[first_sale > start + pd.Timedelta(days=30)]
    stopped = last_sale[last_sale < end - pd.Timedelta(days=30)]
    print(f"series never selling: {len(never)} of {len(all_series)}")
    print(f"  by family: {pd.Series(never.get_level_values('family')).value_counts().to_dict()}")
    print(f"series whose first sale is >30 days after {start.date()}: {len(late)}")
    print(f"  first-sale dates, most common: {late.dt.date.value_counts().head(8).to_dict()}")
    print(f"series with no sale in the last 30 days (but some before): {len(stopped)}")
    print(f"share of all rows with sales == 0: {(train['sales'] == 0).mean():.1%}")


def scale(train: pd.DataFrame) -> None:
    """Finding 3: how big sales are per family, over the last year."""
    recent = train[train["date"] > train["date"].max() - pd.Timedelta(days=365)]
    per_family = recent.groupby("family")["sales"].agg(
        mean_per_series_day="mean", zero_share=lambda s: (s == 0).mean())
    per_family = per_family.sort_values("mean_per_series_day", ascending=False)
    pd.set_option("display.width", 120)
    print(per_family.round(2).to_string())
    print(f"\nlargest / smallest non-zero family mean: "
          f"{per_family['mean_per_series_day'].max() / per_family['mean_per_series_day'][per_family['mean_per_series_day'] > 0].min():,.0f}x")


FINDINGS = {"dates": dates, "zeros": zero_series, "scale": scale}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "dates"
    FINDINGS[name](load_train())

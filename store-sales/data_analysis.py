"""Step 1 of plan.md: look at the data, one finding at a time (and step 7: the ACF plot).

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


def acf(train: pd.DataFrame, store: int = 44, family: str = "GROCERY I", out: str = "acf.png") -> None:
    """Step 7: the ACF of one series' log1p(sales), as it is and after differencing (last 365 days)."""
    import matplotlib.pyplot as plt
    import numpy as np
    from statsmodels.graphics.tsaplots import plot_acf

    s = train[(train["store_nbr"] == store) & (train["family"] == family)].set_index("date")["sales"]
    s = s[s.index > s.index.max() - pd.Timedelta(days=365)]
    s = np.log1p(s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D")))  # Christmas -> NaN
    s[(s.index.month == 1) & (s.index.day == 1)] = np.nan  # stores closed: log1p 0 vs ~9 would swamp the correlations
    versions = {
        "log1p(sales)": s,
        "minus 7 days ago": s - s.shift(7),
        "minus 7 days ago, then minus yesterday": (s - s.shift(7)).diff(),
    }
    fig, axes = plt.subplots(len(versions), 1, figsize=(9, 8), sharex=True)
    for ax, (title, series) in zip(axes, versions.items()):
        plot_acf(series, ax=ax, lags=28, zero=False, title="", missing="conservative", color="#3b6ea5",
                 vlines_kwargs={"colors": "#3b6ea5", "linewidth": 2})
        ax.set_title(f"ACF of {title}", loc="left", fontsize=10)
        ax.set_ylim(-1, 1)
        ax.set_xticks(range(0, 29, 7))
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("k (days back)")
    fig.suptitle(f"Store {store}, {family}: correlation with itself k days back (shaded: within noise)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


def pacf(train: pd.DataFrame, store: int = 44, family: str = "GROCERY I", out: str = "pacf.png") -> None:
    """Step 7: ACF vs PACF of one series' log1p(sales), last 365 days. The PACF needs no gaps, so the two
    missing days (Christmas, New Year's Day) are filled by interpolation."""
    import matplotlib.pyplot as plt
    import numpy as np
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    s = train[(train["store_nbr"] == store) & (train["family"] == family)].set_index("date")["sales"]
    s = s[s.index > s.index.max() - pd.Timedelta(days=365)]
    s = np.log1p(s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D")))
    s[(s.index.month == 1) & (s.index.day == 1)] = np.nan
    s = s.interpolate()
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    plot_acf(s, ax=axes[0], lags=28, zero=False, title="", color="#3b6ea5",
             vlines_kwargs={"colors": "#3b6ea5", "linewidth": 2})
    plot_pacf(s, ax=axes[1], lags=28, zero=False, title="", method="ywm", color="#3b6ea5",
              vlines_kwargs={"colors": "#3b6ea5", "linewidth": 2})
    for ax, title in zip(axes, ["ACF: plain correlation with k days back",
                                "PACF: what k days back adds once the days in between are known"]):
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylim(-1, 1)
        ax.set_xticks(range(0, 29, 7))
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlabel("k (days back)")
    fig.suptitle(f"Store {store}, {family}, log1p(sales) (shaded: within noise)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


FINDINGS = {"dates": dates, "zeros": zero_series, "scale": scale, "acf": acf, "pacf": pacf}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "dates"
    args = sys.argv[2:]
    FINDINGS[name](load_train(), *([] if name not in ("acf", "pacf") else [int(args[0]), args[1], args[2]] if len(args) == 3 else []))

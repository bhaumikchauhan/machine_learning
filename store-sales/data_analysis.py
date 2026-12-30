"""Step 1 of plan.md: look at the data, one finding at a time (and step 7: ACF plots, candidate series).

Run from store-sales/:  venv\\Scripts\\python.exe data_analysis.py dates
"""
import sys
from pathlib import Path

import numpy as np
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


def candidates(train: pd.DataFrame) -> None:
    """Step 7: shortlists of promotion-driven and low-volume series for the classical models.

    Uses only the two years before the first fold (2015-04-10 to 2017-04-09), so the choice of
    series doesn't depend on the validation windows. Both lists keep full-history series only:
    first sale in the first 30 days of the data, and no gap of more than 28 days without a sale.
    """
    keys = ["store_nbr", "family"]
    first_fold = pd.read_csv(Path(__file__).parent / "folds.csv", parse_dates=["start_date"])["start_date"].min()
    first_sale = train[train["sales"] > 0].groupby(keys)["date"].min()
    early_starters = first_sale[first_sale <= train["date"].min() + pd.Timedelta(days=30)].index

    df = train[(train["date"] < first_fold) & (train["date"] >= first_fold - pd.Timedelta(days=730))]
    df = df.sort_values(keys + ["date"]).copy()
    df["log_sales"] = np.log1p(df["sales"])
    df["promo"] = df["onpromotion"] > 0

    def longest_zero_run(sales: pd.Series) -> int:
        selling = (sales > 0).to_numpy()
        best = current = 0
        for s in selling:
            current = 0 if s else current + 1
            best = max(best, current)
        return best

    per_series = df.groupby(keys).agg(mean_sales=("sales", "mean"), zero_share=("sales", lambda s: (s == 0).mean()),
                                      promo_share=("promo", "mean"))
    per_series["longest_zero_run"] = df.groupby(keys)["sales"].apply(longest_zero_run)
    full = per_series[per_series.index.isin(early_starters) & (per_series["longest_zero_run"] <= 28)]

    # Promotion effect: log1p(sales) minus the same weekday's mean over the previous 4 weeks (the baseline),
    # then the average of that on promotion days minus on other days. Positive = promotions lift sales
    # beyond what the series' own recent past predicts.
    by_series = df.groupby(keys)["log_sales"]
    df["baseline"] = sum(by_series.shift(lag) for lag in (7, 14, 21, 28)) / 4
    df["above_baseline"] = df["log_sales"] - df["baseline"]
    lift = df.dropna(subset=["baseline"]).groupby(keys + ["promo"])["above_baseline"].mean().unstack()
    full = full.join((lift[True] - lift[False]).rename("promo_lift"))

    pd.set_option("display.width", 140)
    print(f"Data used: {(first_fold - pd.Timedelta(days=730)).date()} to {(first_fold - pd.Timedelta(days=1)).date()}")
    print(f"Full-history series: {len(full)} of {len(per_series)}")
    print("\nPromotion-driven: promotions on 20-80% of days (irregular), biggest lift in log1p(sales) over the baseline")
    promo = full[full["promo_share"].between(0.2, 0.8) & (full["mean_sales"] >= 5)]
    print(promo.sort_values("promo_lift", ascending=False).head(10).round(2).to_string())
    print("\nLow-volume with many zeros: 30-60% of days at 0, but never 4 weeks without a sale")
    low = full[full["zero_share"].between(0.3, 0.6)]
    print(low.sort_values("zero_share", ascending=False).head(10).round(2).to_string())


FINDINGS = {"dates": dates, "zeros": zero_series, "scale": scale, "acf": acf, "pacf": pacf,
            "candidates": candidates}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "dates"
    args = sys.argv[2:]
    FINDINGS[name](load_train(), *([] if name not in ("acf", "pacf") else [int(args[0]), args[1], args[2]] if len(args) == 3 else []))

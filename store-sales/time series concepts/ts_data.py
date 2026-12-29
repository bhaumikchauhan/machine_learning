"""Shared helpers for the time series concept notebooks: data loaders (cached locally) and one plot style.

Data sources (none of them is the Kaggle competition data):
- Stock prices: Yahoo Finance through `yfinance`, cached in data/ (gitignored).
- CO2: Mauna Loa weekly CO2, bundled with statsmodels (offline).
- AirPassengers: monthly airline passengers 1949-1960 (Box & Jenkins), from the public Rdatasets mirror.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

# One palette for every notebook: blue for the main series, then orange, green, grey.
BLUE, ORANGE, GREEN, GREY, RED = "#3b6ea5", "#d9822b", "#3a9e6b", "#8c8c8c", "#c23b3b"


def style() -> None:
    """Thin lines, light grid, no top/right frame."""
    plt.rcParams.update({
        "figure.figsize": (10, 4), "figure.dpi": 100,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.8,
        "axes.titlelocation": "left", "axes.titlesize": 11,
        "lines.linewidth": 1.6, "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN, GREY, RED]),
    })


def load_stock(ticker: str, start: str = "2022-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    """Daily Open/High/Low/Close/Volume for one ticker, downloaded once and then read from data/."""
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{ticker}_{start}_{end}.csv"
    if not path.exists():
        import yfinance as yf
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):  # newer yfinance: (field, ticker) columns
            df.columns = df.columns.get_level_values(0)
        df.to_csv(path)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_co2() -> pd.Series:
    """Monthly mean CO2 (ppm) at Mauna Loa, 1958-2001: a clear trend and a constant-size yearly season."""
    import statsmodels.api as sm
    weekly = sm.datasets.co2.load_pandas().data["co2"]
    return weekly.resample("MS").mean().interpolate().rename("co2")


def load_air_passengers() -> pd.Series:
    """Monthly airline passengers (thousands), 1949-1960: a yearly season that grows with the level."""
    DATA.mkdir(exist_ok=True)
    path = DATA / "AirPassengers.csv"
    if not path.exists():
        url = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/AirPassengers.csv"
        pd.read_csv(url).to_csv(path, index=False)
    raw = pd.read_csv(path)
    return pd.Series(raw["value"].to_numpy(), index=pd.date_range("1949-01-01", periods=len(raw), freq="MS"),
                     name="passengers")


def adf_kpss(series: pd.Series, name: str = "", kpss_regression: str = "c") -> dict:
    """ADF and KPSS p-values in one row, with what each test concludes at 5%."""
    import warnings
    from statsmodels.tsa.stattools import adfuller, kpss
    x = pd.Series(series).dropna()
    with warnings.catch_warnings():  # KPSS p-values are only tabulated between 0.01 and 0.10; ADF warns about its return type
        warnings.simplefilter("ignore")
        adf_p = adfuller(x, autolag="AIC")[1]
        kpss_p = kpss(x, regression=kpss_regression, nlags="auto")[1]
    return {"series": name,
            "ADF p": round(adf_p, 4), "ADF says": "stationary" if adf_p < 0.05 else "unit root (non-stationary)",
            f"KPSS({kpss_regression}) p": round(kpss_p, 4),
            "KPSS says": "non-stationary" if kpss_p < 0.05 else "stationary"}

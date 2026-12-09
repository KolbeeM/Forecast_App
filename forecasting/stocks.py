"""Download stock (or index / crypto) prices from Yahoo Finance."""
from __future__ import annotations

import pandas as pd

from .data import DataError

PERIODS = {"1 year": "1y", "2 years": "2y", "5 years": "5y", "10 years": "10y", "All available": "max"}
INTERVALS = {"Daily": "1d", "Weekly": "1wk", "Monthly": "1mo"}
_PERIOD_LENGTH = {"1wk": pd.DateOffset(weeks=1), "1mo": pd.DateOffset(months=1)}


def fetch_prices(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Price history for one ticker, as a table with a Date column.

    Prices are adjusted for splits and dividends. Columns: Date, Close, Open,
    High, Low, Volume. For weekly or monthly data the current, unfinished
    week or month is dropped so every row is a complete period.
    Raises DataError with a readable message for unknown tickers or network problems.
    """
    import yfinance as yf  # imported here so the rest of the app works without it

    ticker = ticker.strip().upper()
    if not ticker:
        raise DataError("Type a ticker symbol, for example AAPL.")
    try:
        hist = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
    except Exception as exc:
        raise DataError(f"Could not reach Yahoo Finance ({exc}). Check your internet connection and try again.")
    if hist is None or hist.empty or hist["Close"].dropna().empty:
        raise DataError(f"No prices found for '{ticker}'. Check the symbol: for example AAPL, MSFT, "
                        "^GSPC (S&P 500) or BTC-USD (Bitcoin).")

    hist = hist[["Close", "Open", "High", "Low", "Volume"]].dropna(subset=["Close"])
    hist.index = pd.DatetimeIndex(hist.index).tz_localize(None).normalize()
    if interval in _PERIOD_LENGTH:
        if hist.index[-1] + _PERIOD_LENGTH[interval] > pd.Timestamp.today().normalize():
            hist = hist.iloc[:-1]
    out = hist.round(4).reset_index()
    out.columns = ["Date", "Close", "Open", "High", "Low", "Volume"]
    return out

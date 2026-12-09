"""Loading, cleaning and splitting the time series."""
from __future__ import annotations

import csv
import io

import numpy as np
import pandas as pd


class DataError(ValueError):
    """A problem with the user's data, with a message that is safe to show in the UI."""


# Season length to suggest for each pandas frequency code.
SEASON_BY_FREQ = {"MS": 12, "ME": 12, "M": 12, "QS": 4, "QE": 4, "Q": 4,
                  "W": 52, "D": 7, "B": 5, "h": 24, "H": 24, "YS": 1, "YE": 1, "Y": 1}


def _sniff_delimiter(raw: bytes) -> str:
    """Comma, semicolon, tab or pipe: whichever the first lines are split by."""
    sample = raw[:20000].decode("utf-8", errors="strict")
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def load_csv(file) -> pd.DataFrame:
    """Read an uploaded CSV, raising DataError with a readable message on failure."""
    try:
        raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
        if not raw:
            raise DataError("The file is empty.")
        df = pd.read_csv(io.BytesIO(raw), sep=_sniff_delimiter(raw))
    except DataError:
        raise
    except UnicodeDecodeError:
        raise DataError("The file is not plain text. Please upload a CSV (comma-separated) file.")
    except Exception as exc:  # pandas raises several parser errors
        raise DataError(f"Could not read the file as a CSV: {exc}")
    if df.shape[1] < 2:
        raise DataError("The CSV needs at least two columns: a date column and a numeric column.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def date_candidates(df: pd.DataFrame) -> list[str]:
    """Columns where most values parse as dates (best guesses first)."""
    found = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            continue  # plain numbers are almost never dates
        parsed = pd.to_datetime(s, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.8:
            found.append(col)
    return found


def numeric_candidates(df: pd.DataFrame, exclude: str | None = None) -> list[str]:
    """Columns where most values are numbers."""
    out = []
    for col in df.columns:
        if col == exclude:
            continue
        if pd.to_numeric(df[col], errors="coerce").notna().mean() >= 0.8:
            out.append(col)
    return out


def prepare_series(df: pd.DataFrame, date_col: str, target_col: str, missing: str) -> tuple[pd.Series, dict]:
    """Turn two columns into a clean, sorted, regularly spaced series.

    Steps: parse dates, drop rows with unreadable dates, make the target numeric,
    average duplicate dates, put the series on a regular calendar (when the
    frequency can be inferred), then handle missing values with `missing`:
    "interpolate", "ffill" or "drop".
    Returns the series and a report of what was done.
    """
    report = {}
    dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    values = pd.to_numeric(df[target_col], errors="coerce")
    if values.notna().sum() == 0:
        raise DataError(f"'{target_col}' has no numeric values. Pick a numeric target column.")
    if dates.notna().sum() == 0:
        raise DataError(f"'{date_col}' could not be read as dates. Pick another date column.")

    report["bad_dates_dropped"] = int(dates.isna().sum())
    report["non_numeric_to_missing"] = int((values.isna() & df[target_col].notna()).sum())
    s = pd.Series(values.values, index=dates).loc[dates.notna().values].sort_index()

    dupes = int(s.index.duplicated().sum())
    if dupes:
        s = s.groupby(level=0).mean()
    report["duplicate_dates_averaged"] = dupes

    freq = infer_frequency(pd.DatetimeIndex(s.index))
    if freq is not None:
        full = pd.date_range(s.index[0], s.index[-1], freq=freq)
        added = len(full.difference(s.index))
        if added and len(full) <= 3 * len(s):
            s = s.reindex(full.union(s.index))
            s = s.loc[s.index.isin(full)]
            report["missing_dates_added"] = added
        s.index.freq = None
    report["frequency"] = freq or "irregular"

    n_missing = int(s.isna().sum())
    report["missing_values"] = n_missing
    if n_missing:
        if missing == "interpolate":
            s = s.interpolate(limit_direction="both")
        elif missing == "ffill":
            s = s.ffill().bfill()
        else:
            s = s.dropna()
    report["missing_method"] = missing
    s.name = target_col
    return s.astype(float), report


def infer_frequency(idx: pd.DatetimeIndex) -> str | None:
    """Guess the series' frequency, even when some dates are missing.

    pandas' infer_freq needs a gap-free index, so if it fails we look at the
    median step between dates and check which calendar the dates sit on
    (e.g. monthly data dated on the 1st is "MS", on month ends "ME").
    Returns None when the dates are irregular.
    """
    if len(idx) < 3:
        return None
    freq = pd.infer_freq(idx)
    if freq is not None:
        return freq
    days = pd.Series(idx).diff().median() / pd.Timedelta(days=1)
    starts, ends = (idx.day == 1).all(), idx.is_month_end.all()
    if days < 1:
        hours = round(days * 24)
        return "h" if hours == 1 else (f"{hours}h" if hours >= 1 else None)
    if round(days) == 1:
        # Trading-day data (stock prices) has no weekends: use business days.
        return "B" if (idx.dayofweek < 5).all() else "D"
    if round(days) == 7:
        return f"W-{idx[0].day_name()[:3].upper()}"
    for lo, hi, start_code, end_code in [(27, 32, "MS", "ME"), (88, 93, "QS", "QE"), (360, 370, "YS", "YE")]:
        if lo <= days <= hi:
            if starts:
                return start_code
            if ends:
                return end_code
    return None


def suggested_season(freq: str) -> int:
    """A sensible default season length for a pandas frequency string."""
    base = freq.split("-")[0] if freq else ""
    return SEASON_BY_FREQ.get(base, 1)


def train_test_split(s: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    """Simple holdout: the last `horizon` points are the test set."""
    return s.iloc[:-horizon], s.iloc[-horizon:]


def check_length(n: int, horizon: int, season: int) -> None:
    """Raise DataError if there is too little data for the chosen horizon."""
    need = max(2 * horizon, horizon + 2 * season, horizon + 10)
    if n < need:
        raise DataError(
            f"Only {n} rows after cleaning, but a horizon of {horizon} with season length {season} "
            f"needs at least {need}. Shorten the horizon or use more data.")


def future_index(index: pd.DatetimeIndex, freq: str, horizon: int) -> pd.DatetimeIndex:
    """Dates for the next `horizon` periods after the end of the series."""
    if freq and freq != "irregular":
        return pd.date_range(index[-1], periods=horizon + 1, freq=freq)[1:]
    step = pd.Series(index).diff().median()
    return pd.DatetimeIndex([index[-1] + step * (i + 1) for i in range(horizon)])

"""Error metrics and the comparison table."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(actual, pred) -> float:
    """Root mean squared error: penalises big misses; same units as the data."""
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(pred)) ** 2)))


def mae(actual, pred) -> float:
    """Mean absolute error: the average miss, in the data's units."""
    return float(np.mean(np.abs(np.asarray(actual) - np.asarray(pred))))


def mape(actual, pred) -> float:
    """Mean absolute percentage error (%). Skips zero actuals, where it is undefined."""
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    mask = a != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def interval_coverage(actual, lower, upper) -> float:
    """Share of actual values (%) that fall inside the prediction interval."""
    a = np.asarray(actual)
    return float(np.mean((a >= lower) & (a <= upper)) * 100)


def comparison_table(actual, forecasts: dict, families: dict, benchmark: str | None) -> pd.DataFrame:
    """One row per model with RMSE, MAE, MAPE, rank, and whether it beats the benchmark."""
    rows = []
    for name, out in forecasts.items():
        f = out["forecast"]
        rows.append({"Model": name, "Type": families[name], "RMSE": rmse(actual, f),
                     "MAE": mae(actual, f), "MAPE (%)": mape(actual, f)})
    table = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))
    if benchmark and benchmark in forecasts:
        bench = table.loc[table["Model"] == benchmark, "RMSE"].iloc[0]
        table["vs benchmark"] = [
            "benchmark" if m == benchmark else (f"{(1 - r / bench) * 100:.0f}% better" if r < bench
                                                 else f"{(r / bench - 1) * 100:.0f}% worse")
            for m, r in zip(table["Model"], table["RMSE"])]
    return table

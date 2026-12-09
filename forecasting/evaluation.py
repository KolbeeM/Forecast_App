"""Back-testing, ensembles, empirical prediction intervals and residual tests.

The evaluation design keeps the final holdout honest:

    |------------- training data -------------|---- holdout ----|
    |  fit  | bt 1 |                                              (window 1)
    |     fit      | bt 2 |                                       (window 2)
    |         fit         | bt 3 |                                (window 3)

Back-test windows (bt) live inside the training data. They rank the models,
pick the ensemble members and size the prediction intervals. The holdout is
used once, at the end, to score everything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from . import metrics
from .models import MODELS, run_model

ENSEMBLE = "Ensemble (top 3)"


def forecast(name: str, y: np.ndarray, horizon: int, season: int, options: dict, log: bool) -> dict:
    """Run one model, optionally on log(y), and return results in the original units."""
    y = np.asarray(y, dtype=float)
    res = run_model(name, np.log(y) if log else y, horizon, season, options)
    if log:
        for key in ("forecast", "lower", "upper"):
            if key in res:
                res[key] = np.exp(res[key])
    return res


def max_windows(n_train: int, horizon: int, min_train: int) -> int:
    """How many back-test windows fit in the training data."""
    return max(0, (n_train - min_train) // horizon)


def backtest(y: np.ndarray, names: list[str], horizon: int, season: int, options: dict,
             log: bool, n_windows: int) -> pd.DataFrame:
    """Rolling-origin back-test with an expanding training window.

    Returns one row per (model, window, step) with actual, forecast and error.
    A model that fails in a window is skipped for that window.
    """
    rows = []
    n = len(y)
    for w in range(n_windows):
        cutoff = n - (n_windows - w) * horizon
        train, actual = y[:cutoff], y[cutoff:cutoff + horizon]
        for name in names:
            try:
                f = forecast(name, train, horizon, season, options, log)["forecast"]
            except Exception:
                continue
            for step in range(horizon):
                rows.append({"model": name, "window": w + 1, "step": step + 1,
                             "actual": actual[step], "forecast": f[step], "error": actual[step] - f[step]})
    return pd.DataFrame(rows)


def add_ensemble(bt: pd.DataFrame, members: list[str]) -> pd.DataFrame:
    """Append the ensemble's back-test rows (the mean of its members' forecasts)."""
    part = bt[bt["model"].isin(members)]
    ens = part.groupby(["window", "step"]).agg(actual=("actual", "first"), forecast=("forecast", "mean")).reset_index()
    ens["error"] = ens["actual"] - ens["forecast"]
    ens["model"] = ENSEMBLE
    return pd.concat([bt, ens], ignore_index=True)


def leaderboard(bt: pd.DataFrame) -> pd.DataFrame:
    """Average RMSE, MAE and MAPE over the windows, plus how many windows each model won."""
    per_window = bt.groupby(["model", "window"]).apply(
        lambda g: pd.Series({"RMSE": metrics.rmse(g["actual"], g["forecast"]),
                             "MAE": metrics.mae(g["actual"], g["forecast"]),
                             "MAPE (%)": metrics.mape(g["actual"], g["forecast"])}),
        include_groups=False).reset_index()
    winners = per_window.loc[per_window.groupby("window")["RMSE"].idxmin(), "model"].value_counts()
    board = per_window.groupby("model")[["RMSE", "MAE", "MAPE (%)"]].mean()
    board["RMSE spread (sd)"] = per_window.groupby("model")["RMSE"].std()
    board["Windows won"] = winners.reindex(board.index).fillna(0).astype(int)
    board = board.sort_values("RMSE").reset_index().rename(columns={"model": "Model"})
    board.insert(0, "Rank", range(1, len(board) + 1))
    return board


def pick_ensemble(board: pd.DataFrame, k: int = 3) -> list[str]:
    """The k best non-benchmark models by back-test RMSE."""
    candidates = [m for m in board["Model"] if m in MODELS and MODELS[m][1] != "Benchmark"]
    return candidates[:k]


def error_by_step(bt: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error at each forecast step (rows: step, columns: model)."""
    return bt.assign(abs_error=bt["error"].abs()).pivot_table(index="step", columns="model", values="abs_error")


def empirical_intervals(bt: pd.DataFrame, model: str, point: np.ndarray, levels=(80, 95)) -> dict:
    """Prediction intervals sized from the model's own back-test errors.

    Errors usually grow with the forecast step, roughly like sqrt(step) for a
    random walk. So each back-test error is divided by sqrt(step), the chosen
    quantile of their absolute values is taken, and multiplied back by sqrt(step)
    for each future step. No distribution is assumed.
    """
    part = bt[bt["model"] == model]
    if len(part) < 8:
        return {}
    scaled = (part["error"] / np.sqrt(part["step"])).abs()
    steps = np.sqrt(np.arange(1, len(point) + 1))
    out = {}
    for lvl in levels:
        half = np.quantile(scaled, lvl / 100) * steps
        out[lvl] = (point - half, point + half)
    return out


def ljung_box(resid: np.ndarray, season: int) -> dict:
    """Ljung-Box test: are the residuals white noise (no pattern left)?"""
    resid = np.asarray(resid, float)
    resid = resid[np.isfinite(resid)]
    lags = int(min(max(10, 2 * season), len(resid) // 4))
    if lags < 1:
        return {}
    p = float(acorr_ljungbox(resid, lags=[lags])["lb_pvalue"].iloc[0])
    if p >= 0.05:
        verdict = (f"p = {p:.3f} ≥ 0.05: the residuals look like **white noise**. The model has captured "
                   "the patterns in the data; what's left is random.")
    else:
        verdict = (f"p = {p:.3f} < 0.05: the residuals still have **autocorrelation**. There is a pattern "
                   "the model missed, so a better model could do better. Check the ACF below for the lags involved.")
    return {"lags": lags, "p": p, "white_noise": p >= 0.05, "verdict": verdict}

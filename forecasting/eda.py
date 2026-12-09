"""Exploratory analysis: decomposition, autocorrelation and stationarity tests."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def decompose(s: pd.Series, season: int):
    """Additive trend / season / residual split, or None if the series is too short."""
    if season <= 1 or len(s) < 2 * season:
        return None
    return seasonal_decompose(s.reset_index(drop=True), period=season, model="additive")


def autocorrelation(s: pd.Series, nlags: int) -> tuple[np.ndarray, float]:
    """ACF values and the approximate 95% significance bound."""
    nlags = min(nlags, len(s) // 2 - 1)
    return acf(s, nlags=nlags), 1.96 / np.sqrt(len(s))


def partial_autocorrelation(s: pd.Series, nlags: int) -> tuple[np.ndarray, float]:
    """PACF values and the approximate 95% significance bound."""
    nlags = min(nlags, len(s) // 2 - 1)
    return pacf(s, nlags=nlags, method="ywm"), 1.96 / np.sqrt(len(s))


def stationarity(s: pd.Series) -> dict:
    """ADF and KPSS tests with a plain-language verdict.

    ADF null: the series has a unit root (not stationary).
    KPSS null: the series is stationary.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_p = adfuller(s.dropna(), autolag="AIC")[1]
        kpss_p = kpss(s.dropna(), regression="c", nlags="auto")[1]
    adf_says = adf_p < 0.05      # True = stationary
    kpss_says = kpss_p >= 0.05   # True = stationary
    if adf_says and kpss_says:
        verdict = "Both tests agree the series is **stationary**. Differencing is probably not needed (d = 0)."
    elif not adf_says and not kpss_says:
        verdict = ("Both tests agree the series is **not stationary** (it has a trend or drifting level). "
                   "Use differencing (d = 1) in ARIMA, or let the ML models learn differences.")
    else:
        verdict = ("The tests **disagree**, so the series is borderline. Try d = 1 and compare the "
                   "test-set errors with d = 0.")
    return {"adf_p": adf_p, "kpss_p": kpss_p, "verdict": verdict}

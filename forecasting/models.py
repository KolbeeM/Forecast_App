"""Forecasting models.

Every model has the same signature: ``model(y, horizon, season, **options)``,
where ``y`` is a 1-D numpy array of training values. It returns a dict with
``forecast`` (array of length ``horizon``) and, where the model provides them,
``lower`` / ``upper`` 95% prediction bounds. ``resid`` holds the one-step-ahead
residuals on the training data (used for the residual diagnostics), and the
ML models also return ``importance`` (feature name -> importance).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ---------------------------------------------------------------- benchmarks
def naive(y, horizon, season, **_):
    """Repeat the last observed value."""
    return {"forecast": np.repeat(y[-1], horizon), "resid": np.diff(y)}


def seasonal_naive(y, horizon, season, **_):
    """Repeat the last full season (falls back to naive if season is 1)."""
    if season <= 1 or len(y) < season:
        return naive(y, horizon, season)
    last = y[-season:]
    return {"forecast": np.array([last[i % season] for i in range(horizon)]), "resid": y[season:] - y[:-season]}


# -------------------------------------------------------------- econometric
def holt_winters(y, horizon, season, trend="add", seasonal="add", damped=False, **_):
    """Holt-Winters exponential smoothing (statsmodels)."""
    use_season = seasonal if (season > 1 and len(y) >= 2 * season) else None
    if use_season == "mul" and (y <= 0).any():
        use_season = "add"  # multiplicative seasonality needs positive data
    model = ExponentialSmoothing(
        y, trend=trend, damped_trend=bool(damped and trend),
        seasonal=use_season, seasonal_periods=season if use_season else None,
        initialization_method="estimated")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit()
    return {"forecast": np.asarray(fit.forecast(horizon)), "resid": np.asarray(y - fit.fittedvalues)}


def sarima(y, horizon, season, order=(1, 1, 1), seasonal_order=(0, 1, 1), **_):
    """(Seasonal) ARIMA (statsmodels SARIMAX) with 95% prediction intervals."""
    s_order = tuple(seasonal_order) + (season,) if season > 1 else (0, 0, 0, 0)
    model = SARIMAX(y, order=tuple(order), seasonal_order=s_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = model.fit(disp=False)
    pred = fit.get_forecast(horizon)
    ci = np.asarray(pred.conf_int(alpha=0.05))
    burn = order[1] + s_order[1] * s_order[3]  # the first residuals are start-up noise from differencing
    return {"forecast": np.asarray(pred.predicted_mean), "lower": ci[:, 0], "upper": ci[:, 1],
            "resid": np.asarray(fit.resid)[burn:]}


# ------------------------------------------------------- machine learning
def make_features(history: np.ndarray, n_lags: int, season: int, position: int) -> list[float]:
    """Features for predicting the value right after ``history``.

    lag_1..lag_n, rolling means over 3 and over one season, and the position
    within the season (e.g. month of year). Built by hand, no libraries.
    """
    lags = list(history[-1:-n_lags - 1:-1])
    roll3 = float(np.mean(history[-3:]))
    roll_s = float(np.mean(history[-max(season, 2):]))
    return lags + [roll3, roll_s, position % max(season, 1)]


def feature_names(n_lags: int) -> list[str]:
    """Names matching the columns that make_features returns."""
    return [f"lag_{i}" for i in range(1, n_lags + 1)] + ["rolling_mean_3", "rolling_mean_season", "season_position"]


def _ml_forecast(regressor, y, horizon, season, n_lags=12, difference=True):
    """Train a regressor on lag features and forecast recursively.

    If ``difference`` is on, the model learns period-to-period changes and the
    forecast is added back up. Tree models cannot predict values outside the
    range they were trained on, so this lets them follow a trend.
    """
    n_lags = max(1, min(n_lags, len(y) // 3))
    series = np.diff(y) if difference else y.astype(float)
    offset = 1 if difference else 0  # position of series[i] in the original y
    start = max(n_lags, season, 3)
    if len(series) - start < 10:
        raise ValueError("Not enough training rows for the ML model; lower the number of lags.")
    X = [make_features(series[:t], n_lags, season, t + offset) for t in range(start, len(series))]
    target = series[start:]
    regressor.fit(np.array(X), target)
    # Honest residuals, never from rows a model trained on: out-of-bag predictions
    # for the random forest, 5-fold blocked cross-validation for gradient boosting
    # (its in-sample residuals are near zero because it memorises the training data).
    fitted = getattr(regressor, "oob_prediction_", None)
    if fitted is None:
        fitted = cross_val_predict(clone(regressor), np.array(X), target, cv=KFold(5))
    resid = target - fitted

    history = list(series)
    preds = []
    for step in range(horizon):  # recursive: each prediction becomes the next lag
        t = len(history)
        x = make_features(np.array(history), n_lags, season, t + offset)
        p = float(regressor.predict(np.array([x]))[0])
        history.append(p)
        preds.append(p)
    preds = np.array(preds)
    if difference:
        preds = y[-1] + np.cumsum(preds)
    importance = dict(zip(feature_names(n_lags), regressor.feature_importances_))
    return {"forecast": preds, "resid": resid, "importance": importance}


def random_forest(y, horizon, season, n_lags=12, difference=True, n_estimators=300, **_):
    """Random forest on hand-built lag features (scikit-learn)."""
    reg = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=2, random_state=42,
                                oob_score=True, n_jobs=-1)
    return _ml_forecast(reg, y, horizon, season, n_lags, difference)


def gradient_boosting(y, horizon, season, n_lags=12, difference=True, n_estimators=300, **_):
    """Gradient boosting on hand-built lag features (scikit-learn)."""
    reg = GradientBoostingRegressor(n_estimators=n_estimators, learning_rate=0.05, max_depth=3,
                                    subsample=0.8, random_state=42)
    return _ml_forecast(reg, y, horizon, season, n_lags, difference)


# Registry used by the UI: name -> (function, family, one-line description)
MODELS = {
    "Naive": (naive, "Benchmark", "Every future value equals the last observed value."),
    "Seasonal Naive": (seasonal_naive, "Benchmark", "Repeats the last full season. The bar every model should beat."),
    "Holt-Winters": (holt_winters, "Econometric", "Exponential smoothing of level, trend and season."),
    "SARIMA": (sarima, "Econometric", "Seasonal ARIMA with your chosen (p,d,q)(P,D,Q) orders."),
    "Random Forest": (random_forest, "Machine learning", "Averages many decision trees fit on lag features."),
    "Gradient Boosting": (gradient_boosting, "Machine learning", "Trees added one at a time, each fixing the last one's errors."),
}


def run_model(name: str, y: np.ndarray, horizon: int, season: int, options: dict) -> dict:
    """Run one model by name with its options."""
    func = MODELS[name][0]
    return func(np.asarray(y, dtype=float), horizon, season, **options.get(name, {}))

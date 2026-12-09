"""'Show me the code': a standalone Python script that reproduces one model."""
from __future__ import annotations

HEADER = '''import numpy as np
import pandas as pd

# 1. Load and clean the data
df = pd.read_csv("{file}")
s = pd.Series(pd.to_numeric(df["{target}"], errors="coerce").values,
              index=pd.to_datetime(df["{date}"], errors="coerce", format="mixed"))
s = s[s.index.notna()].sort_index().groupby(level=0).mean()
s = s.{missing}.iloc[-{last_n}:]
{log_line}
# 2. Holdout split: the last {h} periods are the test set
h, season = {h}, {season}
train, test = y[:-h], y[-h:]
'''

FOOTER = '''{unlog}
# 4. Score it
actual = s.values[-h:]
rmse = np.sqrt(np.mean((actual - forecast) ** 2))
mae = np.mean(np.abs(actual - forecast))
mape = np.mean(np.abs((actual - forecast) / actual)) * 100
print(f"RMSE {{rmse:.2f}}  MAE {{mae:.2f}}  MAPE {{mape:.2f}}%")
'''

BODIES = {
    "Naive": '''
# 3. Naive: every forecast equals the last training value
forecast = np.repeat(train[-1], h)
''',
    "Seasonal Naive": '''
# 3. Seasonal naive: repeat the last season
last = train[-season:]
forecast = np.array([last[i % season] for i in range(h)])
''',
    "Holt-Winters": '''
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# 3. Holt-Winters exponential smoothing
model = ExponentialSmoothing(train, trend={trend!r}, damped_trend={damped},
                             seasonal={seasonal!r}, seasonal_periods={sp},
                             initialization_method="estimated").fit()
forecast = model.forecast(h)
''',
    "SARIMA": '''
from statsmodels.tsa.statespace.sarimax import SARIMAX

# 3. SARIMA{order}x{sorder}
model = SARIMAX(train, order={order}, seasonal_order={sorder},
                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
forecast = model.get_forecast(h).predicted_mean
''',
    "ML": '''
from sklearn.ensemble import {cls}

# 3. {name} on hand-built features, forecasting recursively
n_lags, difference = {n_lags}, {difference}

def make_features(history, position):
    lags = list(history[-1:-n_lags - 1:-1])
    return lags + [np.mean(history[-3:]), np.mean(history[-max(season, 2):]), position % max(season, 1)]

series = np.diff(train) if difference else train
offset = 1 if difference else 0
start = max(n_lags, season, 3)
X = [make_features(series[:t], t + offset) for t in range(start, len(series))]
model = {ctor}
model.fit(np.array(X), series[start:])

history = list(series)
for _ in range(h):  # each prediction becomes the next step's lag 1
    x = make_features(np.array(history), len(history) + offset)
    history.append(model.predict([x])[0])
forecast = np.array(history[-h:])
if difference:
    forecast = train[-1] + np.cumsum(forecast)
''',
}

CTORS = {
    "Random Forest": ("RandomForestRegressor",
                      "RandomForestRegressor(n_estimators={n}, min_samples_leaf=2, random_state=42)"),
    "Gradient Boosting": ("GradientBoostingRegressor",
                          "GradientBoostingRegressor(n_estimators={n}, learning_rate=0.05, max_depth=3, "
                          "subsample=0.8, random_state=42)"),
}
MISSING = {"interpolate": "interpolate(limit_direction=\"both\")", "ffill": "ffill().bfill()", "drop": "dropna()"}


def generate(model: str, options: dict, *, file: str, date: str, target: str, missing: str,
             last_n: int, horizon: int, season: int, log: bool) -> str | None:
    """Python for one model with the current settings, or None for the ensemble."""
    head = HEADER.format(file=file, target=target, date=date, missing=MISSING[missing], last_n=last_n,
                         h=horizon, season=season,
                         log_line="y = np.log(s.values)  # fit on the log scale\n" if log else "y = s.values\n")
    opts = options.get(model, {})
    if model in ("Naive", "Seasonal Naive"):
        body = BODIES[model]
    elif model == "Holt-Winters":
        seasonal = opts.get("seasonal") if season > 1 else None
        body = BODIES[model].format(trend=opts.get("trend"), damped=bool(opts.get("damped")) and bool(opts.get("trend")),
                                    seasonal=seasonal, sp=season if seasonal else None)
    elif model == "SARIMA":
        sorder = tuple(opts.get("seasonal_order", (0, 1, 1))) + (season,) if season > 1 else (0, 0, 0, 0)
        body = BODIES[model].format(order=tuple(opts.get("order", (1, 1, 1))), sorder=sorder)
    elif model in CTORS:
        cls, ctor = CTORS[model]
        body = BODIES["ML"].format(cls=cls, name=model, n_lags=opts.get("n_lags", 12),
                                   difference=opts.get("difference", True),
                                   ctor=ctor.format(n=opts.get("n_estimators", 300)))
    else:
        return None
    unlog = "forecast = np.exp(forecast)  # back to the original units\n" if log else ""
    return head + body + FOOTER.format(unlog=unlog)

## About this app

**Forecasting Studio** takes any CSV with a date column and a numeric column, cleans it, and compares
benchmark, econometric and machine-learning forecasts on data the models have not seen.

### The data
- **Your CSV**: pick the date column and the numeric target. Dates are parsed and sorted. Duplicate dates
  are averaged. If dates are missing from a regular calendar, they are added back as missing values.
- **Missing values** are handled with the method you choose: *interpolate* (default), *forward fill* or *drop*.
- **Date range**: the "last N periods" slider keeps only recent history.
- **Stock prices**: type a ticker and the app downloads its price history from Yahoo Finance
  (adjusted for splits and dividends). Daily prices are on trading days, so market holidays show up
  as missing dates and are filled by interpolation. Stock prices are close to a *random walk*, so
  the **Naive** model is the benchmark and is often the hardest to beat.
- **Samples**: the classic *Air Passengers* series (monthly airline passengers, 1949–1960: trend and growing
  seasonality) and a synthetic *daily store sales* series (weekly pattern and a few gaps).

### How the models are tested
1. The last *h* periods (*h* = the forecast horizon) are the **holdout**, set aside until the end.
2. A **rolling back-test** runs inside the training data: each model is refit on a growing window and
   forecasts the next *h* periods, several times (the *Back-test windows* slider). The **Back-test** tab
   ranks the models by their average error over these windows.
3. The back-test also picks the **ensemble** (the average of the top 3 models) and sizes each model's
   **prediction bands**.
4. Finally every model is fit on all the training data and scored **once** on the holdout.

The **Future forecast** tab then refits the chosen model on all the data and forecasts past the end.

### Prediction bands
Each model's 80% and 95% bands come from its own back-test errors. Errors grow with the forecast step,
roughly like √step, so each error is divided by √step, the 80th / 95th percentile of their sizes is
taken, and the band is that width times √step. No normal distribution is assumed. The comparison
table shows how many actual values fell inside: close to 80% and 95% means the bands are honest.

### The models
| Model | Type | How it works |
|---|---|---|
| Naive | Benchmark | Every forecast equals the last value. |
| Seasonal Naive | Benchmark | Repeats the last season (e.g. last year's months). **The bar to beat.** |
| Holt-Winters | Econometric | Exponential smoothing of level, trend and seasonality (statsmodels). |
| SARIMA | Econometric | Seasonal ARIMA; you set (p,d,q)(P,D,Q). Gives 95% prediction intervals. |
| Random Forest | Machine learning | scikit-learn, on hand-built features (below). |
| Gradient Boosting | Machine learning | scikit-learn, on the same features. |

**ML features (built by hand):** lags 1…*L*, a 3-period rolling mean, a one-season rolling mean, and the
position in the season (e.g. month). The ML models forecast **recursively**: each prediction becomes a lag for
the next step. By default they learn **period-to-period changes**, because tree models cannot predict values
outside the range they were trained on, so on trending data they would otherwise flatten out.

**Log transform** (optional): models are fit on log(*y*) and forecasts are converted back. This suits series
like Air Passengers whose seasonal swings grow with the level.

### Reading the metrics
- **RMSE**: root mean squared error, in the data's units. Big misses count extra.
- **MAE**: mean absolute error, the average miss in the data's units.
- **MAPE**: the average miss as a % of the actual value; easy to compare across datasets (undefined at zero).
- **vs benchmark**: how much lower (or higher) a model's RMSE is than the seasonal-naive forecast.
  A model that can't beat it isn't worth its complexity.

Models are ranked by RMSE. One holdout is a single test, so small differences between models may be luck.

### Reading the plots
- **Gray** is training data, **black** the actual test values, **dotted lines** the forecasts.
- A forecast that hugs the black line is good; one that drifts away more each step is missing the trend.
- The **shaded band** (SARIMA) is the 95% prediction interval. About 95% of actual values should fall inside it;
  the caption under the plot says how many did.

### Diagnostics tab
- **Residuals** are each model's one-step-ahead errors on the training data. Good residuals look like
  random noise. For the random forest they are out-of-bag; for gradient boosting, cross-validated.
- **Ljung-Box test**: p ≥ 0.05 means no pattern is left; p < 0.05 means the model missed something.
- **Feature importance** shows which features the tree models rely on most.

### Show me the code
The expander under the comparison table prints a standalone Python script for any model with the
current settings. It reproduces the app's holdout numbers.

### EDA tab
- **ADF and KPSS tests** check stationarity (they have opposite null hypotheses, so they're read together).
- **ACF**: spikes at multiples of the season length mean seasonality; slow decay means a trend.
- **PACF**: where it cuts off hints at the AR order *p* for ARIMA.
- **Decomposition** splits the series into trend, seasonality and residual.

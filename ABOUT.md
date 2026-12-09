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

### How the data is split
A **simple holdout**: the last *h* periods (*h* = the forecast horizon) are the **test set**. Every model is
trained only on the periods before them, forecasts *h* steps ahead, and is scored against the real values.
The **Future forecast** tab then refits the chosen model on all the data and forecasts past the end.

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

### EDA tab
- **ADF and KPSS tests** check stationarity (they have opposite null hypotheses, so they're read together).
- **ACF**: spikes at multiples of the season length mean seasonality; slow decay means a trend.
- **Decomposition** splits the series into trend, seasonality and residual.

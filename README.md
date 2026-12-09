# 📈 Forecasting Studio (Track 1: Core App)

A Streamlit app that forecasts any univariate time series from a CSV. Upload a file, pick the date
column and a numeric target, choose a horizon and models, and compare their forecasts on a holdout
test set. Models: benchmarks, econometric (Holt-Winters, SARIMA) and machine learning (Random
Forest, Gradient Boosting on lag features I built myself).

## Features
- **Upload a CSV** (comma, semicolon, tab or pipe separated) or use one of two sample datasets.
- **Stock prices**: type any Yahoo Finance ticker (AAPL, MSFT, ^GSPC, BTC-USD), pick 1-10 years of
  history and daily, weekly or monthly prices, and forecast the close (or open, high, low, volume).
  Prices are adjusted for splits and dividends. Daily data is treated as trading days; market
  holidays are filled by interpolation. An unfinished week or month is dropped.
- **Pick the date column and numeric target**; the app suggests columns that look like dates and numbers.
- **Cleaning**: dates parsed and sorted, duplicate dates averaged, missing dates filled in on a
  regular calendar, missing values handled by *interpolate*, *forward fill* or *drop* (your choice).
  The app lists every cleaning step it took.
- **Date range filter**: keep only the last N periods.
- **Horizon and season length** inputs; models picked with checkboxes.
- **Models**
  - Benchmarks: Naive, Seasonal Naive
  - Econometric (statsmodels): Holt-Winters exponential smoothing, SARIMA with custom (p,d,q)(P,D,Q)
  - Machine learning (scikit-learn): Random Forest, Gradient Boosting
- **Evaluation**: RMSE, MAE and MAPE for every model in one ranked table, with each model's
  improvement over the seasonal-naive benchmark; a combined plot and an actual-vs-forecast plot per model.
- **Extras**
  - Tabs: Data & EDA, Model comparison, Future forecast, About
  - Light and dark mode: follows the device setting, or pick one in the ⋮ menu (top right);
    charts and tables are coloured to read well in both
  - EDA: ACF plot, trend/season/residual decomposition, ADF and KPSS stationarity tests with a
    plain-language verdict
  - Optional log transform
  - 95% prediction intervals for SARIMA, and how many actuals fall inside them
  - Future forecast: refit the best model on all the data and forecast past the end of the series
  - CSV downloads of the cleaned data and the forecasts
  - Clear error messages for bad input: empty or non-text files, no date column, non-numeric target,
    too few rows for the horizon. A model that fails is skipped with a warning; the app keeps running.

## Run it locally
```bash
git clone <your-repo-url>
cd forecast-app
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501.

## Deploy on Streamlit Community Cloud
1. Push this folder to a public GitHub repository.
2. Go to https://share.streamlit.io, choose **New app**, select the repo, branch `main` and file `app.py`.
3. Click **Deploy**. `requirements.txt` is installed automatically.

## Project structure
```
app.py                  Streamlit user interface (sidebar, tabs, plots)
ABOUT.md                Text of the in-app About tab
forecasting/
  data.py               CSV loading, column detection, cleaning, frequency detection, train/test split
  models.py             All models behind one interface: model(y, horizon, season, **options)
  metrics.py            RMSE, MAE, MAPE, interval coverage, comparison table
  eda.py                Decomposition, ACF, ADF/KPSS stationarity tests
  stocks.py             Price download from Yahoo Finance (yfinance)
data/
  air_passengers.csv    Monthly airline passengers 1949-1960 (Box & Jenkins)
  daily_sales.csv       Synthetic daily sales with a weekly pattern and missing values
requirements.txt
```

## Method

### Data split
A simple **holdout**: the last *h* periods (*h* = the horizon) are the test set. Each model is
trained on everything before them and forecasts all *h* steps at once, so the test mimics real use.
Models never see the test data.

### Models and why
| Model | Why it's here |
|---|---|
| Naive / Seasonal Naive | Benchmarks. A model is only useful if it beats "same as last season". |
| Holt-Winters | Classic, fast smoothing of level, trend and season. Strong on seasonal business data. |
| SARIMA | Models autocorrelation explicitly; orders are set by hand, guided by the EDA tab (ADF/KPSS for *d*, ACF for seasonality). Default (1,1,1)(0,1,1) is the "airline model". |
| Random Forest / Gradient Boosting | Learn non-linear patterns from features I build by hand. |

**ML features** (`forecasting/models.py`, `make_features`): lags 1..L, a 3-period rolling mean, a
one-season rolling mean, and the position within the season. Forecasts are made **recursively**
(each prediction becomes the next step's lag 1). By default the ML models learn **first differences**
and the forecast is summed back up, because tree models can't predict values outside the range they
saw in training and would flatten out on trending data.

### Metrics
- **RMSE**: square root of the average squared error. Same units as the data; punishes big misses.
- **MAE**: average absolute error, in the data's units.
- **MAPE**: average absolute error as a % of the actual value (skips zero actuals).

Models are ranked by RMSE.

### Example result (Air Passengers, horizon 12, defaults)
| Model | RMSE | MAPE |
|---|---|---|
| Holt-Winters | 17.0 | 2.8% |
| Random Forest | 18.5 | 3.1% |
| Gradient Boosting | 19.2 | 3.1% |
| SARIMA | 22.3 | 3.9% |
| Seasonal Naive (benchmark) | 50.7 | 10.0% |

Every model beats the benchmark by more than half. A single 12-month holdout is one test, though, so
the gaps between the top three may not hold on another year.

### Stock prices: a fair test
Stock prices behave close to a random walk, so the **Naive** forecast (tomorrow = today) is the
benchmark for them, and season length defaults to 1 (no seasonality). On two years of daily AAPL
prices with a 20-day test, Naive was best and every other model was worse (SARIMA 6% worse, the tree
models about twice as bad). That is the expected result, and a useful one to explain.

## Limitations
- Stock prices need an internet connection to Yahoo Finance; Yahoo sometimes rate-limits requests.
- One holdout split, not a rolling back-test.
- One series at a time, no external regressors.
- SARIMA orders are set by hand (no auto search).

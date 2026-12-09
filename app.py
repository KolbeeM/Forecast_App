"""Time Series Forecasting Studio: the Streamlit user interface.

All the forecasting logic lives in the `forecasting` package; this file only
builds the page, collects the user's settings and draws the results.
Run with:  streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecasting import data, eda, metrics, stocks
from forecasting.models import MODELS, run_model

st.set_page_config(page_title="Forecasting Studio", page_icon="📈", layout="wide")

SAMPLES = {
    "Air passengers (monthly, 1949-1960)": Path(__file__).parent / "data" / "air_passengers.csv",
    "Store sales (daily, with gaps)": Path(__file__).parent / "data" / "daily_sales.csv",
}
MISSING_METHODS = {"Interpolate (straight line between neighbours)": "interpolate",
                   "Forward fill (carry the last value forward)": "ffill",
                   "Drop the rows": "drop"}
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


# ------------------------------------------------------------------ helpers
@st.cache_data(show_spinner=False)
def read_file(content: bytes) -> pd.DataFrame:
    import io
    return data.load_csv(io.BytesIO(content))


@st.cache_data(show_spinner=False, ttl=3600)
def get_prices(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """Yahoo Finance prices, cached for an hour so reruns don't re-download."""
    return stocks.fetch_prices(ticker, period, interval)


@st.cache_data(show_spinner=False)
def fit_all(train: pd.Series, horizon: int, season: int, chosen: tuple, options: dict, log: bool):
    """Run every chosen model on the training data. Returns forecasts and errors per model."""
    y = np.log(train.values) if log else train.values
    out, errors = {}, {}
    for name in chosen:
        try:
            res = run_model(name, y, horizon, season, options)
            if log:  # back to the original units
                res = {k: np.exp(v) for k, v in res.items()}
            out[name] = res
        except Exception as exc:  # one bad model should not break the page
            errors[name] = str(exc)
    return out, errors


def line(fig, x, y, name, color, dash=None, width=2):
    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines",
                             line=dict(color=color, dash=dash, width=width)))


def band(fig, x, lower, upper, color, name="95% interval"):
    fig.add_trace(go.Scatter(x=list(x) + list(x[::-1]), y=list(upper) + list(lower[::-1]),
                             fill="toself", fillcolor=color, opacity=0.18, line=dict(width=0),
                             name=name, hoverinfo="skip"))


def tidy(fig, title, height=380):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.15), hovermode="x unified")
    return fig


# Mid-gray reads well on both the light and the dark theme. Actual values are a
# thick gray line, training history a thin faded one, forecasts coloured dots.
INK = "#8a8a8a"                    # actual values
MUTED = "rgba(138, 138, 138, 0.55)"  # training history

# ------------------------------------------------------------------ sidebar
st.sidebar.title("📈 Forecasting Studio")
st.sidebar.caption("🌙 Dark mode: open the ⋮ menu (top right) and pick **Dark**.")
st.sidebar.header("1. Data")
source = st.sidebar.radio("Data source", ["Use a sample dataset", "Upload a CSV", "Stock prices (Yahoo Finance)"],
                          label_visibility="collapsed")
is_stock = source.startswith("Stock")
try:
    if is_stock:
        ticker = st.sidebar.text_input("Ticker symbol", value="AAPL",
                                       help="Any Yahoo Finance symbol: AAPL, MSFT, TSLA, ^GSPC (S&P 500), BTC-USD.")
        c1, c2 = st.sidebar.columns(2)
        period = c1.selectbox("History", list(stocks.PERIODS), index=1)
        interval = c2.selectbox("Interval", list(stocks.INTERVALS))
        with st.spinner(f"Downloading {ticker.upper()} prices..."):
            raw = get_prices(ticker.strip().upper(), stocks.PERIODS[period], stocks.INTERVALS[interval])
        st.sidebar.caption("Prices are adjusted for splits and dividends. Source: Yahoo Finance.")
    elif source == "Upload a CSV":
        upload = st.sidebar.file_uploader("CSV file", type=["csv", "txt"],
                                          help="One row per time period: a date column and at least one numeric column.")
        if upload is None:
            st.title("📈 Forecasting Studio")
            st.info("👈 Upload a CSV in the sidebar, or switch to a sample dataset to try the app.")
            st.stop()
        raw = read_file(upload.getvalue())
    else:
        sample = st.sidebar.selectbox("Sample", list(SAMPLES))
        raw = read_file(SAMPLES[sample].read_bytes())
except data.DataError as exc:
    st.error(f"**Could not load the data.** {exc}")
    st.stop()

dates = data.date_candidates(raw)
if not dates:
    st.error("**No date column found.** None of the columns could be read as dates "
             "(for example 2024-01-31 or 01/31/2024). Add a date column and upload again.")
    with st.expander("Preview of the file"):
        st.dataframe(raw.head(20))
    st.stop()
date_col = st.sidebar.selectbox("Date column", dates)
numbers = data.numeric_candidates(raw, exclude=date_col)
if not numbers:
    st.error("**No numeric column found** besides the date. The target must hold numbers.")
    st.stop()
target_col = st.sidebar.selectbox("Target to forecast", numbers)
missing_label = st.sidebar.selectbox("Missing values", list(MISSING_METHODS))

try:
    series, report = data.prepare_series(raw, date_col, target_col, MISSING_METHODS[missing_label])
except data.DataError as exc:
    st.error(f"**Problem with the selected columns.** {exc}")
    st.stop()
if len(series) < 12:
    st.error(f"**Too little data.** Only {len(series)} usable rows after cleaning; at least 12 are needed.")
    st.stop()

last_n = st.sidebar.slider("Use the last N periods", min_value=12, max_value=len(series), value=len(series),
                           help="Drop old history if the series behaved differently long ago.")
series = series.iloc[-last_n:]

st.sidebar.header("2. Forecast set-up")
freq = report["frequency"]
default_h = {"D": 28, "B": 20}.get(freq, 12)
horizon = st.sidebar.number_input("Forecast horizon (steps)", 1, 365, value=max(1, min(default_h, len(series) // 4)),
                                  help="How many periods ahead to forecast. The same number of periods is held out as the test set.")
season = st.sidebar.number_input("Season length", 1, 366, value=1 if is_stock else data.suggested_season(freq),
                                 help="Periods in one seasonal cycle: 12 for monthly data, 7 for daily, 5 for trading days, "
                                      "4 for quarterly, 1 for none. Stock prices have no reliable seasonality, so they default to 1.")
log = st.sidebar.checkbox("Log-transform the target", value=False,
                          help="Fit on log(y), then convert back. Helps when the seasonal swings grow with the level.")
if log and (series <= 0).any():
    st.sidebar.warning("The log needs positive values; the transform is off for this series.")
    log = False

st.sidebar.header("3. Models")
chosen = []
for family in ["Benchmark", "Econometric", "Machine learning"]:
    st.sidebar.caption(family)
    for name, (_, fam, desc) in MODELS.items():
        if fam == family and st.sidebar.checkbox(name, value=(name != "Seasonal Naive") if is_stock else (name != "Naive"), help=desc):
            chosen.append(name)

options = {}
with st.sidebar.expander("Model settings"):
    st.markdown("**Holt-Winters**")
    trend = st.selectbox("Trend", ["add", "mul", None], format_func=lambda v: {"add": "additive", "mul": "multiplicative", None: "none"}[v])
    seas = st.selectbox("Seasonality", ["add", "mul", None], format_func=lambda v: {"add": "additive", "mul": "multiplicative", None: "none"}[v])
    damped = st.checkbox("Damped trend", value=False)
    options["Holt-Winters"] = dict(trend=trend, seasonal=seas, damped=damped)
    st.markdown("**SARIMA** (p, d, q)(P, D, Q)")
    c1, c2, c3 = st.columns(3)
    p, d, q = c1.number_input("p", 0, 5, 1), c2.number_input("d", 0, 2, 1), c3.number_input("q", 0, 5, 1)
    P, D, Q = c1.number_input("P", 0, 3, 0), c2.number_input("D", 0, 2, 1), c3.number_input("Q", 0, 3, 1)
    options["SARIMA"] = dict(order=(p, d, q), seasonal_order=(P, D, Q))
    st.markdown("**Random Forest / Gradient Boosting**")
    n_lags = st.slider("Number of lag features", 1, 36, value=max(3, min(season, 24)))
    diff = st.checkbox("Learn period-to-period changes", value=True,
                       help="Trees can't predict beyond values they've seen, so modelling changes lets them follow a trend.")
    trees = st.slider("Number of trees", 50, 500, 300, step=50)
    for m in ("Random Forest", "Gradient Boosting"):
        options[m] = dict(n_lags=n_lags, difference=diff, n_estimators=trees)

# With no seasonality (season 1) Seasonal Naive is the same as Naive, so Naive is the benchmark.
_bench_order = ["Naive", "Seasonal Naive"] if season == 1 else ["Seasonal Naive", "Naive"]
benchmark = next((m for m in _bench_order if m in chosen), None)

# ------------------------------------------------------------------ page
st.title("📈 Forecasting Studio")
st.caption(f"**{target_col}** · {len(series)} periods from {series.index[0]:%Y-%m-%d} to "
           f"{series.index[-1]:%Y-%m-%d} · frequency: {freq}")

if is_stock:
    st.info(f"**{ticker.strip().upper()} {target_col.lower()} price.** Stock prices behave close to a *random walk*: "
            "the best guess for the next price is roughly the last one. Expect the **Naive** model to be hard to beat. "
            "If it wins, that is a real finding about markets, not a bug. Not investment advice.")

tab_data, tab_results, tab_future, tab_about = st.tabs(["🔍 Data & EDA", "🏁 Model comparison", "🔮 Future forecast", "ℹ️ About"])

# ---- Data & EDA
with tab_data:
    notes = [f"Dates parsed from **{date_col}** and sorted; frequency detected: **{freq}**."]
    if report["bad_dates_dropped"]:
        notes.append(f"{report['bad_dates_dropped']} rows with unreadable dates were dropped.")
    if report["non_numeric_to_missing"]:
        notes.append(f"{report['non_numeric_to_missing']} non-numeric values in **{target_col}** were treated as missing.")
    if report["duplicate_dates_averaged"]:
        notes.append(f"{report['duplicate_dates_averaged']} duplicate dates were averaged.")
    if report.get("missing_dates_added"):
        notes.append(f"{report['missing_dates_added']} missing dates were added to make the series regular.")
    notes.append(f"{report['missing_values']} missing values handled by: **{missing_label.split(' (')[0].lower()}**."
                 if report["missing_values"] else "No missing values.")
    st.info("**Cleaning steps:** " + " ".join(notes))

    fig = go.Figure()
    line(fig, series.index, series.values, target_col, COLORS[0])
    st.plotly_chart(tidy(fig, f"{target_col} over time"), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Summary")
        st.dataframe(series.describe().to_frame().T.round(2), width="stretch")
        try:
            stat = eda.stationarity(series)
            st.subheader("Stationarity")
            st.markdown(f"- ADF test p-value: **{stat['adf_p']:.3f}** (below 0.05 means stationary)\n"
                        f"- KPSS test p-value: **{stat['kpss_p']:.3f}** (below 0.05 means *not* stationary)")
            st.success(stat["verdict"])
        except Exception as exc:
            st.warning(f"Stationarity tests could not run: {exc}")
    with c2:
        acf_vals, bound = eda.autocorrelation(series, nlags=max(24, 2 * season))
        fig = go.Figure(go.Bar(x=list(range(len(acf_vals))), y=acf_vals, marker_color=COLORS[0], name="ACF"))
        fig.add_hline(y=bound, line_dash="dash", line_color="gray")
        fig.add_hline(y=-bound, line_dash="dash", line_color="gray")
        st.plotly_chart(tidy(fig, "Autocorrelation (bars past the dashed lines are significant)", 330),
                        width="stretch")
        st.caption("Spikes at multiples of the season length confirm seasonality; a slow decay means a trend.")

    parts = eda.decompose(series, season)
    if parts is not None:
        st.subheader("Decomposition: trend, seasonality and what's left")
        fig = go.Figure()
        for i, (label, comp) in enumerate([("Trend", parts.trend), ("Seasonal", parts.seasonal), ("Residual", parts.resid)]):
            line(fig, series.index, comp.values, label, COLORS[i + 1])
        st.plotly_chart(tidy(fig, "Additive decomposition"), width="stretch")
    with st.expander("Cleaned data"):
        st.dataframe(series.rename(target_col).to_frame(), width="stretch")
        st.download_button("Download cleaned CSV", series.rename(target_col).to_csv().encode(), "cleaned.csv")

# ---- Model comparison
def results_tab() -> dict:
    """Split, fit, score and plot. Returns the errors dict (empty when all models ran)."""
    try:
        data.check_length(len(series), int(horizon), int(season))
    except data.DataError as exc:
        st.error(f"**Can't split the data.** {exc}")
        return {}
    if not chosen:
        st.warning("Select at least one model in the sidebar.")
        return {}
    train, test = data.train_test_split(series, int(horizon))
    st.markdown(f"**Holdout split:** train on the first **{len(train)}** periods "
                f"({train.index[0]:%Y-%m-%d} to {train.index[-1]:%Y-%m-%d}), test on the last **{len(test)}** "
                f"({test.index[0]:%Y-%m-%d} to {test.index[-1]:%Y-%m-%d}). Models never see the test data.")

    with st.spinner(f"Fitting {len(chosen)} models..."):
        forecasts, errors = fit_all(train, int(horizon), int(season), tuple(chosen), options, log)
    for name, msg in errors.items():
        st.warning(f"**{name}** failed and was skipped: {msg}")
    if not forecasts:
        st.error("No model could be fitted. Try a shorter horizon or different settings.")
        return {}

    families = {n: MODELS[n][1] for n in forecasts}
    table = metrics.comparison_table(test.values, forecasts, families, benchmark if benchmark in forecasts else None)
    best = table.iloc[0]["Model"]
    st.session_state["best_model"] = best

    c1, c2, c3 = st.columns(3)
    c1.metric("Best model (lowest RMSE)", best)
    c2.metric("Its RMSE", f"{table.iloc[0]['RMSE']:,.2f}")
    c3.metric("Its MAPE", f"{table.iloc[0]['MAPE (%)']:.1f}%")

    st.subheader("Comparison table")
    st.dataframe(table.style.format({"RMSE": "{:,.2f}", "MAE": "{:,.2f}", "MAPE (%)": "{:.2f}"})
                 .highlight_min(subset=["RMSE", "MAE", "MAPE (%)"], color="rgba(46, 160, 67, 0.35)"),
                 width="stretch", hide_index=True)
    st.caption("**RMSE** and **MAE** are in the units of the data (lower is better; RMSE punishes big misses more). "
               "**MAPE** is the average miss as a percentage of the actual value. "
               f"**vs benchmark** compares RMSE with the {benchmark or 'benchmark'} forecast: a model that can't beat it isn't adding value.")

    st.subheader("All models on the test period")
    fig = go.Figure()
    context = train.iloc[-max(3 * int(horizon), 2 * int(season)):]
    line(fig, context.index, context.values, "Train", MUTED)
    line(fig, test.index, test.values, "Actual", INK, width=3.5)
    for i, name in enumerate(table["Model"]):
        line(fig, test.index, forecasts[name]["forecast"], name, COLORS[i % len(COLORS)], dash="dot")
    st.plotly_chart(tidy(fig, "Actual vs forecast, all models", 450), width="stretch")

    st.subheader("Actual vs forecast for each model")
    cols = st.columns(2)
    for i, name in enumerate(table["Model"]):
        res = forecasts[name]
        fig = go.Figure()
        line(fig, context.index, context.values, "Train", MUTED)
        line(fig, test.index, test.values, "Actual", INK, width=3.5)
        if "lower" in res:
            band(fig, test.index, res["lower"], res["upper"], COLORS[i % len(COLORS)])
        line(fig, test.index, res["forecast"], "Forecast", COLORS[i % len(COLORS)], dash="dot")
        row = table[table["Model"] == name].iloc[0]
        title = f"{name}: RMSE {row['RMSE']:,.1f} · MAPE {row['MAPE (%)']:.1f}%"
        with cols[i % 2]:
            st.plotly_chart(tidy(fig, title, 330), width="stretch")
            if "lower" in res:
                cov = metrics.interval_coverage(test.values, res["lower"], res["upper"])
                st.caption(f"{cov:.0f}% of the actual values fall inside the 95% prediction interval.")

    with st.expander("Forecast values"):
        values = pd.DataFrame({"Actual": test.values} | {n: forecasts[n]["forecast"] for n in table["Model"]},
                              index=test.index)
        st.dataframe(values.round(2), width="stretch")
        st.download_button("Download forecasts CSV", values.to_csv().encode(), "test_forecasts.csv")
    return errors


with tab_results:
    errors = results_tab()

# ---- Future forecast
with tab_future:
    st.markdown("Refit a model on **all** the data and forecast the next periods, past the end of the series.")
    available = [n for n in chosen if n not in errors] if chosen else []
    if not available:
        st.info("Run the comparison first (select models in the sidebar).")
    else:
        default = st.session_state.get("best_model", available[0])
        pick = st.selectbox("Model", available, index=available.index(default) if default in available else 0,
                            help="The best model from the comparison is selected by default.")
        future, ferr = fit_all(series, int(horizon), int(season), (pick,), options, log)
        if ferr:
            st.error(f"{pick} failed: {ferr[pick]}")
        else:
            res = future[pick]
            idx = data.future_index(series.index, freq, int(horizon))
            fig = go.Figure()
            hist = series.iloc[-max(4 * int(horizon), 3 * int(season)):]
            line(fig, hist.index, hist.values, "History", INK, width=2.5)
            if "lower" in res:
                band(fig, idx, res["lower"], res["upper"], COLORS[1])
            line(fig, idx, res["forecast"], f"{pick} forecast", COLORS[1], dash="dot", width=3)
            st.plotly_chart(tidy(fig, f"Next {int(horizon)} periods: {pick}", 450), width="stretch")
            out = pd.DataFrame({"forecast": res["forecast"]}, index=idx)
            if "lower" in res:
                out["lower_95"], out["upper_95"] = res["lower"], res["upper"]
            st.dataframe(out.round(2), width="stretch")
            st.download_button("Download future forecast CSV", out.to_csv().encode(), "future_forecast.csv")

# ---- About
with tab_about:
    st.markdown((Path(__file__).parent / "ABOUT.md").read_text())

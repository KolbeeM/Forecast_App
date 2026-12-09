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

from forecasting import codegen, data, eda, metrics, narrative, stocks
from forecasting import evaluation as ev
from forecasting.models import MODELS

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
def run_pipeline(series: pd.Series, horizon: int, season: int, chosen: tuple, options: dict, log: bool,
                 n_windows: int, use_ensemble: bool) -> dict:
    """Back-test on the training data, then score every model once on the untouched holdout."""
    train, test = data.train_test_split(series, horizon)
    out = {"train": train, "test": test, "forecasts": {}, "errors": {}, "bt": None, "board": None,
           "members": [], "intervals": {}, "lb": {}}

    # 1. Rolling back-test inside the training data
    if n_windows > 0:
        bt = ev.backtest(train.values, list(chosen), horizon, season, options, log, n_windows)
        if len(bt):
            board = ev.leaderboard(bt)
            if use_ensemble:
                out["members"] = ev.pick_ensemble(board)
                if len(out["members"]) >= 2:
                    bt = ev.add_ensemble(bt, out["members"])
                    board = ev.leaderboard(bt)
                else:
                    out["members"] = []
            out["bt"], out["board"] = bt, board

    # 2. Fit on all the training data and forecast the holdout
    for name in chosen:
        try:
            out["forecasts"][name] = ev.forecast(name, train.values, horizon, season, options, log)
        except Exception as exc:  # one bad model should not break the page
            out["errors"][name] = str(exc)
    members = [m for m in out["members"] if m in out["forecasts"]]
    if len(members) >= 2:
        out["forecasts"][ev.ENSEMBLE] = {"forecast": np.mean([out["forecasts"][m]["forecast"] for m in members], axis=0)}

    # 3. Empirical prediction intervals and residual tests
    for name, res in out["forecasts"].items():
        if out["bt"] is not None:
            out["intervals"][name] = ev.empirical_intervals(out["bt"], name, res["forecast"])
        if "resid" in res:
            out["lb"][name] = ev.ljung_box(res["resid"], season)
    return out


@st.cache_data(show_spinner=False)
def fit_future(series: pd.Series, horizon: int, season: int, names: tuple, options: dict, log: bool) -> dict:
    """Refit on all the data and forecast past the end of the series."""
    return {n: ev.forecast(n, series.values, horizon, season, options, log) for n in names}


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
        source_file = f"{ticker.strip().upper()}_prices.csv"
        st.sidebar.caption("Prices are adjusted for splits and dividends. Source: Yahoo Finance.")
    elif source == "Upload a CSV":
        upload = st.sidebar.file_uploader("CSV file", type=["csv", "txt"],
                                          help="One row per time period: a date column and at least one numeric column.")
        if upload is None:
            st.title("📈 Forecasting Studio")
            st.info("👈 Upload a CSV in the sidebar, or switch to a sample dataset to try the app.")
            st.stop()
        raw = read_file(upload.getvalue())
        source_file = upload.name
    else:
        sample = st.sidebar.selectbox("Sample", list(SAMPLES))
        raw = read_file(SAMPLES[sample].read_bytes())
        source_file = f"data/{SAMPLES[sample].name}"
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

st.sidebar.header("4. Evaluation")
n_windows_req = st.sidebar.slider("Back-test windows", 0, 6, 3,
                                  help="Extra test windows inside the training data. Models are ranked by their "
                                       "average error over these windows. 0 turns the back-test off.")
use_ensemble = st.sidebar.checkbox("Add an ensemble of the top 3 models", value=True,
                                   help="Averages the three best non-benchmark models from the back-test.")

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

tab_data, tab_results, tab_backtest, tab_diag, tab_future, tab_about = st.tabs(
    ["🔍 Data & EDA", "🏁 Model comparison", "🔁 Back-test", "🩺 Diagnostics", "🔮 Future forecast", "ℹ️ About"])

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
        pacf_vals, _ = eda.partial_autocorrelation(series, nlags=max(24, 2 * season))
        fig = go.Figure(go.Bar(x=list(range(len(pacf_vals))), y=pacf_vals, marker_color=COLORS[2], name="PACF"))
        fig.add_hline(y=bound, line_dash="dash", line_color="gray")
        fig.add_hline(y=-bound, line_dash="dash", line_color="gray")
        st.plotly_chart(tidy(fig, "Partial autocorrelation", 330), width="stretch")
        st.caption("PACF shows each lag's own effect. Where it cuts off suggests the AR order *p* for ARIMA; "
                   "spikes at the season length suggest seasonal terms.")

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

# ---- Model comparison, Back-test, Diagnostics
def setup_ok() -> bool:
    try:
        data.check_length(len(series), int(horizon), int(season))
    except data.DataError as exc:
        st.error(f"**Can't split the data.** {exc}")
        return False
    if not chosen:
        st.warning("Select at least one model in the sidebar.")
        return False
    return True


def bar_chart(x, y, title, height=300, color=COLORS[0], bound=None):
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=color))
    if bound is not None:
        fig.add_hline(y=bound, line_dash="dash", line_color="gray")
        fig.add_hline(y=-bound, line_dash="dash", line_color="gray")
    return tidy(fig, title, height)


def fmt(df):
    cols = [c for c in ("RMSE", "MAE", "MAPE (%)", "RMSE spread (sd)") if c in df]
    return (df.style.format({c: "{:,.2f}" for c in cols})
            .highlight_min(subset=[c for c in ("RMSE", "MAE", "MAPE (%)") if c in df], color="rgba(46, 160, 67, 0.35)"))


ok = setup_ok()
if ok:
    train_len = len(series) - int(horizon)
    min_train = max(2 * int(season), max(options["Random Forest"]["n_lags"], int(season), 3) + 11, 20)
    n_windows = min(n_windows_req, ev.max_windows(train_len, int(horizon), min_train))
    with st.spinner(f"Back-testing {len(chosen)} models over {n_windows} windows and scoring the holdout..."):
        R = run_pipeline(series, int(horizon), int(season), tuple(chosen), options, log, n_windows, use_ensemble)
    train, test, forecasts = R["train"], R["test"], R["forecasts"]
    if not forecasts:
        ok = False
errors = R["errors"] if ok else {}

with tab_results:
    if ok:
        for name, msg in errors.items():
            st.warning(f"**{name}** failed and was skipped: {msg}")
        if n_windows < n_windows_req:
            st.info(f"Only {n_windows} back-test window(s) fit in the training data (you asked for {n_windows_req}). "
                    "Shorten the horizon or use more history for more.")

        families = {n: (MODELS[n][1] if n in MODELS else "Ensemble") for n in forecasts}
        table = metrics.comparison_table(test.values, forecasts, families, benchmark if benchmark in forecasts else None)
        coverage = {}
        for name, iv in R["intervals"].items():
            if iv:
                coverage[name] = (metrics.interval_coverage(test.values, *iv[80]),
                                  metrics.interval_coverage(test.values, *iv[95]))
        if coverage:
            table["Inside 80% band"] = table["Model"].map(lambda m: f"{coverage[m][0]:.0f}%" if m in coverage else "–")
            table["Inside 95% band"] = table["Model"].map(lambda m: f"{coverage[m][1]:.0f}%" if m in coverage else "–")
        best = table.iloc[0]["Model"]
        st.session_state["best_model"] = best

        st.markdown(f"**How the models are tested:** {n_windows} back-test window(s) inside the training data rank "
                    f"the models{', pick the ensemble' if R['members'] else ''} and size the prediction bands. Then "
                    f"every model is scored once on the **holdout**: the last **{len(test)}** periods "
                    f"({test.index[0]:%Y-%m-%d} to {test.index[-1]:%Y-%m-%d}), which no model or choice has seen.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Best on the holdout", best)
        c2.metric("Its RMSE", f"{table.iloc[0]['RMSE']:,.2f}")
        c3.metric("Its MAPE", f"{table.iloc[0]['MAPE (%)']:.1f}%")

        with st.container(border=True):
            st.markdown("#### 📝 Plain-English summary")
            for point in narrative.summarize(table, R["board"], benchmark if benchmark in forecasts else None,
                                             R["members"], ev.ENSEMBLE, coverage, R["lb"], int(horizon), is_stock):
                st.markdown(f"- {point}")

        st.subheader("Holdout comparison")
        st.dataframe(fmt(table), width="stretch", hide_index=True)
        st.caption("**RMSE** and **MAE** are in the units of the data (lower is better; RMSE punishes big misses more). "
                   "**MAPE** is the average miss as a percentage of the actual value. "
                   f"**vs benchmark** compares RMSE with the {benchmark or 'benchmark'} forecast. "
                   "**Inside 80% / 95% band**: how many actual values fell inside each model's prediction band; "
                   "close to 80% and 95% means the bands are honest.")

        st.subheader("All models on the holdout")
        fig = go.Figure()
        context = train.iloc[-max(3 * int(horizon), 2 * int(season)):]
        line(fig, context.index, context.values, "Train", MUTED)
        line(fig, test.index, test.values, "Actual", INK, width=3.5)
        for i, name in enumerate(table["Model"]):
            line(fig, test.index, forecasts[name]["forecast"], name, COLORS[i % len(COLORS)], dash="dot")
        st.plotly_chart(tidy(fig, "Actual vs forecast, all models", 450), width="stretch")

        st.subheader("Actual vs forecast for each model, with prediction bands")
        cols = st.columns(2)
        for i, name in enumerate(table["Model"]):
            res, iv, color = forecasts[name], R["intervals"].get(name) or {}, COLORS[i % len(COLORS)]
            fig = go.Figure()
            line(fig, context.index, context.values, "Train", MUTED)
            if iv:
                band(fig, test.index, *iv[95], color, "95% band")
                band(fig, test.index, *iv[80], color, "80% band")
            line(fig, test.index, test.values, "Actual", INK, width=3.5)
            line(fig, test.index, res["forecast"], "Forecast", color, dash="dot")
            row = table[table["Model"] == name].iloc[0]
            with cols[i % 2]:
                st.plotly_chart(tidy(fig, f"{name}: RMSE {row['RMSE']:,.1f} · MAPE {row['MAPE (%)']:.1f}%", 330),
                                width="stretch")
                if "lower" in res:
                    cov = metrics.interval_coverage(test.values, res["lower"], res["upper"])
                    st.caption(f"SARIMA's own (model-based) 95% interval held {cov:.0f}% of the actual values, "
                               f"vs {coverage.get(name, (0, float('nan')))[1]:.0f}% for the back-test band.")
        if R["intervals"] and any(R["intervals"].values()):
            st.caption("Bands come from each model's own back-test errors, widened with the square root of the step, "
                       "so no normal distribution is assumed (an empirical, conformal-style interval).")

        with st.expander("Forecast values"):
            values = pd.DataFrame({"Actual": test.values} | {n: forecasts[n]["forecast"] for n in table["Model"]},
                                  index=test.index)
            st.dataframe(values.round(2), width="stretch")
            st.download_button("Download forecasts CSV", values.to_csv().encode(), "test_forecasts.csv")

        with st.expander("🧑‍💻 Show me the code"):
            code_models = [m for m in table["Model"] if m in MODELS]
            pick_code = st.selectbox("Model", code_models, key="code_model")
            code = codegen.generate(pick_code, options, file=source_file, date=date_col, target=target_col,
                                    missing=MISSING_METHODS[missing_label], last_n=len(series),
                                    horizon=int(horizon), season=int(season), log=log)
            if is_stock:
                code = (f"# Save the prices first:\n# import yfinance as yf\n# yf.Ticker(\"{ticker.strip().upper()}\")"
                        f".history(period=\"{stocks.PERIODS[period]}\", interval=\"{stocks.INTERVALS[interval]}\", "
                        f"auto_adjust=True).reset_index().to_csv(\"{source_file}\", index=False)\n\n") + code
            st.caption("A standalone script that reproduces this model's holdout result with plain statsmodels / "
                       "scikit-learn. Run it next to the CSV.")
            st.code(code, language="python")
            st.download_button("Download script", code.encode(), f"{pick_code.lower().replace(' ', '_')}.py")

with tab_backtest:
    if ok and R["board"] is not None:
        st.markdown(f"Each model was refit and tested on **{n_windows} earlier windows** of {int(horizon)} periods "
                    "inside the training data, with the training window growing each time (rolling origin). "
                    "One test can be luck; several windows show which models are reliably good.")
        st.subheader("Leaderboard (averaged over the windows)")
        st.dataframe(fmt(R["board"]), width="stretch", hide_index=True)
        st.caption("**RMSE spread** is how much a model's RMSE changed between windows: smaller is more consistent. "
                   "**Windows won** counts the windows where it had the lowest RMSE."
                   + (f" The ensemble averages **{', '.join(R['members'])}**. Its back-test score is slightly "
                      "optimistic, because its members were picked on these same windows; its holdout score is the "
                      "fair one." if R["members"] else ""))

        bt = R["bt"]
        per_window = bt.groupby(["model", "window"]).apply(
            lambda g: metrics.rmse(g["actual"], g["forecast"]), include_groups=False).unstack("window")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            for i, name in enumerate(R["board"]["Model"]):
                fig.add_trace(go.Scatter(x=[f"Window {w}" for w in per_window.columns], y=per_window.loc[name],
                                         name=name, mode="lines+markers", line=dict(color=COLORS[i % len(COLORS)])))
            st.plotly_chart(tidy(fig, "RMSE in each window", 380), width="stretch")
        with c2:
            steps = ev.error_by_step(bt)
            fig = go.Figure()
            for i, name in enumerate(R["board"]["Model"]):
                if name in steps:
                    line(fig, steps.index, steps[name], name, COLORS[i % len(COLORS)])
            tidy(fig, "Average error by forecast step (x: steps ahead)", 380)
            fig.update_xaxes(dtick=max(1, int(horizon) // 6))
            st.plotly_chart(fig, width="stretch")
        st.caption("Right: how fast each model's error grows the further ahead it forecasts. A flat line means "
                   "the model stays reliable at long horizons; a steep one means trust only its first few steps.")

        win = st.selectbox("Show a window", list(range(1, n_windows + 1)), format_func=lambda w: f"Window {w}")
        part = bt[bt["window"] == win]
        cutoff = len(train) - (n_windows - win + 1) * int(horizon)
        idx = train.index[cutoff:cutoff + int(horizon)]
        fig = go.Figure()
        hist = train.iloc[max(0, cutoff - 3 * int(horizon)):cutoff + int(horizon)]
        line(fig, hist.index, hist.values, "Actual", INK, width=3)
        for i, name in enumerate(R["board"]["Model"]):
            f = part[part["model"] == name]["forecast"].values
            if len(f):
                line(fig, idx, f, name, COLORS[i % len(COLORS)], dash="dot")
        st.plotly_chart(tidy(fig, f"Window {win}: forecasts from {idx[0]:%Y-%m-%d}", 400), width="stretch")
    elif ok:
        st.info("The back-test is off or there's too little training data for it. "
                "Set **Back-test windows** above 0 in the sidebar, or shorten the horizon.")

with tab_diag:
    if ok:
        diag_models = [m for m in forecasts if "resid" in forecasts[m]]
        st.markdown("**Residuals** are the one-step-ahead errors on the training data. A good model leaves residuals "
                    "that look like random noise: no trend, no repeating pattern, no autocorrelation.")
        default = st.session_state.get("best_model")
        dm = st.selectbox("Model", diag_models, index=diag_models.index(default) if default in diag_models else 0,
                          key="diag_model")
        res = forecasts[dm]
        resid = np.asarray(res["resid"], float)
        lb = R["lb"].get(dm)
        if lb:
            (st.success if lb["white_noise"] else st.warning)(f"**Ljung-Box test ({lb['lags']} lags):** {lb['verdict']}")
        note = " (on the log scale)" if log else ""
        if dm in ("Random Forest", "Gradient Boosting"):
            note += (" — out-of-bag predictions, so each residual comes from trees that never saw that row"
                     if dm == "Random Forest" else " — from 5-fold cross-validation, so they are honest out-of-sample errors")
        dates = train.index[-len(resid):]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            line(fig, dates, resid, "Residual", COLORS[0], width=1.5)
            fig.add_hline(y=0, line_color="gray")
            st.plotly_chart(tidy(fig, f"Residuals over time{note}", 320), width="stretch")
        with c2:
            fig = go.Figure(go.Histogram(x=resid, marker_color=COLORS[0], nbinsx=30))
            st.plotly_chart(tidy(fig, "Distribution of residuals", 320), width="stretch")
        r_acf, r_bound = eda.autocorrelation(pd.Series(resid), nlags=max(12, 2 * int(season)))
        st.plotly_chart(bar_chart(list(range(1, len(r_acf))), r_acf[1:],
                                  "ACF of the residuals (bars past the lines = pattern left)", 300, bound=r_bound),
                        width="stretch")
        third = len(resid) // 3
        if third >= 8 and not log:
            ratio = np.std(resid[-third:]) / max(np.std(resid[:third]), 1e-9)
            if ratio > 1.8:
                st.info(f"📈 The residuals in the last third of the data are **{ratio:.1f}× as large** as in the first "
                        "third: the errors grow with the level of the series. Try **Log-transform the target** in the "
                        "sidebar, which turns growing swings into steady ones.")

        if "importance" in res:
            imp = pd.Series(res["importance"]).sort_values()
            st.subheader(f"What {dm} learned from: feature importance")
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=COLORS[2]))
            st.plotly_chart(tidy(fig, "Share of the model's decisions driven by each feature", max(300, 22 * len(imp))),
                            width="stretch")
            top = imp.index[-1]
            st.caption(f"The most important feature is **{top}**. "
                       + (f"lag_{int(season)} is the same period one season ago, so the model found the seasonal "
                          "pattern on its own." if top == f"lag_{int(season)}" and season > 1 else
                          "Lag features are past values; rolling means smooth out noise; season position is "
                          "where in the cycle (e.g. which month) the period falls."))

# ---- Future forecast
with tab_future:
    st.markdown("Refit on **all** the data and forecast the next periods, past the end of the series.")
    if not ok:
        st.info("Fix the set-up in the sidebar first.")
    else:
        available = [n for n in forecasts]
        default = st.session_state.get("best_model", available[0])
        pick = st.selectbox("Model", available, index=available.index(default) if default in available else 0,
                            help="The best model on the holdout is selected by default.")
        names = tuple(R["members"]) if pick == ev.ENSEMBLE else (pick,)
        try:
            fut = fit_future(series, int(horizon), int(season), names, options, log)
            point = np.mean([fut[n]["forecast"] for n in names], axis=0)
            iv = ev.empirical_intervals(R["bt"], pick, point) if R["bt"] is not None else {}
            idx = data.future_index(series.index, freq, int(horizon))
            fig = go.Figure()
            hist = series.iloc[-max(4 * int(horizon), 3 * int(season)):]
            line(fig, hist.index, hist.values, "History", INK, width=2.5)
            if iv:
                band(fig, idx, *iv[95], COLORS[1], "95% band")
                band(fig, idx, *iv[80], COLORS[1], "80% band")
            line(fig, idx, point, f"{pick} forecast", COLORS[1], dash="dot", width=3)
            st.plotly_chart(tidy(fig, f"Next {int(horizon)} periods: {pick}", 450), width="stretch")
            out = pd.DataFrame({"forecast": point},
                               index=idx.strftime("%Y-%m-%d %H:%M" if "h" in str(freq) else "%Y-%m-%d"))
            for lvl, (lo, hi) in iv.items():
                out[f"lower_{lvl}"], out[f"upper_{lvl}"] = lo, hi
            st.dataframe(out.round(2), width="stretch")
            st.download_button("Download future forecast CSV", out.to_csv().encode(), "future_forecast.csv")
        except Exception as exc:
            st.error(f"{pick} failed on the full data: {exc}")

# ---- About
with tab_about:
    st.markdown((Path(__file__).parent / "ABOUT.md").read_text())

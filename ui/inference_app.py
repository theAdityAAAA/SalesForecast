"""Sales forecast app: give past sales, get the expected sales of the coming days"""

import html
import logging
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils.simple_model_loader import SimpleModelLoader  # also makes include/ importable
from utils.uploads import read_sales_csv
from forecasting.predictor import SimplePredictor

logging.basicConfig(level=logging.INFO)

MODEL_NAMES = {
    "ensemble": "Both models (recommended)",
    "xgboost": "XGBoost only",
    "lightgbm": "LightGBM only",
}
HISTORY_COLOR, FORECAST_COLOR = "#257de0", "#f47230"

st.set_page_config(page_title="Sales forecast", layout="wide")

# Fixed text only: nothing a visitor types or uploads goes in here
st.markdown("""<style>
#stDecoration, [data-testid="stDecoration"], .stAppHeader::before {display: none !important;}
.st-key-model_panel {background: #f7f7f7; box-shadow: 0 0 0 16px #f7f7f7; margin-top: 16px;}
.block-container {max-width: 1080px; padding-top: 2.5rem;}
h1 {font-size: 1.7rem !important; font-weight: 600 !important; padding-bottom: 0 !important;}
h2 {font-size: 1.1rem !important; font-weight: 600 !important; padding-top: 1.2rem !important;}
h3 {font-size: 0.8rem !important; font-weight: 600 !important; color: #666 !important;
    text-transform: uppercase; letter-spacing: 0.04em;}
table.facts {border-collapse: collapse; width: 100%; font-size: 0.95rem; margin-bottom: 0.5rem;}
table.facts td {border: none; padding: 5px 0; vertical-align: top; color: #222;}
table.facts td:first-child {color: #6b6b6b; width: 45%; padding-right: 12px;}
</style>""", unsafe_allow_html=True)


def facts(rows):
    """A plain two-column list of labels and values"""
    cells = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>" for k, v in rows)
    st.markdown(f'<table class="facts">{cells}</table>', unsafe_allow_html=True)


def day(date, year=False):
    return f"{date.day} {date:%b %Y}" if year else f"{date:%a} {date.day} {date:%b}"


@st.cache_resource(show_spinner="Getting the latest trained model...")
def get_model():
    """Loaded once and shared by all visitors. Raises on failure, so a failure isn't remembered."""
    loader = SimpleModelLoader()
    run_id = loader.get_latest_run()
    if not run_id or not loader.load_models_from_run(run_id):
        raise ConnectionError(loader.last_error)
    return loader


@st.cache_data
def example_sales():
    """90 made-up days for one shop, busier at the weekend; the same every time"""
    rng = np.random.default_rng(7)
    dates = pd.date_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=90)
    weekday = np.array([0.9, 0.85, 0.85, 0.9, 1.1, 1.3, 1.2])[dates.dayofweek]
    return pd.DataFrame({"date": dates, "sales": (25000 * weekday * rng.normal(1, 0.08, 90)).round()})


def forecast_chart(history, forecast):
    last = history.tail(1).rename(columns={"sales": "predicted_sales"})
    line = pd.concat([last[["date", "predicted_sales"]], forecast[["date", "predicted_sales"]]])
    fig = go.Figure()
    fig.add_scatter(x=forecast["date"], y=forecast["upper_bound"], mode="lines", line_width=0,
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=forecast["date"], y=forecast["lower_bound"], mode="lines", line_width=0, fill="tonexty",
                    fillcolor="rgba(244,114,48,0.14)", name="Likely range", hoverinfo="skip")
    fig.add_scatter(x=history["date"], y=history["sales"], mode="lines", name="Past sales",
                    line=dict(color=HISTORY_COLOR, width=2), hovertemplate="%{y:,.0f}")
    fig.add_scatter(x=line["date"], y=line["predicted_sales"], mode="lines", name="Forecast",
                    line=dict(color=FORECAST_COLOR, width=2), hovertemplate="%{y:,.0f}")
    fig.update_layout(
        height=360, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
        plot_bgcolor="white", paper_bgcolor="white", font=dict(color="#666666", size=13),
        legend=dict(orientation="h", y=1.12, x=0, traceorder="normal"),
        xaxis=dict(showgrid=False, linecolor="#cccccc", tickformat="%-d %b", hoverformat="%a %-d %b %Y"),
        yaxis=dict(gridcolor="#ececec", tickformat=",.0f", rangemode="tozero", zeroline=False),
    )
    return fig


def past_sales():
    """The sales data the visitor chose, or None while there is nothing usable yet"""
    source = st.radio("Where are your past sales?", ["Upload a CSV file", "Type them in", "Use example data"],
                      horizontal=True)
    if source == "Upload a CSV file":
        st.caption("The file needs two columns: date and sales. A store_id column is optional. "
                   "Two months of daily sales or more works best.")
        upload = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
        if upload is None:
            return None
        data, error = read_sales_csv(upload.getvalue())
        if error:
            st.error(error)
        return data
    if source == "Type them in":
        st.caption("Fill in the sales of each day. You can add rows at the bottom. At least 7 days are needed.")
        yesterday = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
        empty = pd.DataFrame({"date": pd.date_range(end=yesterday, periods=14), "sales": np.full(14, np.nan)})
        typed = st.data_editor(
            empty, num_rows="dynamic", hide_index=True, key="typed_sales",
            column_config={
                "date": st.column_config.DateColumn("Date", format="D MMM YYYY"),
                "sales": st.column_config.NumberColumn("Sales", min_value=0),
            },
        ).dropna()
        return typed if len(typed) >= 7 else None
    data = example_sales()
    st.caption("Made-up sales of one shop for the last 90 days, to see how the page works.")
    with st.expander("Show the example data"):
        st.dataframe(data, hide_index=True, height=220,
                     column_config={"date": st.column_config.DateColumn("Date", format="D MMM YYYY"),
                                    "sales": st.column_config.NumberColumn("Sales", format="%d")})
    return data


def show_result(result):
    forecast, history, summary = result["predictions"], result["history"], result["summary"]
    best, worst = (forecast.loc[getattr(forecast["predicted_sales"], f)()] for f in ("idxmax", "idxmin"))
    recent = history["sales"].tail(28).mean()
    change = (summary["average_daily_sales"] / recent - 1) * 100

    st.header("Forecast")
    for warning in result["warnings"]:
        st.caption(f"Note: {warning}")
    rows = [("Store", result["store_id"])] if result["store_id"] else []
    facts(rows + [
        ("Period", f"{day(forecast['date'].iloc[0], True)} to {day(forecast['date'].iloc[-1], True)} "
                   f"({summary['forecast_days']} days)"),
        ("Expected sales in total", f"{summary['total_predicted_sales']:,.0f}"),
        ("Average per day", f"{summary['average_daily_sales']:,.0f} ({change:+.0f}% against the last 4 weeks)"),
        ("Best day", f"{day(best['date'])}, {best['predicted_sales']:,.0f}"),
        ("Slowest day", f"{day(worst['date'])}, {worst['predicted_sales']:,.0f}"),
    ])
    st.plotly_chart(forecast_chart(history.tail(max(60, summary["forecast_days"])), forecast),
                    use_container_width=True, config={"displayModeBar": False})

    st.header("Day by day")
    table = pd.DataFrame({
        "Date": forecast["date"].dt.date,
        "Day": forecast["date"].dt.day_name(),
        "Expected sales": forecast["predicted_sales"].round().astype(int),
        "Likely lowest": forecast["lower_bound"].round().astype(int),
        "Likely highest": forecast["upper_bound"].round().astype(int),
    })
    st.dataframe(table, hide_index=True, use_container_width=True, height=320,
                 column_config={"Date": st.column_config.DateColumn(format="D MMM YYYY")})
    st.download_button("Download as CSV", table.to_csv(index=False), file_name="sales_forecast.csv", mime="text/csv")


st.title("Sales forecast")
st.caption("Give the past daily sales of a shop and see what to expect in the coming days.")

try:
    model = get_model()
except Exception as e:
    st.error(str(e) if isinstance(e, ConnectionError) else "The trained model could not be loaded.")
    st.write("Start the training in [Airflow](http://localhost:8080) "
             "(sales_forecast_training, then Trigger), wait until it has finished, and try again.")
    st.button("Try again")
    st.stop()

main, side = st.columns([2.2, 1], gap="large")

with side.container(key="model_panel"):
    st.subheader("Model")
    details = [("Trained on", day(model.trained_at, True))]
    if "backtest_30d_mape" in model.metrics:
        details.append(("Usual error", f"about {model.metrics['backtest_30d_mape']:.0f}% per day"))
    facts(details)
    st.caption("The usual error was measured by making 30-day forecasts for past dates and comparing "
               "them with the real sales.")
    if st.button("Check for a newer model"):
        get_model.clear()
        st.rerun()

with main:
    st.header("Past sales")
    data = past_sales()

    store = None
    if data is not None and "store_id" in data.columns:
        stores = sorted(data["store_id"].dropna().astype(str).str.strip().unique())
        if len(stores) > 1:
            store = st.selectbox("Store", stores)

    st.header("What to forecast")
    left, right = st.columns(2)
    days = left.number_input("Number of days (1 to 90)", min_value=1, max_value=90, value=30)
    kind = right.selectbox("Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get)

    # A shown forecast must belong to the choices above, so it disappears when they change
    choices = None if data is None else (pd.util.hash_pandas_object(data.astype(str)).sum(), store, days, kind,
                                         model.trained_at)
    if st.button("Create forecast", type="primary", disabled=data is None):
        with st.spinner("Calculating..."):
            st.session_state.result = SimplePredictor(model).predict(data, kind, int(days), store)
            st.session_state.result_for = choices
    if data is None:
        st.caption("Add your past sales above first.")
    elif st.session_state.get("result_for") == choices:
        if st.session_state.result["success"]:
            show_result(st.session_state.result)
        else:
            st.error(st.session_state.result["error"])

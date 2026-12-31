"""Streamlit app: forecast daily sales for one store.   Run with:  streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from forecast.features import build_features

ROOT = Path(__file__).parent
HOLIDAYS = {"None": "0", "Public holiday": "a", "Easter": "b", "Christmas": "c"}


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "model" / "sales_model.joblib")


def forecast(bundle, store_id, dates, promo, school_holiday=False, state_holiday="0"):
    """Predicted sales in euros, with the range that should hold about 80% of days."""
    rows = pd.DataFrame({
        "Store": store_id, "Date": pd.to_datetime(dates), "Promo": int(promo),
        "SchoolHoliday": int(school_holiday), "StateHoliday": state_holiday,
    })
    x = build_features(rows, bundle["store"], bundle["history"])
    sales = np.expm1(bundle["model"].predict(x))
    return pd.DataFrame({
        "Date": rows["Date"], "Sales": sales, "Low": sales * bundle["low"], "High": sales * bundle["high"],
    })


def opens_on(bundle, store_id, weekday):
    """Has this store ever opened on this weekday (1 = Monday, 7 = Sunday)?"""
    days = bundle["history"].group_avg.loc[store_id].index.get_level_values("DayOfWeek")
    return weekday in days


def forecast_tab(bundle):
    first_day = bundle["trained_to"] + pd.Timedelta(days=1)
    six_weeks = pd.date_range(first_day, periods=42)

    left, right = st.columns(2)
    store_id = left.selectbox("Store", bundle["history"].store_avg.index)
    day = right.date_input("Date", first_day + pd.Timedelta(days=2),
                           min_value=six_weeks[0], max_value=six_weeks[-1])
    holiday = left.selectbox("State holiday", list(HOLIDAYS))
    promo = right.checkbox("Promo running that day", value=True)
    school = right.checkbox("School holiday")

    day = pd.Timestamp(day)
    if not opens_on(bundle, store_id, day.dayofweek + 1):
        st.info(f"Store {store_id} has never opened on a {day.day_name()}, so expected sales are €0.")
    else:
        result = forecast(bundle, store_id, [day], promo, school, HOLIDAYS[holiday]).iloc[0]
        average = bundle["history"].store_avg.loc[store_id]
        st.metric("Predicted sales", f"€{result.Sales:,.0f}",
                  f"{100 * (result.Sales / average - 1):+.0f}% vs this store's average day")
        st.caption(f"About 8 days in 10 should land between €{result.Low:,.0f} and €{result.High:,.0f}.")

    st.subheader(f"Next six weeks for store {store_id}")
    open_days = [d for d in six_weeks if opens_on(bundle, store_id, d.dayofweek + 1)]
    lines = pd.concat([
        forecast(bundle, store_id, open_days, True).assign(Plan="With promo"),
        forecast(bundle, store_id, open_days, False).assign(Plan="Without promo"),
    ])
    st.altair_chart(
        alt.Chart(lines).mark_line(strokeWidth=2, point=True).encode(
            x=alt.X("Date:T", title=None),
            y=alt.Y("Sales:Q", title="Predicted sales (€)", axis=alt.Axis(format=",.0f")),
            color=alt.Color("Plan:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["With promo", "Without promo"], range=["#257de0", "#f47230"])),
            tooltip=[alt.Tooltip("Date:T", format="%a %d %b %Y"), "Plan:N", alt.Tooltip("Sales:Q", format=",.0f")],
        ),
        width="stretch",
    )
    st.caption("Open days only, assuming no holidays.")


def quality_tab():
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    test, periods = metrics["test"], metrics["periods"]
    best, base = test[metrics["best_model"]], test["Baseline"]
    st.write(f"Tested on {periods['test_start']} to {periods['test_end']}, six weeks the model had not seen.")
    a, b, c = st.columns(3)
    a.metric("Average error", f"€{best['MAE']:,.0f}", f"{100 * (best['MAE'] / base['MAE'] - 1):.0f}% vs baseline",
             delta_color="inverse")
    b.metric("Error as share of sales", f"{best['WAPE_pct']:.1f}%")
    c.metric("Days inside the range", f"{metrics['range_80pct']['test_days_inside_pct']:.0f}%")
    for name in ("model_comparison", "actual_vs_predicted", "feature_importance"):
        st.image(str(ROOT / "images" / f"{name}.png"))


def main():
    st.set_page_config(page_title="Rossmann sales forecast", page_icon="📈")
    st.title("Rossmann sales forecast")
    st.write("Predicts daily sales for each of 1,115 stores, up to six weeks ahead.")
    tab1, tab2 = st.tabs(["Forecast a store", "How good is it?"])
    with tab1:
        forecast_tab(load_bundle())
    with tab2:
        quality_tab()


if __name__ == "__main__":
    main()

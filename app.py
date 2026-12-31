"""Streamlit app: forecast daily sales for one store.   Run with:  streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from forecast.predict import forecast, forecast_dates, load_bundle, opens_on, reasons, store_ids

ROOT = Path(__file__).parent
HOLIDAYS = {"None": "0", "Public holiday": "a", "Easter": "b", "Christmas": "c"}
# Plain names for the app
LABELS = {
    "StoreDayPromoAvgSales": "Store's usual sales for this weekday and promo", "StoreAvgSales": "Store's average sales",
    "DaysToMonthEnd": "Days left in the month", "Day": "Day of the month", "DayOfWeek": "Weekday",
    "WeekOfYear": "Week of the year", "SchoolHoliday": "School holiday", "StateHoliday": "State holiday",
    "StoreType": "Store type", "CompetitionDistance": "Distance to competitor",
    "CompetitionMonths": "Time since competitor opened", "Promo2Active": "Long-running promo (Promo2)",
}


def reasons_chart(store_id, day, promo, school, holiday):
    typical, table = reasons(store_id, day, promo, school, holiday)
    table = table.head(6).assign(
        Reason=lambda t: t["Feature"].map(LABELS).fillna(t["Feature"]),
        Effect=lambda t: t["EffectPct"].map(lambda v: "Raises" if v >= 0 else "Lowers"),
    )
    st.subheader("Why this forecast?")
    st.write(f"The model starts from €{typical:,.0f}, its typical forecast, and each reason moves it up or down.")
    st.altair_chart(
        alt.Chart(table).mark_bar(height=18, cornerRadiusEnd=4).encode(
            x=alt.X("EffectPct:Q", title="Effect on the forecast (%)"),
            y=alt.Y("Reason:N", sort=list(table["Reason"]), title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("Effect:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["Raises", "Lowers"], range=["#257de0", "#f47230"])),
            tooltip=["Reason:N", alt.Tooltip("EffectPct:Q", format="+.1f", title="Effect (%)")],
        ),
        width="stretch",
    )
    st.caption("Calculated with SHAP. The six largest effects are shown. Percentages multiply, they don't add up.")


def forecast_tab():
    six_weeks = forecast_dates()

    left, right = st.columns(2)
    store_id = left.selectbox("Store", store_ids())
    day = right.date_input("Date", six_weeks[2],
                           min_value=six_weeks[0], max_value=six_weeks[-1])
    holiday = left.selectbox("State holiday", list(HOLIDAYS))
    promo = right.checkbox("Promo running that day", value=True)
    school = right.checkbox("School holiday")

    day = pd.Timestamp(day)
    if not opens_on(store_id, day.dayofweek + 1):
        st.info(f"Store {store_id} has never opened on a {day.day_name()}, so expected sales are €0.")
    else:
        result = forecast(store_id, [day], promo, school, HOLIDAYS[holiday]).iloc[0]
        average = load_bundle()["history"].store_avg.loc[store_id]
        st.metric("Predicted sales", f"€{result.Sales:,.0f}",
                  f"{100 * (result.Sales / average - 1):+.0f}% vs this store's average day")
        st.caption(f"About 8 days in 10 should land between €{result.Low:,.0f} and €{result.High:,.0f}.")
        reasons_chart(store_id, day, promo, school, HOLIDAYS[holiday])

    st.subheader(f"Next six weeks for store {store_id}")
    open_days = [d for d in six_weeks if opens_on(store_id, d.dayofweek + 1)]
    lines = pd.concat([
        forecast(store_id, open_days, True).assign(Plan="With promo"),
        forecast(store_id, open_days, False).assign(Plan="Without promo"),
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
        forecast_tab()
    with tab2:
        quality_tab()


if __name__ == "__main__":
    main()

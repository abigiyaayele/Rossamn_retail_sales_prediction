"""Charts from the data exploration.   Run with:  streamlit run dashboard/visualization.py"""
from pathlib import Path

import streamlit as st

IMAGES = Path(__file__).parent.parent / "images"
CHARTS = {
    "Correlation analysis": "corr.png",
    "Store types on open days": "storetype.png",
    "Customers on state holidays": "stateholiday.png",
    "Effect of assortment on sales": "assortment.png",
    "Mean monthly sales": "mean_monthly_sales.png",
    "Autocorrelation": "autocorr.png",
    "Partial autocorrelation": "partial ac.png",
    "Model comparison": "model_comparison.png",
    "Feature importance": "feature_importance.png",
    "Actual and predicted sales": "actual_vs_predicted.png",
}

st.title("Rossmann sales: data exploration")
for title, file in CHARTS.items():
    st.subheader(title)
    st.image(str(IMAGES / file))

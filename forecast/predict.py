"""Use the saved model. The app and the API both call this file, so they always agree."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from forecast.explain import explain_one, make_explainer
from forecast.features import build_features

MODEL_PATH = Path(__file__).parent.parent / "model" / "sales_model.joblib"
HORIZON_DAYS = 42


@lru_cache
def load_bundle():
    """The model, each store's past averages, the store table and the range factors."""
    return joblib.load(MODEL_PATH)


@lru_cache
def load_explainer():
    return make_explainer(load_bundle()["model"])


def forecast_dates():
    """The six weeks right after the training data."""
    return pd.date_range(load_bundle()["trained_to"] + pd.Timedelta(days=1), periods=HORIZON_DAYS)


def store_ids():
    return load_bundle()["history"].store_avg.index


def opens_on(store_id, weekday):
    """Has this store ever opened on this weekday (1 = Monday, 7 = Sunday)?"""
    days = load_bundle()["history"].group_avg.loc[store_id].index.get_level_values("DayOfWeek")
    return weekday in days


def _features(store_id, dates, promo, school_holiday, state_holiday):
    rows = pd.DataFrame({
        "Store": store_id, "Date": pd.to_datetime(dates), "Promo": int(promo),
        "SchoolHoliday": int(school_holiday), "StateHoliday": state_holiday,
    })
    return build_features(rows, load_bundle()["store"], load_bundle()["history"])


def forecast(store_id, dates, promo, school_holiday=False, state_holiday="0"):
    """Predicted sales in euros, with the range that should hold about 80% of days."""
    bundle = load_bundle()
    sales = np.expm1(bundle["model"].predict(_features(store_id, dates, promo, school_holiday, state_holiday)))
    return pd.DataFrame({
        "Date": pd.to_datetime(dates), "Sales": sales,
        "Low": sales * bundle["low"], "High": sales * bundle["high"],
    })


def reasons(store_id, date, promo, school_holiday=False, state_holiday="0"):
    """SHAP: how much each feature moved this one forecast. Returns (typical sales, table)."""
    return explain_one(load_explainer(), _features(store_id, [date], promo, school_holiday, state_holiday))

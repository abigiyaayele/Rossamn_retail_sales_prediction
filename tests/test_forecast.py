from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from forecast.features import FEATURES, SalesHistory, build_features, split_by_date
from forecast.lstm import make_windows
from forecast.metrics import scores

ROOT = Path(__file__).parent.parent


@pytest.fixture
def store():
    return pd.DataFrame({
        "Store": [1, 2], "StoreType": ["a", "d"], "Assortment": ["a", "c"],
        "CompetitionDistance": [500.0, np.nan], "CompetitionOpenSinceMonth": [1.0, np.nan],
        "CompetitionOpenSinceYear": [2015.0, np.nan], "Promo2": [1, 0], "Promo2SinceWeek": [10.0, np.nan],
        "Promo2SinceYear": [2014.0, np.nan], "PromoInterval": ["Mar,Jun,Sept,Dec", np.nan],
    })


@pytest.fixture
def sales():
    dates = pd.date_range("2015-01-01", "2015-06-30")
    df = pd.DataFrame([(s, d) for d in dates for s in (1, 2)], columns=["Store", "Date"])
    df["DayOfWeek"] = df["Date"].dt.dayofweek + 1
    df["Promo"], df["SchoolHoliday"], df["StateHoliday"] = 0, 0, "0"
    df["Customers"] = 100
    df["Sales"] = df["Store"] * 1000
    return df


def test_split_keeps_time_order_and_six_week_windows(sales):
    train, val, test = split_by_date(sales)
    assert train["Date"].max() < val["Date"].min() and val["Date"].max() < test["Date"].min()
    assert val["Date"].nunique() == test["Date"].nunique() == 42
    assert len(train) + len(val) + len(test) == len(sales)


def test_features_never_use_sales_or_customers(sales, store):
    history = SalesHistory().fit(sales)
    x = build_features(sales, store, history)
    changed = build_features(sales.assign(Sales=9, Customers=9), store, history)
    assert list(x.columns) == FEATURES and not {"Sales", "Customers"} & set(FEATURES)
    pd.testing.assert_frame_equal(x, changed)


def test_promo2_and_competition_features(sales, store):
    x = build_features(sales, store, SalesHistory().fit(sales))
    one, two = (sales["Store"] == 1).to_numpy(), (sales["Store"] == 2).to_numpy()
    assert set(x.loc[one & (x["Month"] == 3), "Promo2Active"]) == {1}
    assert set(x.loc[one & (x["Month"] == 4), "Promo2Active"]) == {0}
    assert x.loc[two, "Promo2Active"].sum() == 0
    assert set(x.loc[one & (x["Month"] == 3), "CompetitionMonths"]) == {2}


def test_history_falls_back_to_store_average(sales):
    no_sundays = sales[sales["DayOfWeek"] != 7]
    sunday = sales[(sales["DayOfWeek"] == 7) & (sales["Store"] == 2)].head(1)
    assert SalesHistory().fit(no_sundays).add_to(sunday)["StoreDayPromoAvgSales"].item() == 2000


def test_scores():
    result = scores([100, 200], [110, 180])
    assert result["MAE"] == 15 and result["WAPE_pct"] == 10 and result["RMSPE"] == 0.1


def test_lstm_target_is_the_day_after_the_window():
    x, y = make_windows(np.arange(60.0), window=48)
    assert x.shape == (12, 48, 1) and x[0, -1, 0] == 47 and y[0, 0] == 48


def test_app_predicts_sales_in_euros():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    with_promo = float(app.metric[0].value.strip("€").replace(",", ""))
    app.checkbox[0].uncheck().run()
    without_promo = float(app.metric[0].value.strip("€").replace(",", ""))
    assert 1000 < without_promo < with_promo < 50000


def test_app_says_closed_on_sunday():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.date_input[0].set_value(pd.Timestamp("2015-08-02").date()).run()
    assert not app.exception and "never opened on a Sunday" in app.info[0].value

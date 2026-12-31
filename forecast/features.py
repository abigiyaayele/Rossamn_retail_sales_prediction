"""Turn raw Rossmann rows into model features.

Rule for every feature here: it must be known six weeks in advance.
`Customers` is therefore never used, because nobody knows future customer counts.
"""
import numpy as np
import pandas as pd

FEATURES = [
    "DayOfWeek", "Day", "Month", "WeekOfYear", "Year", "DaysToMonthEnd",
    "Promo", "SchoolHoliday", "StateHoliday", "StoreType", "Assortment",
    "CompetitionDistance", "CompetitionMonths", "Promo2Active",
    "StoreAvgSales", "StoreDayPromoAvgSales",
]
STATE_HOLIDAY = {"0": 0, "a": 1, "b": 2, "c": 3}
STORE_TYPE = {"a": 0, "b": 1, "c": 2, "d": 3}
ASSORTMENT = {"a": 0, "b": 1, "c": 2}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sept", "Oct", "Nov", "Dec"]


def load_data(folder="data"):
    """Read train.csv and store.csv and keep the days on which stores were open.

    Closed days always have zero sales. Scoring them would make any model look
    better than it is, so they are left out of training and testing.
    """
    train = pd.read_csv(f"{folder}/train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    store = pd.read_csv(f"{folder}/store.csv")
    train = train[(train["Open"] == 1) & (train["Sales"] > 0)].drop(columns="Customers")
    return train.sort_values(["Date", "Store"]).reset_index(drop=True), store


def split_by_date(df, days=42):
    """Split into train / validation / test. The last two are six weeks each, in time order."""
    last = df["Date"].max()
    test_start = last - pd.Timedelta(days=days - 1)
    val_start = test_start - pd.Timedelta(days=days)
    train = df[df["Date"] < val_start]
    val = df[(df["Date"] >= val_start) & (df["Date"] < test_start)]
    test = df[df["Date"] >= test_start]
    return train, val, test


class SalesHistory:
    """Average past sales per store. Learn it from training rows only."""

    def fit(self, df):
        self.store_avg = df.groupby("Store")["Sales"].mean().rename("StoreAvgSales")
        self.group_avg = (
            df.groupby(["Store", "DayOfWeek", "Promo"])["Sales"].mean().rename("StoreDayPromoAvgSales")
        )
        return self

    def add_to(self, df):
        df = df.join(self.store_avg, on="Store")
        df = df.join(self.group_avg, on=["Store", "DayOfWeek", "Promo"])
        # e.g. a store that has never opened on a Sunday: fall back to its overall average
        df["StoreDayPromoAvgSales"] = df["StoreDayPromoAvgSales"].fillna(df["StoreAvgSales"])
        return df


def build_features(df, store, history):
    """Return the feature table, one row per input row, in the same order."""
    x = df.drop(columns=[c for c in ("Sales", "Customers") if c in df]).merge(
        store, on="Store", how="left", validate="many_to_one"
    )
    date = x["Date"].dt
    x["DayOfWeek"] = date.dayofweek + 1
    x["Day"] = date.day
    x["Month"] = date.month
    x["Year"] = date.year
    x["WeekOfYear"] = date.isocalendar().week.astype(int)
    x["DaysToMonthEnd"] = date.days_in_month - date.day

    x["StateHoliday"] = x["StateHoliday"].astype(str).map(STATE_HOLIDAY)
    x["StoreType"] = x["StoreType"].map(STORE_TYPE)
    x["Assortment"] = x["Assortment"].map(ASSORTMENT)

    # Months since the nearest competitor opened (missing stays missing, 0 = not open yet)
    months = 12 * (x["Year"] - x["CompetitionOpenSinceYear"]) + x["Month"] - x["CompetitionOpenSinceMonth"]
    x["CompetitionMonths"] = months.clip(lower=0, upper=60)

    # Promo2 restarts only in the months listed in PromoInterval, once the store has joined
    month_name = x["Month"].map(lambda m: MONTHS[m - 1])
    in_interval = np.array(
        [isinstance(i, str) and m in i.split(",") for i, m in zip(x["PromoInterval"], month_name)], dtype=bool
    )
    iso = x["Date"].dt.isocalendar()
    joined = (iso["year"].astype(int) * 100 + iso["week"].astype(int)) >= (
        x["Promo2SinceYear"] * 100 + x["Promo2SinceWeek"]
    )
    x["Promo2Active"] = (in_interval & joined.to_numpy(dtype=bool)).astype(int)

    x = history.add_to(x)
    return x[FEATURES]

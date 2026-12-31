"""Compare models on future dates, then train and save the final one.

Run from the repository root:  python -m forecast.train
"""
import argparse
import json

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split

from forecast.explain import make_explainer, mean_abs_shap
from forecast.features import FEATURES, SalesHistory, build_features, load_data, split_by_date
from forecast.metrics import scores
from forecast.plots import plot_actual_vs_predicted, plot_importance, plot_model_comparison
from forecast.tracking import log_run

MODELS = {
    "Random forest": lambda: RandomForestRegressor(
        n_estimators=60, min_samples_leaf=5, max_features=0.5, max_samples=0.4, n_jobs=-1, random_state=42
    ),
    "Gradient boosting": lambda: HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=50,
        early_stopping=False, random_state=42,
    ),
}


def fit_model(name, train, store):
    """Models learn log(sales), so a 10% miss counts the same in a small and a large store."""
    history = SalesHistory().fit(train)
    model = MODELS[name]().fit(build_features(train, store, history), np.log1p(train["Sales"]))
    return model, history


def predict(model, history, store, rows):
    return np.expm1(model.predict(build_features(rows, store, history)))


def baseline(train, rows):
    """No machine learning: the store's average for that weekday, with or without a promo."""
    return SalesHistory().fit(train).add_to(rows)["StoreDayPromoAvgSales"]


def main(data_folder):
    df, store = load_data(data_folder)
    train, val, test = split_by_date(df)
    print(f"train to {train.Date.max():%F}, validation to {val.Date.max():%F}, test to {test.Date.max():%F}")

    # 1. Choose the model on the validation weeks
    results = {"validation": {"Baseline": scores(val["Sales"], baseline(train, val))}}
    fitted = {}
    for name in MODELS:
        fitted[name] = fit_model(name, train, store)
        results["validation"][name] = scores(val["Sales"], predict(*fitted[name], store, val))
        print("validation", name, results["validation"][name], flush=True)
    best = min(MODELS, key=lambda n: results["validation"][n]["MAE"])

    # The 80% range comes from how far off the chosen model was in the validation weeks
    ratio = val["Sales"].to_numpy() / predict(*fitted[best], store, val)
    low, high = np.quantile(ratio, [0.1, 0.9])

    # 2. Score once on the test weeks, after retraining on everything before them
    past = df[df["Date"] < test["Date"].min()]
    results["test"] = {"Baseline": scores(test["Sales"], baseline(past, test))}
    for name in MODELS:
        model, history = fit_model(name, past, store)
        pred = predict(model, history, store, test)
        results["test"][name] = scores(test["Sales"], pred)
        print("test", name, results["test"][name], flush=True)
        if name == best:
            best_model, best_history, best_pred = model, history, pred
    actual = test["Sales"].to_numpy()
    results["best_model"] = best
    results["range_80pct"] = {
        "low_factor": round(float(low), 4),
        "high_factor": round(float(high), 4),
        "test_days_inside_pct": round(
            float(100 * np.mean((actual >= best_pred * low) & (actual <= best_pred * high))), 1
        ),
    }

    # 3. How much would a random split have flattered the same model?
    rand_train, rand_test = train_test_split(df, test_size=len(test), random_state=42)
    model, history = fit_model(best, rand_train, store)
    results["same_model_random_split"] = scores(rand_test["Sales"], predict(model, history, store, rand_test))

    # 4. Charts
    sample = build_features(test.sample(3000, random_state=42), store, best_history)
    importance = mean_abs_shap(make_explainer(best_model), sample)
    plot_model_comparison(results["test"], "images/model_comparison.png")
    plot_importance(FEATURES, importance, "images/feature_importance.png")
    plot_actual_vs_predicted(test["Date"], actual, best_pred, "images/actual_vs_predicted.png")

    # 5. Final model for the app: learn from every date available
    model, history = fit_model(best, df, store)
    joblib.dump(
        {"model": model, "history": history, "store": store, "low": low, "high": high,
         "trained_to": df["Date"].max()},
        "model/sales_model.joblib", compress=3,
    )
    results["periods"] = {
        "test_start": f"{test.Date.min():%F}", "test_end": f"{test.Date.max():%F}",
        "test_rows": len(test), "train_rows_before_test": len(past),
    }
    with open("reports/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    # 6. Record every model in MLflow, with the final files attached to the chosen one
    split = {"train_until": f"{past.Date.max():%F}", "test_days": test["Date"].nunique()}
    charts = [f"images/{n}.png" for n in ("model_comparison", "feature_importance", "actual_vs_predicted")]
    for name in ["Baseline", *MODELS]:
        params = {k: v for k, v in MODELS[name]().get_params().items() if v is not None} if name in MODELS else {}
        files = ["model/sales_model.joblib", "reports/metrics.json", *charts] if name == best else []
        log_run(name, {**split, **params}, results["validation"][name], results["test"][name], name == best, files)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data", help="folder with train.csv and store.csv")
    main(parser.parse_args().data)

import mlflow
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import app
from forecast import predict
from forecast.tracking import EXPERIMENT, log_run

client = TestClient(app)
MONDAY = "2015-08-03"


def test_shap_effects_add_up_to_the_forecast():
    typical, table = predict.reasons(1, MONDAY, True)
    total = np.expm1(np.log1p(typical) + table["ShapValue"].sum())
    assert total == pytest.approx(predict.forecast(1, [MONDAY], True)["Sales"].item())


def test_api_matches_the_shared_forecast_and_gives_reasons():
    body = client.post("/predict", json={"store": 1, "day": MONDAY, "promo": True}).json()
    assert body["open"] and body["low"] < body["predicted_sales"] < body["high"]
    assert body["predicted_sales"] == pytest.approx(predict.forecast(1, [MONDAY], True)["Sales"].item(), abs=0.01)
    assert len(body["top_reasons"]) == 5


def test_api_returns_zero_when_the_store_is_closed():
    body = client.post("/predict", json={"store": 1, "day": "2015-08-02"}).json()
    assert body["open"] is False and body["predicted_sales"] == 0


@pytest.mark.parametrize("change, status", [
    ({"store": 99999}, 404), ({"day": "2030-01-01"}, 422), ({"state_holiday": "birthday"}, 422),
])
def test_api_rejects_bad_input(change, status):
    assert client.post("/predict", json={"store": 1, "day": MONDAY, **change}).status_code == status


def test_health():
    assert client.get("/health").json() == {"status": "ok", "trained_to": "2015-07-31"}


def test_mlflow_records_params_and_scores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_id = log_run("Baseline", {"test_days": 42}, {"MAE": 2.0}, {"MAE": 1.0}, False)
    run = mlflow.get_run(run_id)
    assert mlflow.get_experiment(run.info.experiment_id).name == EXPERIMENT
    assert run.data.params["test_days"] == "42" and run.data.metrics == {"val_MAE": 2.0, "test_MAE": 1.0}

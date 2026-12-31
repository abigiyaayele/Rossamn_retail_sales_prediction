"""MLflow: keep a record of every training run (settings, scores and files).

Look at the runs with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import os

import mlflow

EXPERIMENT = "rossmann-sales"


def log_run(name, params, val_scores, test_scores, selected, files=()):
    """Save one model as one MLflow run, so runs can be sorted and compared side by side."""
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({"model": name, **params})
        mlflow.log_metrics({f"val_{k}": v for k, v in val_scores.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_scores.items()})
        mlflow.set_tag("selected", selected)
        for path in files:
            mlflow.log_artifact(path)
    return run.info.run_id

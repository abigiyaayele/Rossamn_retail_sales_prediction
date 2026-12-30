"""The scores used everywhere in this project, all in plain units."""
import numpy as np


def scores(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    error = predicted - actual
    return {
        # average miss, in euros per store per day
        "MAE": round(float(np.abs(error).mean()), 1),
        # total miss as a share of total sales
        "WAPE_pct": round(float(100 * np.abs(error).sum() / actual.sum()), 2),
        # the Kaggle competition's metric
        "RMSPE": round(float(np.sqrt(np.mean((error / actual) ** 2))), 4),
        "R2": round(float(1 - (error**2).sum() / ((actual - actual.mean()) ** 2).sum()), 4),
    }

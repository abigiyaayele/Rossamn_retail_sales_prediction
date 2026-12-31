"""SHAP explanations.

SHAP starts from the model's average prediction and splits the distance to one forecast
between the features. The parts always add up exactly to the prediction.

The model predicts log(sales), where adding is the same as multiplying in euros. So a SHAP
value v means "this feature multiplied the forecast by exp(v)", which we show as a percentage.
"""
import numpy as np
import pandas as pd
import shap


def make_explainer(model):
    return shap.TreeExplainer(model)


def explain_one(explainer, x_row):
    """Return the typical sales the model starts from, and each feature's effect in percent."""
    result = explainer(x_row)
    values = result.values[0]
    table = pd.DataFrame({
        "Feature": x_row.columns,
        "Value": x_row.iloc[0].to_numpy(dtype=float),
        "ShapValue": values,
        "EffectPct": 100 * np.expm1(values),
    })
    order = table["ShapValue"].abs().sort_values(ascending=False).index
    return float(np.expm1(result.base_values[0])), table.loc[order].reset_index(drop=True)


def mean_abs_shap(explainer, x):
    """Average size of each feature's effect over many forecasts."""
    return np.abs(explainer(x).values).mean(axis=0)

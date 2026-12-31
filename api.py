"""Prediction API.   Run with:  uvicorn api:app      Try it at:  http://localhost:8000/docs"""
from datetime import date
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from forecast import predict

HOLIDAY_CODES = {"none": "0", "public": "a", "easter": "b", "christmas": "c"}

app = FastAPI(title="Rossmann sales forecast", version="1.0")


class ForecastRequest(BaseModel):
    store: int = Field(examples=[1])
    day: date = Field(examples=["2015-08-03"])
    promo: bool = False
    school_holiday: bool = False
    state_holiday: Literal["none", "public", "easter", "christmas"] = "none"


class Reason(BaseModel):
    feature: str
    effect_pct: float


class ForecastResponse(BaseModel):
    store: int
    day: date
    open: bool
    predicted_sales: float
    low: float
    high: float
    top_reasons: list[Reason]


@app.get("/health")
def health():
    return {"status": "ok", "trained_to": f"{predict.load_bundle()['trained_to']:%Y-%m-%d}"}


@app.post("/predict")
def predict_sales(request: ForecastRequest) -> ForecastResponse:
    if request.store not in predict.store_ids():
        raise HTTPException(404, f"Unknown store {request.store}")
    dates = predict.forecast_dates()
    day = pd.Timestamp(request.day)
    if day not in dates:
        raise HTTPException(422, f"day must be from {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}")

    if not predict.opens_on(request.store, day.dayofweek + 1):
        return ForecastResponse(store=request.store, day=request.day, open=False,
                                predicted_sales=0, low=0, high=0, top_reasons=[])

    inputs = (request.promo, request.school_holiday, HOLIDAY_CODES[request.state_holiday])
    result = predict.forecast(request.store, [day], *inputs).iloc[0]
    _, table = predict.reasons(request.store, day, *inputs)
    return ForecastResponse(
        store=request.store, day=request.day, open=True,
        predicted_sales=round(result.Sales, 2), low=round(result.Low, 2), high=round(result.High, 2),
        top_reasons=[Reason(feature=r.Feature, effect_pct=round(r.EffectPct, 1))
                     for r in table.head(5).itertuples()],
    )

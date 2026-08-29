"""
Customer Churn Prediction - Backend API
=========================================
FastAPI service that loads the trained scikit-learn pipeline and
exposes endpoints for:
  - GET  /api/schema   -> feature schema (for building the frontend form)
  - GET  /api/metrics   -> model evaluation metrics
  - POST /api/predict  -> churn prediction for a single customer
  - GET  /api/health    -> health check

Run with:  uvicorn backend.app:app --reload --port 8000
"""

import json
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "churn_model.joblib"
SCHEMA_PATH = ROOT / "model" / "feature_schema.json"
METRICS_PATH = ROOT / "model" / "metrics.json"
FRONTEND_DIR = ROOT / "frontend"

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load artifacts at startup -----------------------------------------
if not MODEL_PATH.exists():
    raise RuntimeError(
        f"Model not found at {MODEL_PATH}. Run notebooks/train_model.py first."
    )

model = joblib.load(MODEL_PATH)
with open(SCHEMA_PATH) as f:
    SCHEMA = json.load(f)
with open(METRICS_PATH) as f:
    METRICS = json.load(f)


# --- Request schema ------------------------------------------------------
class CustomerInput(BaseModel):
    gender: str = Field(..., example="Female")
    SeniorCitizen: int = Field(..., ge=0, le=1, example=0)
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., ge=0, le=100, example=12)
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No")
    InternetService: str = Field(..., example="Fiber optic")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="Yes")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="Yes")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., ge=0, example=70.35)
    TotalCharges: float = Field(..., ge=0, example=845.5)


class PredictionResponse(BaseModel):
    churn_prediction: str
    churn_probability: float
    stay_probability: float
    risk_level: str


def build_feature_row(payload: CustomerInput) -> pd.DataFrame:
    row = payload.dict()
    tenure = max(row["tenure"], 1)
    row["AvgMonthlySpend"] = row["TotalCharges"] / tenure
    row["IsNewCustomer"] = int(row["tenure"] <= 6)
    row["NumServices"] = sum(
        1
        for key in [
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
        if row[key] == "Yes"
    )
    return pd.DataFrame([row])


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/api/schema")
def get_schema():
    return SCHEMA


@app.get("/api/metrics")
def get_metrics():
    return METRICS


@app.post("/api/predict", response_model=PredictionResponse)
def predict(payload: CustomerInput):
    try:
        X = build_feature_row(payload)
        proba = model.predict_proba(X)[0]
        churn_proba = float(proba[1])
        stay_proba = float(proba[0])

        if churn_proba >= 0.7:
            risk = "High"
        elif churn_proba >= 0.4:
            risk = "Medium"
        else:
            risk = "Low"

        return PredictionResponse(
            churn_prediction="Yes" if churn_proba >= 0.5 else "No",
            churn_probability=round(churn_proba, 4),
            stay_probability=round(stay_proba, 4),
            risk_level=risk,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# Serve the frontend as static files at the root, so the whole app
# runs from a single `uvicorn backend.app:app` command.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

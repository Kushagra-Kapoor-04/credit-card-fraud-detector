import os, sys, pickle
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

app = FastAPI(
    title="Credit Card Fraud Detector",
    description="Detects fraudulent transactions using XGBoost + SHAP",
    version="1.0.0"
)

# Feature column order — must match training data exactly
FEATURE_COLS = (
    ['Time'] +
    [f'V{i}' for i in range(1, 29)] +
    ['Amount']
)

# Load model at startup
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
try:
    with open(os.path.join(MODELS_DIR, 'xgb_model.pkl'), 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully.")
except FileNotFoundError:
    model = None
    print("Warning: Run python run.py first to train the model.")


class Transaction(BaseModel):
    V1: float; V2: float; V3: float; V4: float
    V5: float; V6: float; V7: float; V8: float
    V9: float; V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(..., ge=0, description="Transaction amount in USD")
    Time: float = Field(..., ge=0, description="Seconds from first transaction")


class Prediction(BaseModel):
    prediction: str
    fraud_probability: float
    risk_level: str
    threshold_used: float


@app.get("/")
def root():
    return {
        "status": "running",
        "model": "XGBoost Fraud Detector",
        "usage": "POST /predict with transaction features"
    }


@app.get("/health")
def health():
    return {"model_loaded": model is not None}


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction):
    if model is None:
        raise HTTPException(status_code=503,
                            detail="Model not loaded. Run python run.py first.")

    # Build DataFrame with exact column order matching training
    row = {
        'Time': transaction.Time,
        **{f'V{i}': getattr(transaction, f'V{i}') for i in range(1, 29)},
        'Amount': transaction.Amount,
    }
    features = pd.DataFrame([row])[FEATURE_COLS]

    prob = float(model.predict_proba(features)[0][1])
    threshold = 0.3

    prediction = "fraud" if prob >= threshold else "legitimate"
    risk_level = (
        "CRITICAL" if prob >= 0.8 else
        "HIGH"     if prob >= 0.5 else
        "MEDIUM"   if prob >= 0.3 else
        "LOW"
    )

    return Prediction(
        prediction=prediction,
        fraud_probability=round(prob, 4),
        risk_level=risk_level,
        threshold_used=threshold
    )
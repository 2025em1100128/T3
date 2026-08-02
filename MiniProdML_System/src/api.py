"""
Minimal online serving API (Deliverable C).

Inference pattern: online request-response. A human (HR business partner) is
in the loop looking up one employee at a time before a 1:1 conversation, so a
synchronous low-latency API fits better than a nightly batch score - the
alternative (Track B / batch scoring) would make sense if the consumer were a
weekly dashboard instead of an on-demand lookup.

Loads the model artifact that train.py's promotion gate selected (not
necessarily the newest one it trained) and reuses features.build_model_matrix
- the exact same function train.py used - so a single incoming JSON record is
featurized identically to how training rows were, by construction.

Run:
    uvicorn api:app --reload --port 8000
"""
import json
import os

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from features import build_model_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = FastAPI(title="Employee Attrition Risk API")

_model = joblib.load(os.path.join(MODELS_DIR, "promoted_model.joblib"))
_scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
_encoder_columns = joblib.load(os.path.join(MODELS_DIR, "encoder_columns.joblib"))
with open(os.path.join(MODELS_DIR, "promoted_model_meta.json")) as f:
    _meta = json.load(f)


class EmployeeRecord(BaseModel):
    Age: int
    BusinessTravel: str
    DailyRate: int
    Department: str
    DistanceFromHome: int
    Education: int
    EducationField: str
    EnvironmentSatisfaction: int
    Gender: str
    HourlyRate: int
    JobInvolvement: int
    JobLevel: int
    JobRole: str
    JobSatisfaction: int
    MaritalStatus: str
    MonthlyIncome: int
    MonthlyRate: int
    NumCompaniesWorked: int
    OverTime: str
    PercentSalaryHike: int
    PerformanceRating: int
    RelationshipSatisfaction: int
    StockOptionLevel: int
    TotalWorkingYears: int
    TrainingTimesLastYear: int
    WorkLifeBalance: int
    YearsAtCompany: int
    YearsInCurrentRole: int
    YearsSinceLastPromotion: int
    YearsWithCurrManager: int


@app.get("/health")
def health():
    return {"status": "ok", "model_version": _meta["model_version"]}


@app.post("/predict")
def predict(record: EmployeeRecord):
    row = pd.DataFrame([record.model_dump()])
    X = build_model_matrix(row, encoder_columns=_encoder_columns)
    X_s = pd.DataFrame(_scaler.transform(X), columns=X.columns)

    proba = float(_model.predict_proba(X_s)[0, 1])
    prediction = "Yes" if proba >= 0.5 else "No"

    return {
        "attrition_prediction": prediction,
        "attrition_probability": round(proba, 4),
        "model_name": _meta["model_name"],
        "model_version": _meta["model_version"],
    }

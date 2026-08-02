import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from api import app  # noqa: E402

client = TestClient(app)

SAMPLE_RECORD = {
    "Age": 30, "BusinessTravel": "Travel_Rarely", "DailyRate": 800, "Department": "Sales",
    "DistanceFromHome": 5, "Education": 3, "EducationField": "Marketing",
    "EnvironmentSatisfaction": 3, "Gender": "Female", "HourlyRate": 70, "JobInvolvement": 3,
    "JobLevel": 2, "JobRole": "Sales Executive", "JobSatisfaction": 2, "MaritalStatus": "Single",
    "MonthlyIncome": 5000, "MonthlyRate": 15000, "NumCompaniesWorked": 2, "OverTime": "Yes",
    "PercentSalaryHike": 12, "PerformanceRating": 3, "RelationshipSatisfaction": 3,
    "StockOptionLevel": 0, "TotalWorkingYears": 8, "TrainingTimesLastYear": 2,
    "WorkLifeBalance": 3, "YearsAtCompany": 4, "YearsInCurrentRole": 2,
    "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 2,
}


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_expected_shape():
    r = client.post("/predict", json=SAMPLE_RECORD)
    assert r.status_code == 200
    body = r.json()
    assert body["attrition_prediction"] in ("Yes", "No")
    assert 0.0 <= body["attrition_probability"] <= 1.0
    assert "model_version" in body


def test_predict_rejects_missing_field():
    bad_record = dict(SAMPLE_RECORD)
    del bad_record["Age"]
    r = client.post("/predict", json=bad_record)
    assert r.status_code == 422

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from features import ENGINEERED_FEATURE_COLUMNS, build_model_matrix, engineer_features  # noqa: E402


def _sample_row():
    return pd.DataFrame([{
        "Age": 30, "BusinessTravel": "Travel_Rarely", "DailyRate": 800, "Department": "Sales",
        "DistanceFromHome": 5, "Education": 3, "EducationField": "Marketing",
        "EnvironmentSatisfaction": 3, "Gender": "Female", "HourlyRate": 70, "JobInvolvement": 3,
        "JobLevel": 2, "JobRole": "Sales Executive", "JobSatisfaction": 2, "MaritalStatus": "Single",
        "MonthlyIncome": 5000, "MonthlyRate": 15000, "NumCompaniesWorked": 2, "OverTime": "Yes",
        "PercentSalaryHike": 12, "PerformanceRating": 3, "RelationshipSatisfaction": 3,
        "StockOptionLevel": 0, "TotalWorkingYears": 8, "TrainingTimesLastYear": 2,
        "WorkLifeBalance": 3, "YearsAtCompany": 4, "YearsInCurrentRole": 2,
        "YearsSinceLastPromotion": 1, "YearsWithCurrManager": 2,
    }])


def test_engineer_features_adds_all_expected_columns():
    out = engineer_features(_sample_row())
    for col in ENGINEERED_FEATURE_COLUMNS:
        assert col in out.columns


def test_tenure_ratio_matches_manual_calculation():
    out = engineer_features(_sample_row())
    assert out["TenureRatio"].iloc[0] == 4 / (8 + 1)


def test_overtime_interaction_is_zero_when_overtime_is_no():
    row = _sample_row()
    row["OverTime"] = "No"
    out = engineer_features(row)
    assert out["OverTime_LowSatisfaction"].iloc[0] == 0


def test_build_model_matrix_reindexes_to_training_columns():
    row = _sample_row()
    full = build_model_matrix(row)
    # Simulate serving-time reindex onto a training column list that has an
    # extra category the single incoming record doesn't have.
    training_columns = list(full.columns) + ["Department_Human Resources"]
    reindexed = build_model_matrix(row, encoder_columns=training_columns)
    assert list(reindexed.columns) == training_columns
    assert reindexed["Department_Human Resources"].iloc[0] == 0

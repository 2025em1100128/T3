"""
Shared feature engineering module.

Used by BOTH the offline training pipeline (train.py, on a dataframe of many rows)
and the online serving API (api.py, on a single JSON record converted to a
one-row dataframe). Keeping one function in one place is the whole point: if
training and serving ever computed these features differently, the model would
see different inputs at serve time than it learned from (training-serving skew).

In a real production setup this module - or the feature definitions in it -
would live in a shared feature store / feature table that both the batch
training job and the online API read from, instead of being duplicated code.
"""
import pandas as pd

RAW_NUMERIC_COLUMNS = [
    "Age", "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome",
    "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
]
RAW_CATEGORICAL_COLUMNS = [
    "BusinessTravel", "Department", "EducationField", "Gender", "JobRole",
    "MaritalStatus", "OverTime",
]
ENGINEERED_FEATURE_COLUMNS = [
    "SatisfactionIndex", "TenureRatio", "IncomePerYearWorked", "PromotionGap",
    "JobHoppingRate", "OverTime_LowSatisfaction",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered features to a raw HR-record dataframe (1+ rows).

    All 5 (+1 interaction) features are simple ratios/aggregations over raw
    fields already present in the source data - no lookups to other systems,
    so they can be computed identically offline (batch, over the whole
    training table) and online (per-request, over a single incoming record).
    """
    out = df.copy()

    out["SatisfactionIndex"] = out[[
        "JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"
    ]].mean(axis=1)

    out["TenureRatio"] = out["YearsAtCompany"] / (out["TotalWorkingYears"] + 1)
    out["IncomePerYearWorked"] = out["MonthlyIncome"] / (out["TotalWorkingYears"] + 1)
    out["PromotionGap"] = out["YearsSinceLastPromotion"] / (out["YearsAtCompany"] + 1)
    out["JobHoppingRate"] = out["NumCompaniesWorked"] / (out["TotalWorkingYears"] + 1)

    overtime_flag = (out["OverTime"] == "Yes").astype(int)
    out["OverTime_LowSatisfaction"] = overtime_flag * (5 - out["JobSatisfaction"])

    return out


def build_model_matrix(df: pd.DataFrame, encoder_columns=None) -> pd.DataFrame:
    """Turn an engineered dataframe into the numeric matrix the model expects.

    `encoder_columns` is the exact column set/order produced during training
    (from `X.columns` after `pd.get_dummies`). At serving time we reindex onto
    that same column list so a category missing from a single incoming record
    (or a category the model never saw) can't silently shift column order -
    another common source of training-serving skew.
    """
    engineered = engineer_features(df)
    feature_cols = RAW_NUMERIC_COLUMNS + ENGINEERED_FEATURE_COLUMNS + RAW_CATEGORICAL_COLUMNS
    X = engineered[feature_cols]
    X = pd.get_dummies(X, columns=RAW_CATEGORICAL_COLUMNS, drop_first=True)

    if encoder_columns is not None:
        X = X.reindex(columns=encoder_columns, fill_value=0)

    return X

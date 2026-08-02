"""Centralized configuration for the training pipeline and monitoring checks."""

RANDOM_STATE = 42

# Model promotion gate (train.py)
PROMOTION_MIN_AUC = 0.75
PROMOTION_MARGIN = -0.01  # candidate can be up to this much worse than baseline and still promote

# Drift check thresholds (monitoring/drift_check.py)
DRIFT_MEAN_SHIFT_THRESHOLD = 0.20
DRIFT_STD_SHIFT_THRESHOLD = 0.30
DRIFT_CHECK_COLUMNS = ["MonthlyIncome", "Age", "TotalWorkingYears", "SatisfactionIndex", "TenureRatio"]
DRIFT_VALID_RANGES = {"Age": (17, 65), "MonthlyIncome": (0, 50000), "TotalWorkingYears": (0, 45)}

# Retrain trigger thresholds (monitoring/retrain_trigger.py)
RETRAIN_MIN_NEW_LABELED_ROWS = 150
RETRAIN_MAX_DAYS_WITHOUT_RETRAIN = 90
RETRAIN_AUC_DROP_THRESHOLD = 0.03

# Serving API
API_DECISION_THRESHOLD = 0.5

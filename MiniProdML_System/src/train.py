"""
Training pipeline (Deliverable B): load -> split -> engineer features -> train
baseline + candidate -> evaluate -> save artifacts.

Baseline:  Logistic Regression (interpretable, fast, the sane default to beat).
Candidate: XGBoost (chosen for its strong precision on this dataset in the
           earlier Apex-2 project analysis of this same data).

Metrics: ROC-AUC (primary - ranks employees by attrition risk, which is how
HR would actually use this: a prioritised watch-list, not a hard yes/no) and
accuracy (secondary, easy to explain to non-technical stakeholders).

SMOTE is fit only on the training split, after the train/test split, so the
test fold never sees any synthetic rows derived from itself - resampling
before splitting (or before CV folds) leaks test-set information into
training and inflates the reported metrics.

Usage:
    python src/train.py
"""
import json
import os
from datetime import datetime

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import PROMOTION_MARGIN, PROMOTION_MIN_AUC, RANDOM_STATE
from features import build_model_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINING_TABLE = os.path.join(BASE_DIR, "data", "training_table.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
EVAL_DIR = os.path.join(BASE_DIR, "artifacts", "eval")


def evaluate(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(EVAL_DIR, exist_ok=True)

    df = pd.read_csv(TRAINING_TABLE)
    y = (df["Attrition"] == "Yes").astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    X_train = build_model_matrix(X_train_raw)
    X_test = build_model_matrix(X_test_raw, encoder_columns=X_train.columns)

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    X_train_bal, y_train_bal = SMOTE(random_state=RANDOM_STATE).fit_resample(
        X_train_s, y_train.reset_index(drop=True)
    )

    baseline = LogisticRegression(
        solver="liblinear", penalty="l2", C=1.0, class_weight="balanced",
        max_iter=1000, random_state=RANDOM_STATE,
    )
    baseline.fit(X_train_bal, y_train_bal)
    baseline_metrics = evaluate(baseline, X_test_s, y_test, "logistic_regression_baseline")

    candidate = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        eval_metric="logloss", random_state=RANDOM_STATE,
    )
    candidate.fit(X_train_bal, y_train_bal)
    candidate_metrics = evaluate(candidate, X_test_s, y_test, "xgboost_candidate")

    promote = (
        candidate_metrics["roc_auc"] >= PROMOTION_MIN_AUC
        and candidate_metrics["roc_auc"] >= baseline_metrics["roc_auc"] + PROMOTION_MARGIN
    )
    promoted_name = "xgboost_candidate" if promote else "logistic_regression_baseline"
    promoted_model = candidate if promote else baseline

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_version = f"v_{timestamp}"

    joblib.dump(baseline, os.path.join(MODELS_DIR, "logistic_regression_baseline.joblib"))
    joblib.dump(candidate, os.path.join(MODELS_DIR, "xgboost_candidate.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(list(X_train.columns), os.path.join(MODELS_DIR, "encoder_columns.joblib"))

    joblib.dump(promoted_model, os.path.join(MODELS_DIR, "promoted_model.joblib"))
    with open(os.path.join(MODELS_DIR, "promoted_model_meta.json"), "w") as f:
        json.dump({
            "model_name": promoted_name,
            "model_version": model_version,
            "promoted_at": datetime.now().isoformat(timespec="seconds"),
            "promotion_rule": f"AUC >= {PROMOTION_MIN_AUC} and candidate_AUC >= baseline_AUC {PROMOTION_MARGIN:+.2f}",
        }, f, indent=2)

    report = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "baseline": baseline_metrics,
        "candidate": candidate_metrics,
        "promoted": promoted_name,
        "promotion_reason": (
            f"Candidate ROC-AUC {candidate_metrics['roc_auc']} "
            f"{'meets' if promote else 'does not meet'} promotion rule "
            f"(>= {PROMOTION_MIN_AUC} and within {abs(PROMOTION_MARGIN)} AUC of baseline "
            f"{baseline_metrics['roc_auc']})."
        ),
    }
    with open(os.path.join(EVAL_DIR, "eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

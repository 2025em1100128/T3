"""
Retraining trigger logic (Deliverable D.3). Pseudo-code / a small pure
function - not wired to a scheduler. In production this would be evaluated
by a daily job that calls it with real values from the monitoring store.

Three signals, any one of which is sufficient to trigger a retrain:
  1. Enough new labeled data has accumulated since the last training run
     (new resignations/stays get labeled with a lag, so this is naturally
     slow - HR confirms attrition weeks after the fact).
  2. Recent-labeled-feedback AUC has dropped meaningfully vs the currently
     promoted model's training-time AUC (model going stale).
  3. The drift_check.py script above flagged a distribution shift on a key
     feature (leading indicator, catches problems before enough new labels
     exist to measure signal 2 directly).
"""
import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from config import (  # noqa: E402
    RETRAIN_AUC_DROP_THRESHOLD as AUC_DROP_THRESHOLD,
    RETRAIN_MAX_DAYS_WITHOUT_RETRAIN as MAX_DAYS_WITHOUT_RETRAIN,
    RETRAIN_MIN_NEW_LABELED_ROWS as MIN_NEW_LABELED_ROWS,
)


@dataclass
class RetrainSignals:
    days_since_last_train: int
    new_labeled_rows_since_last_train: int
    current_promoted_auc: float
    recent_labeled_feedback_auc: float
    drift_flagged: bool


def should_retrain(signals: RetrainSignals) -> dict:
    reasons = []

    if signals.new_labeled_rows_since_last_train >= MIN_NEW_LABELED_ROWS:
        reasons.append(
            f"{signals.new_labeled_rows_since_last_train} new labeled rows "
            f"since last train (>= {MIN_NEW_LABELED_ROWS})"
        )

    auc_drop = signals.current_promoted_auc - signals.recent_labeled_feedback_auc
    if auc_drop >= AUC_DROP_THRESHOLD:
        reasons.append(
            f"AUC dropped {auc_drop:.3f} on recent labeled feedback "
            f"(>= {AUC_DROP_THRESHOLD} threshold)"
        )

    if signals.drift_flagged:
        reasons.append("drift_check.py flagged a distribution shift on a key feature")

    if signals.days_since_last_train >= MAX_DAYS_WITHOUT_RETRAIN:
        reasons.append(
            f"{signals.days_since_last_train} days since last train "
            f"(>= {MAX_DAYS_WITHOUT_RETRAIN}-day floor)"
        )

    return {"retrain": len(reasons) > 0, "reasons": reasons}


if __name__ == "__main__":
    # Two example scenarios, using the drift result observed from drift_check.py.
    scenario_stable = RetrainSignals(
        days_since_last_train=10, new_labeled_rows_since_last_train=40,
        current_promoted_auc=0.804, recent_labeled_feedback_auc=0.79, drift_flagged=False,
    )
    scenario_after_drift_batch = RetrainSignals(
        days_since_last_train=10, new_labeled_rows_since_last_train=80,
        current_promoted_auc=0.804, recent_labeled_feedback_auc=0.79, drift_flagged=True,
    )

    for name, scenario in [("stable_week", scenario_stable), ("after_drift_batch", scenario_after_drift_batch)]:
        result = should_retrain(scenario)
        print(f"{name}: retrain={result['retrain']}")
        for reason in result["reasons"]:
            print(f"  - {reason}")

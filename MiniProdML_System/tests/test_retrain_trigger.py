import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "monitoring"))
from retrain_trigger import RetrainSignals, should_retrain  # noqa: E402


def test_no_retrain_when_all_signals_quiet():
    signals = RetrainSignals(
        days_since_last_train=5, new_labeled_rows_since_last_train=10,
        current_promoted_auc=0.80, recent_labeled_feedback_auc=0.79, drift_flagged=False,
    )
    result = should_retrain(signals)
    assert result["retrain"] is False
    assert result["reasons"] == []


def test_retrain_when_drift_flagged():
    signals = RetrainSignals(
        days_since_last_train=5, new_labeled_rows_since_last_train=10,
        current_promoted_auc=0.80, recent_labeled_feedback_auc=0.79, drift_flagged=True,
    )
    result = should_retrain(signals)
    assert result["retrain"] is True


def test_retrain_when_auc_drops_past_threshold():
    signals = RetrainSignals(
        days_since_last_train=5, new_labeled_rows_since_last_train=10,
        current_promoted_auc=0.80, recent_labeled_feedback_auc=0.75, drift_flagged=False,
    )
    result = should_retrain(signals)
    assert result["retrain"] is True
    assert "AUC dropped" in result["reasons"][0]


def test_retrain_when_days_floor_exceeded():
    signals = RetrainSignals(
        days_since_last_train=95, new_labeled_rows_since_last_train=0,
        current_promoted_auc=0.80, recent_labeled_feedback_auc=0.80, drift_flagged=False,
    )
    result = should_retrain(signals)
    assert result["retrain"] is True

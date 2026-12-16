"""How the predictor uses the novelty guard.

The rule under test: *never act alone on traffic the system has not seen the like
of.* Stub detector, stub models: every branch is reachable and deterministic.
"""

from __future__ import annotations

import numpy as np

from ai_soar.data.schema import BENIGN_LABEL, UNKNOWN_LABEL
from ai_soar.inference.schemas import FlowFeaturesRequest
from ai_soar.models.novelty import LEVEL_EXTREME, LEVEL_FAMILIAR, LEVEL_NOVEL
from tests.test_inference.test_predictor_policy import make_predictor


class StubNovelty:
    """Stand-in for a fitted NoveltyDetector with a fixed score."""

    threshold = 0.60
    extreme_threshold = 0.80

    def __init__(self, score: float) -> None:
        self._score = score
        self.calls = 0

    def score(self, X):  # noqa: ANN001
        self.calls += 1
        return np.array([self._score])

    def level(self, s: float) -> int:
        if s > self.extreme_threshold:
            return LEVEL_EXTREME
        return LEVEL_NOVEL if s > self.threshold else LEVEL_FAMILIAR

    def explain(self, x, top: int = 3):  # noqa: ANN001
        return ["Flow Duration", "Destination Port"][:top]


def with_guard(score: float, **kw):
    pred, s1, s2 = make_predictor(**kw)
    pred._novelty = StubNovelty(score)
    return pred, s1, s2


def flow(features):
    return FlowFeaturesRequest(features=features)


def test_familiar_traffic_keeps_the_normal_decision(synthetic_features) -> None:
    pred, _, _ = with_guard(0.30, gate_p=0.97, probs={"DDoS": 0.95})
    res = pred.predict(flow(synthetic_features))
    assert res.decision == "auto_response"
    assert res.novelty_score == 0.3


def test_novel_traffic_is_never_auto_responded(synthetic_features) -> None:
    pred, _, _ = with_guard(0.70, gate_p=0.97, probs={"DDoS": 0.99})
    res = pred.predict(flow(synthetic_features))

    assert res.decision == "unknown_queue"
    assert res.is_malicious is True
    assert res.family == "DDoS"                       # the guess is still reported
    assert "novel traffic" in res.decision_reason
    assert "Flow Duration" in res.decision_reason     # the analyst is told why
    assert "DDoS" in res.decision_reason


def test_novel_traffic_that_already_needs_a_human_keeps_that_decision(synthetic_features) -> None:
    pred, _, _ = with_guard(0.70, gate_p=0.97, probs={"Botnet": 0.99})
    assert pred.predict(flow(synthetic_features)).decision == "human_approval"


def test_novel_but_gate_benign_is_still_logged_only(synthetic_features) -> None:
    """Ordinary novelty alone must not flood the human queue."""
    pred, _, stage2 = with_guard(0.70, gate_p=0.02)
    res = pred.predict(flow(synthetic_features))
    assert res.decision == "log_only"
    assert res.family == BENIGN_LABEL
    assert stage2.calls == []


def test_extreme_novelty_overrides_a_benign_gate(synthetic_features) -> None:
    pred, _, _ = with_guard(0.95, gate_p=0.02)
    res = pred.predict(flow(synthetic_features))

    assert res.decision == "unknown_queue"
    assert res.is_malicious is False
    assert res.family == UNKNOWN_LABEL
    assert "extreme traffic" in res.decision_reason
    assert "closed-set" in res.decision_reason


def test_without_a_guard_behaviour_is_unchanged(synthetic_features) -> None:
    pred, _, _ = make_predictor(gate_p=0.97, probs={"DDoS": 0.99})
    res = pred.predict(flow(synthetic_features))
    assert res.decision == "auto_response"
    assert res.novelty_score is None


def test_non_finite_input_never_reaches_the_guard(nonfinite_features) -> None:
    pred, _, _ = with_guard(0.95, gate_p=0.99)
    res = pred.predict(flow(nonfinite_features))
    assert res.decision == "unknown_queue"
    assert pred._novelty.calls == 0


def test_health_reports_whether_the_guard_is_loaded() -> None:
    pred, _, _ = make_predictor()
    assert pred.health().novelty_guard_loaded is False
    pred._novelty = StubNovelty(0.1)
    assert pred.health().novelty_guard_loaded is True

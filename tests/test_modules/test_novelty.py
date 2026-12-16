"""Unit tests for the novelty guard (ai_soar.models.novelty).

Synthetic data only: the suite must run in seconds with no dataset. The claims
tested here are the mechanics (thresholds, persistence, explanations). How well
the guard works on REAL traffic is measured by ``scripts/train_novelty.py``,
not asserted here.
"""

from __future__ import annotations

import numpy as np
import pytest

from ai_soar.data.features import FEATURE_COLUMNS
from ai_soar.models.novelty import (
    LEVEL_EXTREME,
    LEVEL_FAMILIAR,
    LEVEL_NOVEL,
    NoveltyDetector,
    load_novelty,
    optional_load,
    save_novelty,
)

N_FEAT = len(FEATURE_COLUMNS)


def familiar(n: int, seed: int) -> np.ndarray:
    """Heavy-tailed positive 'flows', like real CICFlowMeter columns."""
    return np.random.default_rng(seed).lognormal(mean=3.0, sigma=1.0, size=(n, N_FEAT))


@pytest.fixture(scope="module")
def detector() -> NoveltyDetector:
    return NoveltyDetector.fit(
        familiar(4000, 1), familiar(3000, 2), quantile=0.99, extreme_quantile=0.999,
        n_estimators=60, random_state=0,
    )


def test_thresholds_are_ordered(detector) -> None:
    assert detector.extreme_threshold >= detector.threshold > 0


def test_familiar_traffic_is_rarely_flagged(detector) -> None:
    scores = detector.score(familiar(3000, 3))
    flagged = (detector.levels(scores) >= LEVEL_NOVEL).mean()
    assert flagged < 0.04            # ~1% expected from the 0.99 quantile


def test_traffic_unlike_training_is_flagged(detector) -> None:
    weird = familiar(500, 4) * 1000.0
    scores = detector.score(weird)
    assert (detector.levels(scores) >= LEVEL_NOVEL).mean() > 0.9


def test_level_boundaries(detector) -> None:
    assert detector.level(detector.threshold - 1e-6) == LEVEL_FAMILIAR
    assert detector.level(detector.threshold + 1e-6) in (LEVEL_NOVEL, LEVEL_EXTREME)
    assert detector.level(detector.extreme_threshold + 1e-6) == LEVEL_EXTREME


def test_explain_names_the_feature_that_left_the_known_range(detector) -> None:
    row = familiar(1, 5)[0].copy()
    idx = 7
    row[idx] = 1e12
    assert detector.explain(row, top=1) == [FEATURE_COLUMNS[idx]]


def test_explain_is_empty_for_an_ordinary_flow(detector) -> None:
    assert detector.explain(np.exp(np.full(N_FEAT, 3.0)) - 1.0) == []


def test_single_row_scoring_returns_one_score(detector) -> None:
    assert detector.score(familiar(1, 6)).shape == (1,)


def test_wrong_width_is_rejected(detector) -> None:
    with pytest.raises(ValueError, match="expected"):
        detector.score(np.ones((1, N_FEAT - 1)))


def test_save_and_load_round_trip(detector, tmp_path) -> None:
    path = save_novelty(detector, tmp_path / "novelty.joblib")
    loaded = load_novelty(path)
    x = familiar(20, 7)
    np.testing.assert_allclose(detector.score(x), loaded.score(x))
    assert loaded.threshold == detector.threshold


def test_load_rejects_a_detector_fitted_on_another_feature_space(tmp_path) -> None:
    other = NoveltyDetector.fit(
        familiar(500, 8), familiar(500, 9),
        feature_columns=[f"c{i}" for i in range(N_FEAT)],
        quantile=0.9, extreme_quantile=0.99, n_estimators=10,
    )
    path = save_novelty(other, tmp_path / "other.joblib")
    with pytest.raises(ValueError, match="feature space"):
        load_novelty(path)


def test_optional_load_returns_none_when_absent(tmp_path) -> None:
    assert optional_load(tmp_path / "missing.joblib") is None


def test_fit_ignores_non_finite_rows() -> None:
    X = familiar(600, 10)
    X[:50, 0] = np.inf
    X[50:80, 3] = np.nan
    det = NoveltyDetector.fit(X, familiar(600, 11), quantile=0.9, extreme_quantile=0.99, n_estimators=10)
    assert det.meta["n_fit"] == 520


@pytest.mark.parametrize("q,eq", [(0.4, 0.99), (0.99, 0.9), (0.99, 1.0)])
def test_fit_rejects_bad_quantiles(q, eq) -> None:
    with pytest.raises(ValueError):
        NoveltyDetector.fit(familiar(200, 12), familiar(200, 13), quantile=q, extreme_quantile=eq)

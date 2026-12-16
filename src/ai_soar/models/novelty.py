"""Novelty guard: "have I ever seen traffic that looks like this?"

WHY THIS EXISTS
---------------
Both LightGBM stages are *closed-set*: they can only answer with a family they
were trained on. Shown a genuinely new attack, they still pick a known family,
often with ~1.0 confidence (tier C and D of the evaluation measured exactly
this: only 63 of 10.7 M cross-dataset flows reached ``unknown_queue``). The
confidence floor therefore cannot protect the "new problem -> human" promise.

This module adds the missing piece: a small unsupervised model fitted on the
traffic the system was trained on. It does not say WHAT a flow is; it says
whether the flow is *unfamiliar*. The predictor uses it to withhold automatic
response from unfamiliar traffic and route it to a human instead.

DESIGN
------
- IsolationForest on a signed-log1p transform (flow features are heavy-tailed;
  raw values would let a few huge columns dominate the random splits).
- Two thresholds, both taken from quantiles of scores on a CALIBRATION split
  (never the fit data, which would look flatter than reality):
    ``threshold``          expected to flag ~(1 - quantile) of familiar flows
    ``extreme_threshold``  much stricter; even a flow the gate calls benign
                           goes to a human above this level
- A cheap per-feature range check names WHICH features are unfamiliar, so the
  analyst gets a reason instead of a bare score.
- ~1 ms per single-flow score (100 trees), so it fits the millisecond budget.

HONEST LIMITS
-------------
- Unsupervised novelty is noisy. The operating thresholds are a trade between
  analyst workload and coverage; ``scripts/train_novelty.py`` reports the
  flag rate per family on validation/test (and optionally on CSE-CIC-IDS2018)
  so the trade is measured, not guessed.
- A detector fitted on 2017 traffic will flag most of a different network as
  unfamiliar. That is the intended behaviour (route to a human), and also an
  analyst-workload cost: measure it before turning automation back on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import IsolationForest

from ai_soar.data.features import FEATURE_COLUMNS

NOVELTY_FILENAME = "novelty_iforest.joblib"

LEVEL_FAMILIAR = 0
LEVEL_NOVEL = 1
LEVEL_EXTREME = 2

_EPS = 1e-9


def transform(X: np.ndarray) -> np.ndarray:
    """Signed log1p: compresses heavy tails, keeps sign (some IAT/length cols are negative)."""
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def _finite_rows(X: np.ndarray) -> np.ndarray:
    mask = np.isfinite(X).all(axis=1)
    return X[mask]


@dataclass
class NoveltyDetector:
    """A fitted novelty guard. Higher score = more unfamiliar."""

    forest: IsolationForest
    feature_columns: list[str]
    lo: np.ndarray                 # per-feature 0.5th percentile (transformed space)
    hi: np.ndarray                 # per-feature 99.5th percentile (transformed space)
    threshold: float
    extreme_threshold: float
    meta: dict = field(default_factory=dict)

    # -- fitting ---------------------------------------------------------------
    @classmethod
    def fit(
        cls,
        X_fit: np.ndarray,
        X_calib: np.ndarray,
        feature_columns: Sequence[str] = FEATURE_COLUMNS,
        quantile: float = 0.995,
        extreme_quantile: float = 0.9999,
        n_estimators: int = 100,
        max_samples: int = 256,
        random_state: int = 42,
    ) -> "NoveltyDetector":
        """Fit on ``X_fit``; set thresholds from scores on a separate ``X_calib``."""
        if not 0.5 < quantile < extreme_quantile < 1.0:
            raise ValueError("need 0.5 < quantile < extreme_quantile < 1.0")
        cols = list(feature_columns)
        Xf = _finite_rows(transform(X_fit))
        Xc = _finite_rows(transform(X_calib))
        for name, arr in (("X_fit", Xf), ("X_calib", Xc)):
            if arr.shape[1] != len(cols):
                raise ValueError(f"{name} has {arr.shape[1]} columns, expected {len(cols)}")
            if len(arr) < 10:
                raise ValueError(f"{name} has fewer than 10 finite rows")

        forest = IsolationForest(
            n_estimators=n_estimators,
            max_samples=min(max_samples, len(Xf)),
            random_state=random_state,
            n_jobs=-1,
        ).fit(Xf)
        forest.n_jobs = 1  # single-flow scoring: a thread pool only adds overhead

        calib_scores = -forest.score_samples(Xc)
        threshold = float(np.quantile(calib_scores, quantile))
        extreme = float(max(np.quantile(calib_scores, extreme_quantile), threshold))

        meta = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_fit": int(len(Xf)),
            "n_calibration": int(len(Xc)),
            "quantile": quantile,
            "extreme_quantile": extreme_quantile,
            "n_estimators": n_estimators,
            "max_samples": int(forest.max_samples_),
            "sklearn_version": sklearn.__version__,
        }
        return cls(
            forest=forest,
            feature_columns=cols,
            lo=np.quantile(Xf, 0.005, axis=0),
            hi=np.quantile(Xf, 0.995, axis=0),
            threshold=threshold,
            extreme_threshold=extreme,
            meta=meta,
        )

    # -- scoring ---------------------------------------------------------------
    def score(self, X: np.ndarray) -> np.ndarray:
        """Unfamiliarity score per row (higher = more unfamiliar). Rows must be finite."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X.shape[1] != len(self.feature_columns):
            raise ValueError(
                f"expected {len(self.feature_columns)} features, got {X.shape[1]}"
            )
        return -self.forest.score_samples(transform(X))

    def level(self, score: float) -> int:
        if score > self.extreme_threshold:
            return LEVEL_EXTREME
        if score > self.threshold:
            return LEVEL_NOVEL
        return LEVEL_FAMILIAR

    def levels(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores)
        out = np.zeros(len(scores), dtype=np.int8)
        out[scores > self.threshold] = LEVEL_NOVEL
        out[scores > self.extreme_threshold] = LEVEL_EXTREME
        return out

    def explain(self, x: np.ndarray, top: int = 3) -> list[str]:
        """Names of the features furthest outside the range seen in training."""
        row = transform(np.asarray(x, dtype=np.float64).reshape(-1))
        width = np.maximum(self.hi - self.lo, _EPS)
        excess = np.maximum(self.lo - row, row - self.hi) / width
        order = np.argsort(excess)[::-1][:top]
        return [self.feature_columns[i] for i in order if excess[i] > 0]


# -- persistence --------------------------------------------------------------
def save_novelty(detector: NoveltyDetector, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, path)
    return path


def load_novelty(path: Path | str) -> NoveltyDetector:
    """Load and verify the detector was fitted on the serving feature space."""
    detector = joblib.load(path)
    if not isinstance(detector, NoveltyDetector):
        raise TypeError(f"{path} does not contain a NoveltyDetector")
    if list(detector.feature_columns) != list(FEATURE_COLUMNS):
        raise ValueError(
            "novelty detector was fitted on a different feature space than FEATURE_COLUMNS"
        )
    return detector


def optional_load(path: Path | str) -> Optional[NoveltyDetector]:
    """Load if the artefact exists, else None (the guard is optional by design)."""
    path = Path(path)
    return load_novelty(path) if path.exists() else None

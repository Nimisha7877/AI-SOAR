"""Train the novelty guard and MEASURE what it would do before you trust it.

The guard (ai_soar.models.novelty) answers "is this flow unlike anything the
models were trained on?". The predictor uses it to withhold automatic response
from unfamiliar traffic. This script:

1. fits an IsolationForest on a sample of the CICIDS2017 TRAIN split,
2. sets both thresholds from the VALIDATION split (never the fit data),
3. reports how often it fires, per family, on val and test, and, optionally,
   on the CSE-CIC-IDS2018 tier-D parquet files,
4. writes ``artifacts/models/novelty_iforest.joblib`` and
   ``artifacts/reports/novelty_report.json``.

Read the report before shipping the artefact. Two numbers matter:

* KNOWN attack families flagged on the 2017 test split. If this is high, the
  guard would block automation of attacks the classifier handles well: raise
  ``--quantile``.
* Flag rate on 2018. A detector fitted on 2017 SHOULD fire on much of a different
  network (that is the "new environment -> human" promise), but every flag is a
  human ticket, so the rate is an analyst-workload cost to accept knowingly.

Usage (from the project root, with the CICIDS2017 splits already built):

    python scripts/train_novelty.py
    python scripts/train_novelty.py --sample 200000 --quantile 0.995 --external
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:               # run from anywhere, no PYTHONPATH needed
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from ai_soar.config import get_settings  # noqa: E402
from ai_soar.data.features import FEATURE_COLUMNS, X_y, load_split  # noqa: E402
from ai_soar.data.labels import FAMILY_COLUMN  # noqa: E402
from ai_soar.evaluation.metrics import save_report  # noqa: E402
from ai_soar.models.novelty import (  # noqa: E402
    LEVEL_EXTREME,
    LEVEL_NOVEL,
    NOVELTY_FILENAME,
    NoveltyDetector,
    save_novelty,
)
from ai_soar.utils.logging import configure_from_settings, get_logger  # noqa: E402

log = get_logger("train_novelty")

EXTERNAL_SUBDIR = "_processed"          # where build_dataset2018.py writes its parquet


def _rates(det: NoveltyDetector, X: np.ndarray, y: np.ndarray) -> dict:
    """Flag rates overall and per family."""
    scores = det.score(X)
    lv = det.levels(scores)
    out = {
        "n": int(len(X)),
        "novel_rate": round(float((lv >= LEVEL_NOVEL).mean()), 5),
        "extreme_rate": round(float((lv >= LEVEL_EXTREME).mean()), 5),
        "per_family": {},
    }
    for fam in sorted(set(y.tolist())):
        m = y == fam
        out["per_family"][str(fam)] = {
            "n": int(m.sum()),
            "novel_rate": round(float((lv[m] >= LEVEL_NOVEL).mean()), 5),
            "extreme_rate": round(float((lv[m] >= LEVEL_EXTREME).mean()), 5),
        }
    return out


def _external(det: NoveltyDetector, base: Path, per_file: int, seed: int) -> Optional[dict]:
    """Score a RANDOM sample of each 2018 file (the files are grouped by machine,
    so a prefix would be the single worst-case family: sample, never slice)."""
    files = sorted(base.glob("*.parquet"))
    if not files:
        log.warning("no 2018 parquet under %s - run scripts/build_dataset2018.py first", base)
        return None
    rng = np.random.default_rng(seed)
    cols = list(FEATURE_COLUMNS) + [FAMILY_COLUMN]
    xs, ys = [], []
    for f in files:
        pf = pq.ParquetFile(f)
        total = max(pf.metadata.num_rows, 1)
        frac = min(1.0, per_file / total)
        for batch in pf.iter_batches(batch_size=200_000, columns=cols):
            df = batch.to_pandas()
            keep = rng.random(len(df)) < frac
            df = df[keep]
            if len(df):
                xs.append(df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32))
                ys.append(df[FAMILY_COLUMN].to_numpy(dtype=object))
    X, y = np.vstack(xs), np.concatenate(ys)
    finite = np.isfinite(X).all(axis=1)
    X, y = X[finite], y[finite]
    log.info("2018 sample: %d finite flows from %d files", len(X), len(files))
    return _rates(det, X, y)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sample", type=int, default=400_000, help="max rows per split (default 400k)")
    ap.add_argument("--quantile", type=float, default=0.995,
                    help="novel threshold = this quantile of validation scores (default 0.995)")
    ap.add_argument("--extreme-quantile", type=float, default=0.9999,
                    help="extreme threshold quantile (default 0.9999)")
    ap.add_argument("--trees", type=int, default=100)
    ap.add_argument("--external", action="store_true",
                    help="also score a random sample of the CSE-CIC-IDS2018 parquet files")
    ap.add_argument("--external-per-file", type=int, default=200_000)
    args = ap.parse_args(argv)

    settings = get_settings()
    configure_from_settings(settings)
    models_dir = Path(settings.paths.models)

    log.info("loading splits (sample=%d)...", args.sample)
    X_tr, _ = X_y(load_split("train", max_rows=args.sample))
    X_va, y_va = X_y(load_split("val", max_rows=args.sample))
    X_te, y_te = X_y(load_split("test", max_rows=args.sample))

    t0 = time.perf_counter()
    det = NoveltyDetector.fit(
        X_tr, X_va,
        quantile=args.quantile,
        extreme_quantile=args.extreme_quantile,
        n_estimators=args.trees,
    )
    log.info("fitted in %.1fs: threshold=%.4f extreme=%.4f",
             time.perf_counter() - t0, det.threshold, det.extreme_threshold)

    # single-flow latency, the number that matters for the per-request path
    lat = []
    for i in range(300):
        s = time.perf_counter()
        det.score(X_te[i % len(X_te)][None, :])
        lat.append((time.perf_counter() - s) * 1000)
    lat.sort()

    report = {
        "generated_by": "scripts/train_novelty.py",
        "meta": det.meta,
        "threshold": det.threshold,
        "extreme_threshold": det.extreme_threshold,
        "single_flow_latency_ms": {"p50": round(lat[150], 3), "p95": round(lat[285], 3)},
        "validation_2017": _rates(det, X_va, y_va),
        "test_2017": _rates(det, X_te, y_te),
        "caveat": (
            "Thresholds come from validation scores, so validation novel_rate is ~(1-quantile) "
            "by construction; test_2017 is the honest in-distribution check. A high rate on "
            "known attack families means the guard would block automation the classifier "
            "handles well. A high rate on 2018 is the intended 'new environment -> human' "
            "behaviour AND an analyst-workload cost."
        ),
    }
    if args.external:
        ext = _external(det, Path(settings.paths.external) / EXTERNAL_SUBDIR,
                        args.external_per_file, seed=42)
        if ext is not None:
            report["cross_dataset_2018_sample"] = ext

    path = save_novelty(det, models_dir / NOVELTY_FILENAME)
    save_report(report, "novelty_report.json")

    print("\n================ NOVELTY GUARD TRAINED ================")
    print(f"artefact           : {path}")
    print(f"thresholds         : novel>{det.threshold:.4f}  extreme>{det.extreme_threshold:.4f}")
    print(f"single-flow latency: p50 {report['single_flow_latency_ms']['p50']} ms, "
          f"p95 {report['single_flow_latency_ms']['p95']} ms")
    t = report["test_2017"]
    print(f"2017 test flagged  : novel {t['novel_rate']:.2%}, extreme {t['extreme_rate']:.2%}")
    for fam, r in t["per_family"].items():
        print(f"   {fam:<13} n={r['n']:<7} novel {r['novel_rate']:.2%}  extreme {r['extreme_rate']:.2%}")
    if "cross_dataset_2018_sample" in report:
        x = report["cross_dataset_2018_sample"]
        print(f"2018 sample flagged: novel {x['novel_rate']:.2%}, extreme {x['extreme_rate']:.2%}")
        for fam, r in x["per_family"].items():
            print(f"   {fam:<13} n={r['n']:<7} novel {r['novel_rate']:.2%}  extreme {r['extreme_rate']:.2%}")
    print("Restart the API to load it; /health then shows novelty_guard_loaded=true.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

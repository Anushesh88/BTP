"""
Uncertainty for small, imbalanced test sets.

The held-out test split has 85 paintings in ~73 album groups, and the minority classes have
2-8 examples, so a single macro F1 can move by 0.1 when one painting flips. Every headline
number is therefore reported with a 95% bootstrap interval, and comparisons against the
majority-class floor and the baseline use a paired bootstrap.

Resampling is by album group (cluster bootstrap): paintings from the same album share palette,
border and hand, so treating them as independent would make the intervals too narrow.
"""

import warnings
from typing import Callable, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def macro_f1(y_true, y_pred) -> float:
    # sklearn default: averaged over every class in y_true or y_pred, so predicting a class that
    # never occurs in the sample counts as a 0 (same definition as the per-phase reports).
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


METRICS: Dict[str, Callable] = {
    "macro_f1": macro_f1,
    "balanced_accuracy": lambda t, p: float(balanced_accuracy_score(t, p)),
    "accuracy": lambda t, p: float(accuracy_score(t, p)),
}


def _cluster_indices(groups: Optional[Sequence], n: int, rng: np.random.Generator):
    """Return a function that draws one bootstrap resample of row indices."""
    if groups is None:
        return lambda: rng.integers(0, n, n)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = [np.where(groups == g)[0] for g in uniq]
    return lambda: np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])


def bootstrap_metrics(
    y_true: Sequence,
    preds: Dict[str, Sequence],
    groups: Optional[Sequence] = None,
    n_boot: int = 2000,
    seed: int = 0,
    reference: Optional[str] = None,
) -> Dict[str, Dict]:
    """
    Point estimate and 95% percentile interval of each metric for each predictor in `preds`
    (e.g. {"final": ..., "baseline": ..., "majority": ...}), all on the same resamples.

    If `reference` names a predictor, also returns for every other predictor the paired
    difference (predictor - reference) in macro F1 with its 95% interval and the share of
    resamples in which the predictor is strictly better.
    """
    y_true = np.asarray(y_true)
    preds = {k: np.asarray(v) for k, v in preds.items()}
    rng = np.random.default_rng(seed)
    draw = _cluster_indices(groups, len(y_true), rng)

    boot = {k: {m: [] for m in METRICS} for k in preds}
    with warnings.catch_warnings():
        # Resamples routinely miss a rare class; sklearn warns about that on every draw
        warnings.simplefilter("ignore", UserWarning)
        for _ in range(n_boot):
            idx = draw()
            yt = y_true[idx]
            for k, yp in preds.items():
                for m, fn in METRICS.items():
                    boot[k][m].append(fn(yt, yp[idx]))

    out = {}
    for k, yp in preds.items():
        out[k] = {}
        for m, fn in METRICS.items():
            arr = np.asarray(boot[k][m])
            out[k][m] = {"point": fn(y_true, yp), "ci_low": float(np.percentile(arr, 2.5)),
                         "ci_high": float(np.percentile(arr, 97.5))}

    if reference is not None:
        ref = np.asarray(boot[reference]["macro_f1"])
        for k in preds:
            if k == reference:
                continue
            d = np.asarray(boot[k]["macro_f1"]) - ref
            out[k][f"macro_f1_minus_{reference}"] = {
                "point": out[k]["macro_f1"]["point"] - out[reference]["macro_f1"]["point"],
                "ci_low": float(np.percentile(d, 2.5)), "ci_high": float(np.percentile(d, 97.5)),
                "p_better": float((d > 0).mean()),
            }
    return out


def verdict(diff: Dict) -> str:
    """Plain-language reading of a paired macro-F1 difference interval."""
    if diff["ci_low"] > 0:
        return "better"
    if diff["ci_high"] < 0:
        return "worse"
    return "not distinguishable"


def fmt_ci(m: Dict, pct: bool = False) -> str:
    if pct:
        return f"{m['point']*100:.1f}% [{m['ci_low']*100:.1f}, {m['ci_high']*100:.1f}]"
    return f"{m['point']:.3f} [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"

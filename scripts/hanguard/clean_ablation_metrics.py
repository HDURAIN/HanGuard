"""Validation threshold, binary metrics and paired group-level intervals."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def accuracy_threshold(y: Sequence[int], probability: Sequence[float]) -> float:
    """Exactly maximize validation accuracy; ties use the value nearest 0.5."""
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(probability, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or not len(y) or not np.isfinite(p).all():
        raise ValueError("Nonempty aligned finite predictions required")
    order = np.argsort(p, kind="stable")
    ys, ps = y[order], p[order]
    starts = np.r_[0, np.flatnonzero(ps[1:] != ps[:-1]) + 1]
    cumulative = np.r_[0, np.cumsum(1 - 2 * ys)]
    correct = np.r_[ys.sum() + cumulative[starts], (1 - ys).sum()]
    thresholds = np.r_[ps[starts], np.nextafter(ps[-1], np.inf)]
    best = np.flatnonzero(correct == correct.max())
    return float(thresholds[best[np.argmin(abs(thresholds[best] - 0.5))]])


def binary_metrics(y: Sequence[int], probability: Sequence[float], threshold: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y, dtype=np.int64)
    probability = np.asarray(probability, dtype=np.float64)
    if y.shape != probability.shape or not np.isfinite(probability).all():
        raise ValueError("Aligned finite labels and probabilities required")
    prediction = probability >= threshold
    tp = int(((y == 1) & prediction).sum())
    tn = int(((y == 0) & ~prediction).sum())
    fp = int(((y == 0) & prediction).sum())
    fn = int(((y == 1) & ~prediction).sum())
    clipped = np.clip(probability, 1e-12, 1 - 1e-12)
    result = dict(
        n=int(len(y)),
        accuracy=(tp + tn) / max(1, len(y)),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        recall=tp / max(1, tp + fn),
        precision=tp / max(1, tp + fp),
        fpr=fp / max(1, fp + tn),
        bce=float(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)).mean()),
        brier=float(np.square(probability - y).mean()),
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        threshold=float(threshold),
    )
    result["auroc"] = float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None
    result["auprc"] = float(average_precision_score(y, probability)) if len(np.unique(y)) == 2 else None
    return result


def _metrics_from_confusion(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    tp, tn, fp, fn = (values[..., i] for i in range(4))
    total = np.maximum(1.0, tp + tn + fp + fn)
    accuracy = (tp + tn) / total
    f1 = 2 * tp / np.maximum(1.0, 2 * tp + fp + fn)
    return accuracy, f1


def _group_confusions(
    y: np.ndarray, candidate: np.ndarray, baseline: np.ndarray, groups: Sequence[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = np.asarray(groups).astype(str)
    if not (len(y) == len(candidate) == len(baseline) == len(groups)):
        raise ValueError("Labels, predictions, and groups must align")
    unique, inverse = np.unique(groups, return_inverse=True)
    candidate_counts = np.zeros((len(unique), 4), dtype=np.float64)
    baseline_counts = np.zeros_like(candidate_counts)
    for column, mask in enumerate(
        (
            (y == 1) & candidate,
            (y == 0) & ~candidate,
            (y == 0) & candidate,
            (y == 1) & ~candidate,
        )
    ):
        candidate_counts[:, column] = np.bincount(inverse, weights=mask, minlength=len(unique))
    for column, mask in enumerate(
        (
            (y == 1) & baseline,
            (y == 0) & ~baseline,
            (y == 0) & baseline,
            (y == 1) & ~baseline,
        )
    ):
        baseline_counts[:, column] = np.bincount(inverse, weights=mask, minlength=len(unique))
    return unique, candidate_counts, baseline_counts


def group_cluster_bootstrap(
    labels: Sequence[int],
    probability_a: Sequence[float],
    probability_b: Sequence[float],
    groups: Sequence[Any],
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    n_resamples: int = 2000,
    seed: int = 42,
    *,
    repetitions: int | None = None,
) -> dict:
    """Paired cluster bootstrap, resampling whole ``group_id`` clusters."""
    y = np.asarray(labels, dtype=np.int64)
    candidate = np.asarray(probability_a) >= threshold_a
    baseline = np.asarray(probability_b) >= threshold_b
    repetitions = int(n_resamples if repetitions is None else repetitions)
    unique, a, b = _group_confusions(y, candidate, baseline, groups)
    if repetitions < 1 or len(unique) < 1:
        raise ValueError("Positive repetitions and at least one group required")
    observed_a = a.sum(0)
    observed_b = b.sum(0)
    acc_a, f1_a = _metrics_from_confusion(observed_a)
    acc_b, f1_b = _metrics_from_confusion(observed_b)
    rng = np.random.default_rng(seed)
    accuracy_samples = np.empty(repetitions, dtype=np.float64)
    f1_samples = np.empty(repetitions, dtype=np.float64)
    # Small chunks bound memory when nearly every row has a unique group.
    cursor = 0
    while cursor < repetitions:
        size = min(8, repetitions - cursor)
        draws = rng.integers(0, len(unique), size=(size, len(unique)))
        a_sum = a[draws].sum(1)
        b_sum = b[draws].sum(1)
        a_acc, a_f1 = _metrics_from_confusion(a_sum)
        b_acc, b_f1 = _metrics_from_confusion(b_sum)
        accuracy_samples[cursor : cursor + size] = a_acc - b_acc
        f1_samples[cursor : cursor + size] = a_f1 - b_f1
        cursor += size

    def summarize(observed: float, samples: np.ndarray) -> dict:
        return dict(
            delta=float(observed),
            ci95=[float(x) for x in np.quantile(samples, [0.025, 0.975])],
            bootstrap_mean=float(samples.mean()),
        )

    result = dict(
        groups=int(len(unique)),
        repetitions=int(repetitions),
        seed=int(seed),
        unit="group_id cluster",
        accuracy=summarize(float(acc_a - acc_b), accuracy_samples),
        f1=summarize(float(f1_a - f1_b), f1_samples),
    )
    result.update(
        observed=result["accuracy"]["delta"],
        ci_low=result["accuracy"]["ci95"][0],
        ci_high=result["accuracy"]["ci95"][1],
    )
    return result

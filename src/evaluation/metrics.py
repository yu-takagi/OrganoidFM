from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


@dataclass
class MetricResult:
    name: str
    value: float
    ci_low: float
    ci_high: float
    n_samples: int

    def __repr__(self) -> str:
        return f"{self.name}: {self.value:.4f} [{self.ci_low:.4f}, {self.ci_high:.4f}]"


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.RandomState(seed)
    n = len(y_true)
    point = metric_fn(y_true, y_pred)

    scores = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        try:
            s = metric_fn(y_true[idx], y_pred[idx])
            scores.append(s)
        except (ValueError, ZeroDivisionError):
            continue

    if not scores:
        return point, point, point

    alpha = (1 - confidence) / 2
    ci_low = np.percentile(scores, alpha * 100)
    ci_high = np.percentile(scores, (1 - alpha) * 100)
    return point, ci_low, ci_high


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    multilabel: bool = False,
    n_bootstrap: int = 1000,
) -> list[MetricResult]:
    results = []
    n = len(y_true)

    val, lo, hi = bootstrap_ci(y_true, y_pred, accuracy_score, n_bootstrap)
    results.append(MetricResult("accuracy", val, lo, hi, n))

    def macro_f1(yt, yp):
        return f1_score(yt, yp, average="macro", zero_division=0)

    val, lo, hi = bootstrap_ci(y_true, y_pred, macro_f1, n_bootstrap)
    results.append(MetricResult("macro_f1", val, lo, hi, n))

    def weighted_f1(yt, yp):
        return f1_score(yt, yp, average="weighted", zero_division=0)

    val, lo, hi = bootstrap_ci(y_true, y_pred, weighted_f1, n_bootstrap)
    results.append(MetricResult("weighted_f1", val, lo, hi, n))

    if y_prob is not None:
        try:
            if multilabel:
                def auc_fn(yt, yp):
                    return roc_auc_score(yt, yp, average="macro")
                auc_prob = y_prob
            else:
                if y_prob.ndim == 2 and y_prob.shape[1] > 2:
                    def auc_fn(yt, yp):
                        return roc_auc_score(yt, yp, multi_class="ovr")
                    auc_prob = y_prob
                else:
                    def auc_fn(yt, yp):
                        return roc_auc_score(yt, yp)
                    auc_prob = y_prob[:, 1] if y_prob.ndim == 2 else y_prob

            val, lo, hi = bootstrap_ci(y_true, auc_prob, auc_fn, n_bootstrap)
            results.append(MetricResult("auc_roc", val, lo, hi, n))
        except ValueError as e:
            logger.warning(f"AUC-ROC computation failed: {e}")

    return results


def evaluate_segmentation(
    pred_masks: np.ndarray,
    gt_masks: np.ndarray,
    n_bootstrap: int = 1000,
) -> list[MetricResult]:
    results = []
    n = len(pred_masks)

    def dice_fn(gt, pred):
        dice_scores = []
        for g, p in zip(gt, pred):
            intersection = (g * p).sum()
            dice = 2 * intersection / (g.sum() + p.sum() + 1e-8)
            dice_scores.append(dice)
        return np.mean(dice_scores)

    def iou_fn(gt, pred):
        iou_scores = []
        for g, p in zip(gt, pred):
            intersection = (g * p).sum()
            union = ((g + p) > 0).sum()
            iou = intersection / (union + 1e-8)
            iou_scores.append(iou)
        return np.mean(iou_scores)

    val, lo, hi = bootstrap_ci(gt_masks, pred_masks, dice_fn, n_bootstrap)
    results.append(MetricResult("dice", val, lo, hi, n))

    val, lo, hi = bootstrap_ci(gt_masks, pred_masks, iou_fn, n_bootstrap)
    results.append(MetricResult("iou", val, lo, hi, n))

    return results

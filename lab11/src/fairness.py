from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    metrics: Dict[str, Dict[str, float]] = {}
    for g in np.unique(groups):
        mask = groups == g
        yt = y_true[mask]
        yp = y_pred[mask]

        tp = np.sum((yt == 1) & (yp == 1))
        tn = np.sum((yt == 0) & (yp == 0))
        fp = np.sum((yt == 0) & (yp == 1))
        fn = np.sum((yt == 1) & (yp == 0))

        acc = (tp + tn) / max(len(yt), 1)
        pos_rate = np.mean(yp == 1) if len(yp) else 0.0
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)

        metrics[str(g)] = {
            "count": int(np.sum(mask)),
            "accuracy": float(acc),
            "positive_rate": float(pos_rate),
            "tpr": float(tpr),
            "fpr": float(fpr),
        }
    return metrics


def compute_disparities(group_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    pos_rates = [m["positive_rate"] for m in group_metrics.values()]
    tprs = [m["tpr"] for m in group_metrics.values()]
    fprs = [m["fpr"] for m in group_metrics.values()]

    dp_diff = float(max(pos_rates) - min(pos_rates)) if pos_rates else 0.0
    tpr_diff = float(max(tprs) - min(tprs)) if tprs else 0.0
    fpr_diff = float(max(fprs) - min(fprs)) if fprs else 0.0
    eo_diff = max(tpr_diff, fpr_diff)

    return {
        "demographic_parity_diff": dp_diff,
        "tpr_diff": tpr_diff,
        "fpr_diff": fpr_diff,
        "equalized_odds_diff": eo_diff,
    }


def compute_reweighting_weights(
    y_true: np.ndarray,
    sensitive_attr: np.ndarray,
) -> np.ndarray:
    n = len(y_true)
    weights = np.ones(n, dtype=np.float64)
    unique_y, y_counts = np.unique(y_true, return_counts=True)
    unique_s, s_counts = np.unique(sensitive_attr, return_counts=True)

    p_y = {y: c / n for y, c in zip(unique_y, y_counts)}
    p_s = {s: c / n for s, c in zip(unique_s, s_counts)}

    for y in unique_y:
        for s in unique_s:
            mask = (y_true == y) & (sensitive_attr == s)
            count = int(np.sum(mask))
            if count > 0:
                p_ys = count / n
                weights[mask] = (p_y[y] * p_s[s]) / p_ys
    return weights
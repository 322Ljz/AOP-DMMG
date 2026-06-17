"""Binary classification metrics used by training and testing."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, matthews_corrcoef, precision_score, roc_auc_score


def compute_binary_metrics(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ACC, SN, SP, MCC, AUC and Precision for binary labels."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_prob_arr = np.nan_to_num(y_prob_arr, nan=0.5, posinf=1.0, neginf=0.0)
    y_prob_arr = np.clip(y_prob_arr, 0.0, 1.0)
    y_pred_arr = (y_prob_arr >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    sn = float(tp / (tp + fn)) if (tp + fn) else 0.0
    sp = float(tn / (tn + fp)) if (tn + fp) else 0.0

    if len(np.unique(y_true_arr)) == 2:
        auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    else:
        auc = float("nan")

    return {
        "ACC": float(accuracy_score(y_true_arr, y_pred_arr)),
        "SN": sn,
        "SP": sp,
        "MCC": float(matthews_corrcoef(y_true_arr, y_pred_arr)),
        "AUC": auc,
        "Precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
    }


def metric_to_score(metrics: Dict[str, float], key: str = "MCC") -> float:
    """Return a sortable metric value, treating nan as the lowest value."""
    value = float(metrics.get(key, float("nan")))
    if np.isnan(value):
        return -1e9
    return value


def format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics for compact logs."""
    parts = []
    for key in ["ACC", "SN", "SP", "MCC", "AUC", "Precision"]:
        value = float(metrics[key])
        parts.append(f"{key}={'nan' if np.isnan(value) else f'{value:.4f}'}")
    return " ".join(parts)

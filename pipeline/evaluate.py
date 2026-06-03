import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_curve, roc_auc_score,
    confusion_matrix, fbeta_score, classification_report
)
from typing import Tuple, Dict


def cost_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fn_cost: float = 500.0,
    fp_cost: float = 25.0,
) -> Dict:
    """Dollar-weighted confusion matrix.

    Args:
        fn_cost: Cost of a missed fraud (false negative). Default $500.
        fp_cost: Cost of a blocked legitimate transaction (false positive). Default $25.

    Returns:
        Dict with counts, per-category costs, catch rate, and false positive rate.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'fn_cost': fn_cost,
        'fp_cost': fp_cost,
        'total_fn_loss':   fn * fn_cost,
        'total_fp_cost':   fp * fp_cost,
        'total_cost':      fn * fn_cost + fp * fp_cost,
        'catch_rate':      tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        'false_positive_rate': fp / (fp + tn) if (fp + tn) > 0 else 0.0,
    }


def threshold_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = 500.0,
    fp_cost: float = 25.0,
) -> pd.DataFrame:
    """Compute precision, recall, F-beta (β=0.5), and cost at each threshold.

    Returns DataFrame sorted by threshold ascending.
    """
    rows = []
    for t in np.arange(0.05, 0.96, 0.05):
        y_pred = (y_prob >= t).astype(int)
        if y_pred.sum() == 0:
            continue
        cm = cost_matrix(y_true, y_pred, fn_cost, fp_cost)
        fb = fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)
        denom = cm['tp'] + cm['fp']
        rows.append({
            'threshold':          round(float(t), 2),
            'precision':          cm['tp'] / denom if denom > 0 else 0.0,
            'recall':             cm['catch_rate'],
            'fbeta_0.5':          fb,
            'false_positive_rate': cm['false_positive_rate'],
            'total_cost':         cm['total_cost'],
        })
    return pd.DataFrame(rows)


def pr_curve_data(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (precision, recall, thresholds) arrays for PR curve plotting."""
    return precision_recall_curve(y_true, y_prob)


def summary_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.3,
) -> str:
    """Return a formatted classification report at the given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    roc = roc_auc_score(y_true, y_prob)
    fb = fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)
    report = classification_report(y_true, y_pred, target_names=['Legit', 'Fraud'])
    return (
        f"ROC-AUC: {roc:.4f}  |  F-beta(β=0.5): {fb:.4f}  |  Threshold: {threshold}\n\n"
        f"{report}"
    )

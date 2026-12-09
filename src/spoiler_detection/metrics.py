from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute binary classification metrics (supports unweighted and IPW-weighted)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    w = np.ones(len(y_true), dtype=float) if weights is None else np.asarray(weights, dtype=float)

    tp = float(w[(y_true == 1) & (y_pred == 1)].sum())
    fp = float(w[(y_true == 0) & (y_pred == 1)].sum())
    fn = float(w[(y_true == 1) & (y_pred == 0)].sum())
    tn = float(w[(y_true == 0) & (y_pred == 0)].sum())
    total = tp + fp + fn + tn

    acc = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    f2 = (5.0 * precision * recall / (4.0 * precision + recall)) if (4.0 * precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    p_yes = ((tp + fp) / total) * ((tp + fn) / total) if total > 0 else 0.0
    p_no = ((tn + fn) / total) * ((tn + fp) / total) if total > 0 else 0.0
    p_exp = p_yes + p_no
    kappa = (acc - p_exp) / (1.0 - p_exp) if (1.0 - p_exp) > 1e-12 else 0.0

    pr_auc = float("nan")
    roc_auc = float("nan")
    if y_prob is not None and len(np.unique(y_true)) == 2:
        y_prob_arr = np.asarray(y_prob, dtype=float)
        pr_auc = float(average_precision_score(y_true, y_prob_arr, sample_weight=weights))
        roc_auc = float(roc_auc_score(y_true, y_prob_arr, sample_weight=weights))

    return {
        "n_eff": total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": acc,
        "kappa": kappa,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "fpr": fpr,
        "fnr": fnr,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 1.0,
    min_th: float = 0.05,
    max_th: float = 0.95,
) -> tuple[float, float]:
    """Find probability threshold on validation set maximizing F-beta score."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    in_range = y_prob[(y_prob >= min_th) & (y_prob <= max_th)]
    candidates = np.unique(np.concatenate([np.linspace(min_th, max_th, 141), in_range]))
    best_th = 0.5
    best_score = -1.0
    b2 = beta * beta
    for th in candidates:
        y_pred = (y_prob >= th).astype(int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        denom = (1.0 + b2) * tp + b2 * fn + fp
        score = ((1.0 + b2) * tp / denom) if denom > 0 else 0.0
        if score > best_score:
            best_score = score
            best_th = float(th)
    return best_th, float(best_score)


def find_low_fnr_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.90,
) -> float:
    """Return highest threshold achieving recall >= target_recall (minimizing FPR)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    pos_probs = np.sort(y_prob[y_true == 1])
    if len(pos_probs) == 0:
        return 0.5
    # Index so that fraction >= threshold is at least target_recall
    max_fn = int(np.floor((1.0 - target_recall) * len(pos_probs)))
    return float(pos_probs[min(max_fn, len(pos_probs) - 1)])

"""Evaluation metrics for in-domain (Kvasir-11) and external (SEE-AI-7, CV2024-8) WCE.

Implemented in pure NumPy so every metric is exact, fast, and testable without
scikit-learn or PyTorch dependencies.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    """Return (num_classes, num_classes) confusion matrix where rows=true, cols=pred."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def multiclass_mcc_from_cm(cm: np.ndarray) -> float:
    """Exact multiclass Matthews Correlation Coefficient (Gorodkin R_K)."""
    cm = cm.astype(np.float64)
    t_sum = cm.sum(axis=1)  # true counts per class
    p_sum = cm.sum(axis=0)  # predicted counts per class
    n = cm.sum()
    c = np.trace(cm)
    if n == 0:
        return 0.0
    num = c * n - np.dot(t_sum, p_sum)
    denom_sq = (n ** 2 - np.dot(p_sum, p_sum)) * (n ** 2 - np.dot(t_sum, t_sum))
    if denom_sq <= 0.0:
        return 0.0
    return float(num / np.sqrt(denom_sq))


def binary_roc_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Exact rank-based ROC AUC handling ties via average ranks."""
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true_bin.sum())
    n_neg = len(y_true_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    # Rank scores (1-indexed, average rank for ties)
    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = ranks[y_true_bin == 1].sum()
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
    rare_class_names: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Compute macro-F1, balanced accuracy, multiclass MCC, mAUROC, and per-class recall."""
    num_classes = len(class_names)
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(probs, axis=1)

    cm = compute_confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_pos = cm.sum(axis=0).astype(np.float64)

    present_mask = support > 0
    recalls = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precisions = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    f1s = np.divide(
        2.0 * precisions * recalls,
        precisions + recalls,
        out=np.zeros_like(tp),
        where=(precisions + recalls) > 0,
    )

    macro_f1 = float(f1s[present_mask].mean()) if present_mask.any() else 0.0
    balanced_acc = float(recalls[present_mask].mean()) if present_mask.any() else 0.0
    mcc = multiclass_mcc_from_cm(cm)
    accuracy = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0

    # Mean One-vs-Rest AUROC across present classes
    aucs: List[float] = []
    for c in range(num_classes):
        auc_c = binary_roc_auc((y_true == c).astype(np.int64), probs[:, c])
        if auc_c is not None:
            aucs.append(auc_c)
    mauroc = float(np.mean(aucs)) if aucs else 0.0

    per_class_recall = {
        class_names[c]: float(recalls[c]) for c in range(num_classes)
    }
    per_class_f1 = {class_names[c]: float(f1s[c]) for c in range(num_classes)}
    per_class_support = {class_names[c]: int(support[c]) for c in range(num_classes)}
    # Classes with zero test frames are EXCLUDED from macro-F1 / balanced accuracy, so two
    # results with different missing classes are averages over different class sets.
    classes_without_support = [class_names[c] for c in range(num_classes) if support[c] == 0]

    rare_recall_mean = None
    if rare_class_names:
        rare_vals = [
            per_class_recall[name]
            for name in rare_class_names
            if name in per_class_recall and support[class_names.index(name)] > 0
        ]
        if rare_vals:
            rare_recall_mean = float(np.mean(rare_vals))

    return {
        "macro_f1": macro_f1,
        "balanced_acc": balanced_acc,
        "mcc": mcc,
        "mauroc": mauroc,
        "accuracy": accuracy,
        "rare_recall_mean": rare_recall_mean,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "per_class_support": per_class_support,
        "classes_without_support": classes_without_support,
        "num_classes_evaluated": int(present_mask.sum()),
        "confusion_matrix": cm.tolist(),
        "num_samples": int(len(y_true)),
    }


def compute_robustness_retention(external_score: float, in_domain_score: float) -> float:
    """Compute robustness retention ratio = external_score / in_domain_score."""
    if abs(in_domain_score) < 1e-8:
        return 0.0
    return float(external_score / in_domain_score)

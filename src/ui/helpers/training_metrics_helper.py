from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    top_k_accuracy_score,
)


def compute_classification_metrics(
    y_true,
    y_pred,
    y_proba=None,
    labels=None,
) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if labels is None:
        labels = list(np.unique(np.concatenate([y_true, y_pred])))

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    report = classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = (cm.astype(float) / row_sums).round(4)

    topk: dict[str, float | None] = {}
    if y_proba is not None:
        for k in (1, 3, 5):
            try:
                topk[f"top{k}_accuracy"] = float(
                    top_k_accuracy_score(y_true, y_proba, k=k, labels=labels)
                )
            except Exception:
                topk[f"top{k}_accuracy"] = None
    else:
        topk = {"top1_accuracy": None, "top3_accuracy": None, "top5_accuracy": None}

    return {
        "accuracy": acc,
        "precision_macro": prec,
        "recall_macro": rec,
        "f1_macro": f1,
        **topk,
        "report": report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_norm": cm_norm.tolist(),
        "labels": labels,
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_name: str = "",
) -> dict:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))

    dynamic_range = float(y_true.max() - y_true.min())
    rmse_pct = float(rmse / dynamic_range * 100) if dynamic_range > 0 else float("nan")

    return {
        "mae": mae,
        "rmse": rmse,
        "rmse_pct": rmse_pct,
        "r2": r2,
        "target": target_name,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
    }


def compute_all_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    reg_targets: list[str],
) -> list[dict]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.ndim == 1 or y_true.shape[1] == 1:
        return [compute_regression_metrics(y_true.ravel(), y_pred.ravel(), reg_targets[0])]

    return [
        compute_regression_metrics(y_true[:, i], y_pred[:, i], reg_targets[i])
        for i in range(y_true.shape[1])
    ]

"""
Purpose: Unified evaluation utilities for supervised Raman
         mineral classification models.

Implements:
1. Global metrics (Accuracy / Precision / Recall / F1)
2. Per-class metrics (detailed classification report)
3. Top-K accuracy (optional, if probabilities available)
4. Confusion matrices (raw + normalized)
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)


def evaluate_model(
    y_true,
    y_pred,
    y_proba=None,
    labels=None,
    title="Raman AI — Évaluation du modèle",
    show_confusion=True,
    verbose=True,
):
    """
    Evaluate classification performance on Raman mineral spectra.

    Parameters
    ----------
    y_true : array-like
        Ground-truth mineral labels.
    y_pred : array-like
        Model-predicted labels.
    y_proba : array-like, optional
        Predicted class probability matrix (N × C).
    labels : list of str, optional
        Complete list of class names (ensures consistent ordering).
    title : str
        Title for confusion matrix plots.
    show_confusion : bool
        Display raw & normalized confusion matrices (only if verbose=True).
    verbose : bool
        If False: no prints, no plots.

    Returns
    -------
    metrics : dict
        Dictionary containing global evaluation metrics.
    """

    # Convert to numpy arrays (safe)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # If labels not provided, infer from y_true/y_pred
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))

    # ------------------------------------------------------------------
    # ✅ 1. Global metrics
    # ------------------------------------------------------------------
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    if verbose:
        print("=========== MÉTRIQUES GLOBALES ===========")
        print(f"Accuracy          : {acc:.4f}")
        print(f"Précision (macro) : {prec:.4f}")
        print(f"Rappel (macro)    : {rec:.4f}")
        print(f"F1-score (macro)  : {f1:.4f}")

        # ------------------------------------------------------------------
        # ✅ 2. Per-class classification report
        # ------------------------------------------------------------------
        print("\n=========== RAPPORT PAR CLASSE ===========")
        print(classification_report(y_true, y_pred, zero_division=0))

    # ------------------------------------------------------------------
    # ✅ 3. Top-K accuracy (si probabilités disponibles)
    # ------------------------------------------------------------------
    topk_metrics = {}
    if y_proba is not None:
        # on calcule toujours (utile pour pipelines), mais on n'affiche que si verbose
        for k in (1, 3, 5):
            try:
                topk = top_k_accuracy_score(y_true, y_proba, k=k, labels=labels)
                topk_metrics[f"top{k}_accuracy"] = float(topk)
            except Exception:
                topk_metrics[f"top{k}_accuracy"] = None

        if verbose:
            print("\n=========== TOP-K ACCURACY ===========")
            for k in (1, 3, 5):
                val = topk_metrics.get(f"top{k}_accuracy", None)
                if val is None:
                    print(f"⚠ Impossible de calculer Top-{k} — dimensions/labels invalides.")
                else:
                    print(f"Top-{k} accuracy : {val:.4f}")

    # ------------------------------------------------------------------
    # ✅ 4. Confusion matrices (plots only if verbose=True)
    # ------------------------------------------------------------------
    if show_confusion and verbose:
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        # Avoid division by zero in normalization
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm = cm.astype(float) / row_sums

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        sns.heatmap(
            cm,
            annot=False,
            cmap="viridis",
            xticklabels=labels,
            yticklabels=labels,
            ax=axes[0],
        )
        axes[0].set_title(f"{title}\nMatrice de confusion (brute)")
        axes[0].set_xlabel("Prédit")
        axes[0].set_ylabel("Vrai")

        sns.heatmap(
            cm_norm,
            annot=False,
            cmap="magma",
            xticklabels=labels,
            yticklabels=labels,
            ax=axes[1],
        )
        axes[1].set_title(f"{title}\nMatrice de confusion (normalisée)")
        axes[1].set_xlabel("Prédit")
        axes[1].set_ylabel("Vrai")

        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # ✅ 5. Return dictionary (usable in pipelines)
    # ------------------------------------------------------------------
    metrics = {
        "accuracy": float(acc),
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
    }
    metrics.update(topk_metrics)

    return metrics

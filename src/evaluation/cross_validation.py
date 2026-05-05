from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedKFold


# ======================================================================
# 📦 Container for cross-validation results
# ======================================================================
@dataclass
class CVResult:
    """
    Stores all outputs from cross-validation.

    Attributes
    ----------
    fold_metrics : list of dict
        Metrics computed for each fold independently.
    y_true : np.ndarray
        Concatenated true labels from all validation folds.
    y_pred : np.ndarray
        Concatenated predictions from all validation folds.
    y_proba : np.ndarray or None
        Concatenated probability predictions (if available).
    labels : np.ndarray
        Ordered list of class labels.
    mean_metrics : dict
        Mean value of each scalar metric across folds.
    std_metrics : dict
        Standard deviation of each scalar metric across folds.
    """

    fold_metrics: list[dict[str, Any]]
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray | None
    labels: np.ndarray
    mean_metrics: dict[str, float]
    std_metrics: dict[str, float]


# ======================================================================
# 🔁 Stratified K-Fold Cross-Validation
# ======================================================================
def cross_validate_model(
    X: np.ndarray,
    y: np.ndarray,
    model_builder: Callable[[], Any],
    evaluate_fn: Callable[..., dict[str, Any]],
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
    use_proba: bool = True,
    labels: np.ndarray | None = None,
    verbose: bool = False,
) -> CVResult:
    """
    Perform stratified K-fold cross-validation for classification models.

    This function assumes the model implements:
        - model.train(X_train, y_train)
        - model.predict(X_val)
        - model.predict_proba(X_val)  (optional)

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (N_samples × N_features).
    y : np.ndarray
        Target labels (N_samples).
    model_builder : Callable
        Function returning a fresh model instance.
        Important: ensures each fold starts from scratch.
    evaluate_fn : Callable
        Evaluation function returning a dictionary of metrics.
    n_splits : int
        Number of folds.
    shuffle : bool
        Shuffle before splitting.
    random_state : int
        Random seed for reproducibility.
    use_proba : bool
        If True, uses predict_proba for evaluation.
    labels : np.ndarray or None
        Ordered class labels. If None, inferred from y.
    verbose : bool
        If True, prints fold-level metrics.

    Returns
    -------
    CVResult
        Structured container with all CV outputs.
    """

    # -------------------------------------------------------------
    # 1️⃣ Ensure label ordering is fixed
    # -------------------------------------------------------------
    if labels is None:
        labels = np.unique(y)

    # -------------------------------------------------------------
    # 2️⃣ Create Stratified K-Fold splitter
    #     -> preserves class proportions in each fold
    # -------------------------------------------------------------
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )

    fold_metrics: list[dict[str, Any]] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_proba: list[np.ndarray] = []

    # -------------------------------------------------------------
    # 3️⃣ Loop over folds
    # -------------------------------------------------------------
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):

        # Split into training and validation subsets
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Build a NEW model for this fold
        model = model_builder()

        # Train model (silent if supported)
        try:
            model.train(X_train, y_train, verbose=False)
        except TypeError:
            model.train(X_train, y_train)

        # Predict on validation fold
        y_pred = model.predict(X_val)

        # Optionally compute probabilities
        y_proba = None
        if use_proba:
            if not hasattr(model, "predict_proba"):
                raise AttributeError("use_proba=True but model has no predict_proba method.")
            y_proba = model.predict_proba(X_val)

        # ---------------------------------------------------------
        # Evaluate fold performance (forced silent)
        # ---------------------------------------------------------
        metrics = evaluate_fn(
            y_true=y_val,
            y_pred=y_pred,
            y_proba=y_proba if use_proba else None,
            labels=labels,
            show_confusion=False,
            verbose=False,
        )

        fold_metrics.append(metrics)
        all_true.append(y_val)
        all_pred.append(y_pred)

        if use_proba and y_proba is not None:
            all_proba.append(y_proba)

        if verbose:
            acc = metrics.get("accuracy", None)
            if acc is not None:
                print(f"[Fold {fold_idx}/{n_splits}] accuracy = {acc:.4f}")

    # -------------------------------------------------------------
    # 4️⃣ Concatenate validation predictions from all folds
    #     -> gives out-of-fold predictions for full dataset
    # -------------------------------------------------------------
    y_true_concat = np.concatenate(all_true, axis=0)
    y_pred_concat = np.concatenate(all_pred, axis=0)
    y_proba_concat = np.concatenate(all_proba, axis=0) if (use_proba and all_proba) else None

    # -------------------------------------------------------------
    # 5️⃣ Aggregate scalar metrics (mean ± std)
    # -------------------------------------------------------------
    scalar_keys = [
        k
        for k, v in fold_metrics[0].items()
        if isinstance(v, (int, float, np.floating, np.integer))
    ]

    mean_metrics = {}
    std_metrics = {}

    for k in scalar_keys:
        vals = np.array([fm[k] for fm in fold_metrics], dtype=float)
        mean_metrics[k] = float(np.mean(vals))
        std_metrics[k] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    # -------------------------------------------------------------
    # 6️⃣ Return structured results
    # -------------------------------------------------------------
    return CVResult(
        fold_metrics=fold_metrics,
        y_true=y_true_concat,
        y_pred=y_pred_concat,
        y_proba=y_proba_concat,
        labels=labels,
        mean_metrics=mean_metrics,
        std_metrics=std_metrics,
    )

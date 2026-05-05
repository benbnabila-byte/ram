"""Quantification evaluation metrics and plotting."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_quantification(
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    *,
    substance: str = "",
    show_plots: bool = True,
    verbose: bool = True,
) -> dict[str, float]:
    """Evaluate quantification model on test set.

    Parameters
    ----------
    y_true_test : np.ndarray
        True concentrations
    y_pred_test : np.ndarray
        Predicted concentrations
    substance : str
        Substance name for plot titles
    show_plots : bool
        Whether to display plots

    Returns
    -------
    dict[str, float]
        Dictionary with 'mae', 'rmse', 'rmse_pct' and 'r2' metrics
    """
    y_true_test = np.asarray(y_true_test, dtype=float)
    y_pred_test = np.asarray(y_pred_test, dtype=float)

    mae = float(mean_absolute_error(y_true_test, y_pred_test))
    rmse = float(np.sqrt(mean_squared_error(y_true_test, y_pred_test)))
    r2 = float(r2_score(y_true_test, y_pred_test))

    # RMSE en % de la plage dynamique (max - min)
    dynamic_range = float(y_true_test.max() - y_true_test.min())
    rmse_pct = float(rmse / dynamic_range * 100) if dynamic_range > 0 else float("nan")
    if verbose:  # ← wrapper le bloc print
        print("\n--- Métriques (Test Set) ---")
        print(f"RMSE : {rmse_pct:.2f}%  ({rmse:.4f} g/L)")
        print(f"MAE  : {mae:.4f} g/L")
        print(f"R²   : {r2:.4f}")

    if show_plots:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Parity plot
        ax = axes[0]
        ax.scatter(
            y_true_test,
            y_pred_test,
            alpha=0.7,
            s=60,
            color="#2E86AB",
            edgecolors="white",
            linewidth=0.5,
        )
        mn, mx = float(y_true_test.min()), float(y_true_test.max())
        margin = (mx - mn) * 0.05
        ax.plot(
            [mn - margin, mx + margin],
            [mn - margin, mx + margin],
            "k--",
            alpha=0.5,
            linewidth=1.5,
            label="Identité",
        )
        ax.set_xlabel("Concentration vraie (g/L)", fontsize=12)
        ax.set_ylabel("Concentration prédite (g/L)", fontsize=12)
        ax.set_title(
            f"{substance} — Parity Plot\nR² = {r2:.3f} | RMSE = {rmse_pct:.2f}%",
            fontsize=13,
            fontweight="bold",
        )
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        # Résidus en %
        ax = axes[1]
        residuals_pct = (y_pred_test - y_true_test) / dynamic_range * 100
        mae_pct = mae / dynamic_range * 100

        ax.scatter(
            y_true_test,
            residuals_pct,
            alpha=0.7,
            s=60,
            color="#A23B72",
            edgecolors="white",
            linewidth=0.5,
        )
        ax.axhline(0, color="k", linestyle="--", alpha=0.5, linewidth=1.5, label="Zéro")
        ax.axhline(
            mae_pct,
            color="r",
            linestyle=":",
            alpha=0.5,
            linewidth=1.5,
            label=f"±MAE ({mae_pct:.2f}%)",
        )
        ax.axhline(-mae_pct, color="r", linestyle=":", alpha=0.5, linewidth=1.5)
        ax.set_xlabel("Concentration vraie (g/L)", fontsize=12)
        ax.set_ylabel("Résidu (prédit - vrai) [%]", fontsize=12)
        ax.set_title(
            f"{substance} — Résidus\nRMSE = {rmse_pct:.2f}%",
            fontsize=13,
            fontweight="bold",
        )
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    return {"mae": mae, "rmse": rmse, "rmse_pct": rmse_pct, "r2": r2}

import numpy as np
import pandas as pd


def build_peak_feature_matrix(
    df: pd.DataFrame,
    k_peaks: int = 10,
    use_raw: bool = True,
    use_normalized: bool = True,
    use_log_ratios: bool = True,
    use_x_stretch_features: bool = True,
    eps: float = 1e-12,
    label_col: str = "name",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Build a fixed feature matrix from top-amplitude peaks (p1..pK).

    Uses area and amplitude + robust x-axis stretch features computed from peak centers,
    WITHOUT assuming p1..pK correspond to the same physical peaks across samples.

    Feature families (if enabled):
    - Raw:          p{i}_area, p{i}_amplitude
    - Normalized:   p{i}_area / sum(area),  p{i}_amplitude / sum(amplitude)
    - Log-ratios:   log((p{i}_area+eps)/(p1_area+eps)), log((p{i}_amp+eps)/(p1_amp+eps))
    - X-stretch (from centers sorted by value):
        * center_sorted_i
        * center_rel_i = (center_sorted_i - min) / (max - min + eps)
        * dx_i = center_sorted_{i+1} - center_sorted_i
        * dx_norm_i = dx_i / (sum(dx) + eps)

    Parameters
    ----------
    df : pd.DataFrame
        Must contain at least:
        - label_col (default 'sample_id')
        - p1_area ... pK_area
        - p1_amplitude ... pK_amplitude
        If use_x_stretch_features:
        - p1_center ... pK_center   (or adjust names below if yours differ)
    k_peaks : int
        Number of peaks included (default 10).
    use_raw, use_normalized, use_log_ratios, use_x_stretch_features : bool
        Toggle which feature families to include.
    eps : float
        Small constant to avoid division by zero / log(0).
    label_col : str
        Column used as labels.

    Returns
    -------
    X : np.ndarray
        Feature matrix of shape (N, n_features).
    y : np.ndarray
        Labels of shape (N,).
    feature_names : list[str]
        Names of features in X, in the exact order.
    """
    # ---------
    # Labels
    # ---------
    if label_col not in df.columns:
        raise KeyError(f"label_col='{label_col}' not found in df. Available: {list(df.columns)}")
    y = df[label_col].to_numpy()

    # -------------------
    # Collect peak columns
    # -------------------
    area_cols = [f"p{i}_area" for i in range(1, k_peaks + 1)]
    amp_cols = [f"p{i}_amplitude" for i in range(1, k_peaks + 1)]

    missing = [c for c in (area_cols + amp_cols) if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    areas = df[area_cols].to_numpy(dtype=float)
    amps = df[amp_cols].to_numpy(dtype=float)

    # Guard against negatives (shouldn't happen, but keeps math stable)
    areas = np.maximum(areas, 0.0)
    amps = np.maximum(amps, 0.0)

    X_blocks: list[np.ndarray] = []
    feature_names: list[str] = []

    # -----------
    # Raw features
    # -----------
    if use_raw:
        X_blocks += [areas, amps]
        feature_names += area_cols + amp_cols

    # -----------------
    # Normalized features
    # -----------------
    if use_normalized:
        areas_norm = areas / (areas.sum(axis=1, keepdims=True) + eps)
        amps_norm = amps / (amps.sum(axis=1, keepdims=True) + eps)

        X_blocks += [areas_norm, amps_norm]
        feature_names += [f"{c}_norm" for c in area_cols] + [f"{c}_norm" for c in amp_cols]

    # ----------------
    # Log-ratio features
    # ----------------
    if use_log_ratios:
        area_ref = areas[:, [0]]  # p1
        amp_ref = amps[:, [0]]  # p1

        log_area_ratio = np.log((areas + eps) / (area_ref + eps))
        log_amp_ratio = np.log((amps + eps) / (amp_ref + eps))

        X_blocks += [log_area_ratio, log_amp_ratio]
        feature_names += [f"log_{c}_over_p1" for c in area_cols] + [
            f"log_{c}_over_p1" for c in amp_cols
        ]

    # --------------------------
    # X-stretch / x-axis features
    # --------------------------
    if use_x_stretch_features:
        # NOTE: adapt here if your center columns are named differently (e.g. p{i}_center_cm-1)
        center_cols = [f"p{i}_center" for i in range(1, k_peaks + 1)]
        missing_c = [c for c in center_cols if c not in df.columns]
        if missing_c:
            raise KeyError(
                f"Missing center columns needed for x-stretch features: {missing_c}. "
                f"If your columns are named differently (e.g. p1_center_cm-1), update center_cols."
            )

        centers = df[center_cols].to_numpy(dtype=float)  # (N, K)

        # Sort centers within each sample: (N, K)
        centers_sorted = np.sort(centers, axis=1)

        # Relative centers in [0,1] using min/max of the selected peaks
        cmin = centers_sorted[:, [0]]
        cmax = centers_sorted[:, [-1]]
        centers_rel = (centers_sorted - cmin) / (cmax - cmin + eps)

        # Neighbor gaps: (N, K-1)
        dx = centers_sorted[:, 1:] - centers_sorted[:, :-1]
        dx_sum = dx.sum(axis=1, keepdims=True)
        dx_norm = dx / (dx_sum + eps)

        X_blocks += [centers_sorted, centers_rel, dx, dx_norm]
        feature_names += (
            [f"center_sorted_{i}" for i in range(1, k_peaks + 1)]
            + [f"center_rel_{i}" for i in range(1, k_peaks + 1)]
            + [f"dx_{i}" for i in range(1, k_peaks)]
            + [f"dx_norm_{i}" for i in range(1, k_peaks)]
        )

    X = np.hstack(X_blocks) if X_blocks else np.empty((len(df), 0), dtype=float)
    return X, y, feature_names

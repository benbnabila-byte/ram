"""
peak_features.py — Peak picking + Gaussian fitting + feature extraction for Raman spectra.

Design goals
------------
- Operate on physically meaningful x-axis (wavenumber, cm^-1).
- Use derivatives (dI/dx, d²I/dx²) to propose peak candidates.
- Fit peaks locally with Gaussian + optional baseline (constant or linear).
- Provide peak-level and spectrum-level features:
    * long format: one row per fitted peak
    * wide format: fixed-length top-K vector per spectrum (for ML)
    * aggregate metrics: robust summary stats per spectrum

Dependencies
-----------
numpy, scipy.signal, scipy.optimize
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks


def _as_1d_float(a) -> np.ndarray:
    return np.asarray(a, dtype=float).ravel()


def _finite_xy(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = _as_1d_float(x)
    y = _as_1d_float(y)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if x.size >= 2:
        order = np.argsort(x)
        x = x[order]
        y = y[order]
    # enforce unique x (required by some fitting edge cases)
    if x.size >= 2:
        dx = np.diff(x)
        if np.any(dx == 0):
            # keep first occurrence of duplicates
            _, idx = np.unique(x, return_index=True)
            idx = np.sort(idx)
            x = x[idx]
            y = y[idx]
    return x, y


def gaussian(x: np.ndarray, a: float, mu: float, sigma: float) -> np.ndarray:
    sigma = max(float(sigma), 1e-12)
    return a * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def gaussian_with_baseline(
    x: np.ndarray, a: float, mu: float, sigma: float, b0: float
) -> np.ndarray:
    return gaussian(x, a, mu, sigma) + b0


def gaussian_with_linear_baseline(
    x: np.ndarray, a: float, mu: float, sigma: float, b0: float, b1: float
) -> np.ndarray:
    return gaussian(x, a, mu, sigma) + (b0 + b1 * (x - mu))


@dataclass
class PeakCandidate:
    mu_est: float
    score: float  # larger = more likely (e.g., peak height in -d2)
    idx: int  # index on x grid


@dataclass
class PeakFitResult:
    mu: float
    amplitude: float
    sigma: float
    fwhm: float
    area: float
    baseline_b0: float
    baseline_b1: float
    r2: float
    rmse: float
    aic: float
    bic: float
    n_points: int
    success: bool
    message: str = ""

    @property
    def qc_score(self) -> float:
        """
        Composite score used for ranking/merging:
        prioritize fit quality (r2), then parsimony (AIC), then signal strength (area).
        """
        if not self.success or not np.isfinite(self.r2):
            return -np.inf
        # normalize AIC influence to avoid dominating; also avoid inf
        aic_term = 0.0 if (not np.isfinite(self.aic)) else (-1e-4 * self.aic)
        area_term = 0.0 if (not np.isfinite(self.area)) else (1e-6 * self.area)
        return float(self.r2) + aic_term + area_term


def pick_peaks_from_second_derivative(
    x: np.ndarray,
    y_preprocessed: np.ndarray,
    y_second_derivative: np.ndarray,
    *,
    prominence: float | None = None,
    distance_cm1: float = 5.0,
    max_peaks: int | None = 80,
    refine_to_local_max: bool = True,
    refine_window_cm1: float = 6.0,
) -> list[PeakCandidate]:
    """
    Use peaks in -d²I/dx² as candidates (maxima of curvature), then optionally refine
    to the nearest local maximum in y_preprocessed.
    """
    x, y = _finite_xy(x, y_preprocessed)
    _, d2 = _finite_xy(x, y_second_derivative)

    if x.size < 5:
        return []

    # Convert distance in cm-1 to samples
    dx = np.median(np.diff(x)) if x.size >= 2 else 1.0
    dist_samples = int(max(1, round(distance_cm1 / max(dx, 1e-12))))

    signal = -d2  # curvature maxima
    prominence = float(prominence) if prominence is not None else 0.0
    peaks, props = find_peaks(signal, prominence=prominence, distance=dist_samples)

    if peaks.size == 0:
        return []

    heights = signal[peaks]
    # order by descending score
    order = np.argsort(-heights)
    peaks = peaks[order]
    heights = heights[order]

    if max_peaks is not None:
        peaks = peaks[: int(max_peaks)]
        heights = heights[: int(max_peaks)]

    candidates: list[PeakCandidate] = []
    for idx, sc in zip(peaks, heights):
        mu_est = float(x[int(idx)])
        candidates.append(PeakCandidate(mu_est=mu_est, score=float(sc), idx=int(idx)))

    if not refine_to_local_max:
        return candidates

    # refine candidate centers to nearest local maximum of y within a window
    refined: list[PeakCandidate] = []
    w = float(refine_window_cm1)

    for c in candidates:
        left_np = np.searchsorted(x, c.mu_est - w, side="left")
        right_np = np.searchsorted(x, c.mu_est + w, side="right")

        # Cast numpy integers to built-in int for mypy + downstream calls
        left = int(left_np)
        right = int(right_np)

        left = max(0, left)
        right = min(int(x.size), right)

        if right - left < 3:
            refined.append(c)
            continue

        seg = y[left:right]

        # pick index of max in the segment
        local_i = int(np.argmax(seg)) + left
        refined.append(
            PeakCandidate(
                mu_est=float(x[local_i]),
                score=c.score,
                idx=int(local_i),
            )
        )

    # remove exact duplicates (same idx), keep best score
    refined.sort(key=lambda c: (-c.score, c.idx))

    dedup: dict[int, PeakCandidate] = {}
    for c in refined:
        if c.idx not in dedup:
            dedup[c.idx] = c

    return list(dedup.values())


def pick_peaks_simple(
    x: np.ndarray,
    y_preprocessed: np.ndarray,
    *,
    prominence: float | None = None,
    distance_cm1: float = 6.0,
    max_peaks: int | None = 200,
    y_min_frac_of_max: float = 0.02,
) -> list[PeakCandidate]:

    x, y = _finite_xy(x, y_preprocessed)
    if x.size < 5:
        return []

    dx_med = float(np.median(np.diff(x))) if x.size >= 2 else 1.0
    distance_samples = max(1, int(round(distance_cm1 / max(dx_med, 1e-12))))

    y_max = float(np.max(y))
    y_min = y_min_frac_of_max * y_max

    # Auto prominence si non fournie (même logique que derivative_zeros)
    if prominence is None or float(prominence) <= 0:
        if y.size >= 20:
            q = np.quantile(y, 0.4)
            y_low = y[y <= q]
        else:
            y_low = y
        if y_low.size >= 10:
            mad = np.median(np.abs(y_low - np.median(y_low)))
            sigma_y = 1.4826 * mad
        else:
            sigma_y = 0.0
        dyn = float(np.max(y) - np.min(y))
        prom = max(3.0 * sigma_y, 0.01 * dyn, 1e-6)
    else:
        prom = float(prominence)

    peaks, props = find_peaks(
        y,
        prominence=prom,
        distance=distance_samples,
        height=y_min,
    )

    if peaks.size == 0:
        return []

    prom_arr = props.get("prominences", np.zeros_like(peaks, dtype=float))

    candidates = [
        PeakCandidate(
            mu_est=float(x[int(p)]),
            score=float(pp),  # prominence comme score
            idx=int(p),
        )
        for p, pp in zip(peaks.tolist(), prom_arr.tolist())
    ]

    # Tri décroissant par score, comme les autres fonctions
    candidates.sort(key=lambda c: -c.score)

    if max_peaks is not None:
        candidates = candidates[: int(max_peaks)]

    return candidates


def pick_peaks_from_derivative_zeros(
    x: np.ndarray,
    y_preprocessed: np.ndarray,
    y_derivative: np.ndarray,
    y_second_derivative: np.ndarray,
    *,
    prominence: float | None = None,
    distance_cm1: float = 6.0,
    max_peaks: int | None = 200,
    require_second_derivative_negative: bool = True,
    y_min_frac_of_max: float = 0.02,
    curvature_sigma_mult: float = 2.0,
) -> list[PeakCandidate]:
    """Robust peak picking on a *resampled* grid.

    Requested criterion (your spec)
    -------------------------------
    We pick peaks as *true grid points* in y_resampled / y_preprocessed such that:
      1) dy/dx has a zero-crossing consistent with a local maximum (+ -> -),
      2) d²y/dx² < 0 at the same point (concave down),
      3) the point is a *meaningful* peak (prominence + minimum height),
         so we avoid selecting numerical zero-crossings in flat/noisy regions.

    Implementation details
    ----------------------
    - Candidate peaks are first proposed with scipy.signal.find_peaks on y_preprocessed
      (this anchors peaks to true grid maxima and greatly reduces false positives).
    - Candidates are then validated with the derivative constraints.
    - If `prominence` is None (or <= 0), we compute an automatic prominence threshold
      using robust noise estimates (MAD) on the lower-intensity portion of the spectrum.
    """
    x, y = _finite_xy(x, y_preprocessed)
    d1 = _as_1d_float(y_derivative)
    d2 = _as_1d_float(y_second_derivative)

    n = x.size
    if n < 7:
        return []
    if d1.size != n:
        d1 = d1[:n]
    if d2.size != n:
        d2 = d2[:n]

    # spacing + distance constraint in samples
    dx = np.diff(x)
    dx_med = float(np.median(dx)) if dx.size else 1.0
    if not np.isfinite(dx_med) or dx_med <= 0:
        dx_med = 1.0
    distance_samples = max(1, int(round(float(distance_cm1) / dx_med)))

    # Minimum height to ignore the flat tail
    y_max = float(np.max(y)) if y.size else 0.0
    y_min = float(y_min_frac_of_max) * y_max

    # Robust noise estimate on the lower-intensity region of y (bottom ~40%)
    if y.size >= 20:
        q = np.quantile(y, 0.4)
        y_low = y[y <= q]
    else:
        y_low = y
    if y_low.size >= 10:
        med = np.median(y_low)
        mad = np.median(np.abs(y_low - med))
        sigma_y = 1.4826 * mad
    else:
        sigma_y = 0.0

    # Auto prominence if not provided
    if prominence is None or float(prominence) <= 0:
        dyn = float(np.max(y) - np.min(y)) if y.size else 0.0
        prom = max(3.0 * sigma_y, 0.01 * dyn, 1e-6)
    else:
        prom = float(prominence)

    # Curvature magnitude threshold (on -d2) to reject near-flat zero-crossings
    if y_low.size >= 10:
        d2_low = d2[y <= (np.quantile(y, 0.4) if y.size >= 20 else np.max(y))]
        med2 = np.median(d2_low)
        mad2 = np.median(np.abs(d2_low - med2))
        sigma_d2 = 1.4826 * mad2
    else:
        sigma_d2 = 0.0
    curvature_min = float(curvature_sigma_mult) * sigma_d2  # apply to (-d2)

    # 1) propose peaks on y itself (true grid points)
    peaks, props = find_peaks(y, prominence=prom, distance=distance_samples, height=y_min)

    if peaks.size == 0:
        return []

    # map peak -> prominence (from find_peaks props)
    prom_arr = props.get("prominences", np.zeros_like(peaks, dtype=float))
    prom_map = {int(p): float(pp) for p, pp in zip(peaks, prom_arr)}

    # 2) validate derivative constraints
    candidates: list[PeakCandidate] = []
    for p in peaks.tolist():
        if p <= 0 or p >= n - 1:
            continue

        # dy/dx zero-cross (+ -> -) around p (allow small oscillations)
        left = d1[p - 1]
        right = d1[p + 1]
        zc_ok = (left > 0) and (right < 0)
        if not zc_ok:
            # fallback: look for any + then - within ±2
            a = max(0, p - 2)
            b = min(n, p + 3)
            seg = d1[a:b]
            if seg.size >= 3:
                has_pos = np.any(seg[:-1] > 0)
                has_neg = np.any(seg[1:] < 0)
                zc_ok = bool(has_pos and has_neg)
        if not zc_ok:
            continue

        # d²y/dx² < 0 at peak (concave down)
        if require_second_derivative_negative and not (d2[p] < 0):
            continue

        # curvature magnitude threshold (reject nearly-flat)
        if curvature_min > 0 and (-d2[p]) < curvature_min:
            # keep strong peaks even if curvature estimate is weak (very broad peaks)
            if y[p] < (y_min + 3 * sigma_y):
                continue

        candidates.append(
            PeakCandidate(
                mu_est=float(x[p]),
                score=float(prom_map.get(int(p), 0.0)),
                idx=int(p),
            )
        )

        if max_peaks is not None and len(candidates) >= int(max_peaks):
            break

    candidates.sort(key=lambda c: c.mu_est)
    return candidates


def _fit_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, k_params: int
) -> tuple[float, float, float, float]:
    """
    R2, RMSE, AIC, BIC
    """
    y_true = _as_1d_float(y_true)
    y_pred = _as_1d_float(y_pred)
    n = max(1, int(y_true.size))
    resid = y_true - y_pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(ss_res / n))
    # Gaussian log-likelihood under iid normal with variance = ss_res/n
    sigma2 = max(ss_res / n, 1e-12)
    ll = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1.0)
    aic = 2 * k_params - 2 * ll
    bic = np.log(n) * k_params - 2 * ll
    return float(r2), float(rmse), float(aic), float(bic)


def fit_gaussian_local(
    x: np.ndarray,
    y: np.ndarray,
    mu0: float,
    *,
    window_cm1: float = 15.0,
    baseline: str = "linear",
) -> PeakFitResult:
    x, y = _finite_xy(x, y)
    if x.size < 7:
        return PeakFitResult(
            mu=mu0,
            amplitude=0.0,
            sigma=float("nan"),
            fwhm=float("nan"),
            area=float("nan"),
            baseline_b0=0.0,
            baseline_b1=0.0,
            r2=0.0,
            rmse=float("nan"),
            aic=float("inf"),
            bic=float("inf"),
            n_points=int(x.size),
            success=False,
            message="Too few points for local fit.",
        )

    w = float(window_cm1)

    left_np = np.searchsorted(x, mu0 - w, side="left")
    right_np = np.searchsorted(x, mu0 + w, side="right")
    left = int(left_np)
    right = int(right_np)

    left = max(0, left)
    right = min(int(x.size), right)

    xx = x[left:right]
    yy = y[left:right]
    if xx.size < 7:
        return PeakFitResult(
            mu=mu0,
            amplitude=0.0,
            sigma=float("nan"),
            fwhm=float("nan"),
            area=float("nan"),
            baseline_b0=0.0,
            baseline_b1=0.0,
            r2=0.0,
            rmse=float("nan"),
            aic=float("inf"),
            bic=float("inf"),
            n_points=int(xx.size),
            success=False,
            message="Too few points in window.",
        )

    # initial guesses
    a0 = float(np.max(yy) - np.min(yy))
    mu_init = float(xx[int(np.argmax(yy))])  # mu0 near max
    sigma0 = float(max(0.5, 0.25 * w))  # loose start
    b0 = float(np.median(yy))
    b1 = 0.0

    try:
        baseline_norm = (baseline or "linear").lower().strip()

        # mypy: help it with a callable type (curve_fit itself is not well typed)
        f: Callable[..., np.ndarray]
        p0: list[float]
        bounds: tuple[list[float], list[float]]

        if baseline_norm in ("none", "off", "0"):
            f = gaussian
            p0 = [float(a0), float(mu_init), float(sigma0)]
            bounds = (
                [0.0, float(mu0 - w), 1e-3],
                [float("inf"), float(mu0 + w), float(w)],
            )
        elif baseline_norm in ("const", "constant"):
            f = gaussian_with_baseline
            p0 = [float(a0), float(mu_init), float(sigma0), float(b0)]
            bounds = (
                [0.0, float(mu0 - w), 1e-3, float("-inf")],
                [float("inf"), float(mu0 + w), float(w), float("inf")],
            )
        else:
            f = gaussian_with_linear_baseline
            p0 = [float(a0), float(mu_init), float(sigma0), float(b0), float(b1)]
            bounds = (
                [0.0, float(mu0 - w), 1e-3, float("-inf"), float("-inf")],
                [float("inf"), float(mu0 + w), float(w), float("inf"), float("inf")],
            )

        popt_any, _ = curve_fit(f, xx, yy, p0=p0, bounds=bounds, maxfev=10000)

        # Ensure popt is a 1D float array (helps mypy + downstream float casts)
        popt = cast(np.ndarray, np.asarray(popt_any, dtype=float))

        yhat = cast(np.ndarray, f(xx, *popt))
        k = int(popt.size)
        r2, rmse, aic, bic = _fit_metrics(yy, yhat, k_params=k)

        # Unpack parameters according to model
        if f is gaussian:
            a, mu, sigma = float(popt[0]), float(popt[1]), float(popt[2])
            b0_fit, b1_fit = 0.0, 0.0
        elif f is gaussian_with_baseline:
            a, mu, sigma = float(popt[0]), float(popt[1]), float(popt[2])
            b0_fit = float(popt[3])
            b1_fit = 0.0
        else:
            a, mu, sigma = float(popt[0]), float(popt[1]), float(popt[2])
            b0_fit, b1_fit = float(popt[3]), float(popt[4])

        sigma = float(max(abs(sigma), 1e-12))
        fwhm = float(2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma)
        area = float(abs(a) * sigma * np.sqrt(2.0 * np.pi))

        return PeakFitResult(
            mu=float(mu),
            amplitude=float(a),
            sigma=float(sigma),
            fwhm=float(fwhm),
            area=float(area),
            baseline_b0=float(b0_fit),
            baseline_b1=float(b1_fit),
            r2=float(r2),
            rmse=float(rmse),
            aic=float(aic),
            bic=float(bic),
            n_points=int(xx.size),
            success=True,
            message="OK",
        )
    except Exception as e:
        return PeakFitResult(
            mu=mu0,
            amplitude=0.0,
            sigma=float("nan"),
            fwhm=float("nan"),
            area=float("nan"),
            baseline_b0=0.0,
            baseline_b1=0.0,
            r2=0.0,
            rmse=float("nan"),
            aic=float("inf"),
            bic=float("inf"),
            n_points=int(xx.size),
            success=False,
            message=str(e),
        )


def _overlap_close(
    a: PeakFitResult, b: PeakFitResult, *, merge_distance_cm1: float, overlap_factor: float
) -> bool:
    d = abs(a.mu - b.mu)
    if d <= merge_distance_cm1:
        return True
    if np.isfinite(a.fwhm) and np.isfinite(b.fwhm) and a.fwhm > 0 and b.fwhm > 0:
        # consider overlap of widths
        thresh = overlap_factor * 0.5 * (a.fwhm + b.fwhm)
        return d <= thresh
    return False


def merge_peak_fits(
    peaks: list[PeakFitResult],
    *,
    merge_distance_cm1: float = 4.0,
    overlap_factor: float = 0.75,
) -> list[PeakFitResult]:
    """
    Merge duplicate/near-duplicate fitted peaks.

    Logic
    -----
    - Sort by center.
    - Walk left-to-right; if a new peak overlaps/close to previous, keep the one with higher qc_score.
    """
    if not peaks:
        return []
    peaks = [p for p in peaks if p.success]
    peaks.sort(key=lambda p: p.mu)

    merged: list[PeakFitResult] = [peaks[0]]
    for p in peaks[1:]:
        last = merged[-1]
        if _overlap_close(
            last, p, merge_distance_cm1=merge_distance_cm1, overlap_factor=overlap_factor
        ):
            # keep best by qc_score, then r2, then lower AIC, then area
            def key(q: PeakFitResult):
                return (q.qc_score, q.r2, -q.aic if np.isfinite(q.aic) else -np.inf, q.area)

            if key(p) > key(last):
                merged[-1] = p
        else:
            merged.append(p)
    return merged


def fit_peaks_locally(
    x: np.ndarray,
    y_preprocessed: np.ndarray,
    candidates: list[PeakCandidate],
    *,
    window_cm1: float = 15.0,
    baseline: str = "linear",
    min_r2: float = 0.85,
    max_rmse: float | None = None,
    merge_distance_cm1: float = 4.0,
    overlap_factor: float = 0.75,
) -> list[PeakFitResult]:
    """
    Fit Gaussian peaks locally for each candidate and apply QC + merging.
    """
    x, y = _finite_xy(x, y_preprocessed)
    results: list[PeakFitResult] = []

    # process candidates in descending candidate score (curvature strength)
    candidates_sorted = sorted(candidates, key=lambda c: (-c.score, c.mu_est))

    for c in candidates_sorted:
        r = fit_gaussian_local(x, y, c.mu_est, window_cm1=window_cm1, baseline=baseline)
        if not r.success:
            continue
        if not np.isfinite(r.r2):
            continue
        if r.r2 < min_r2:
            continue
        if (max_rmse is not None) and np.isfinite(r.rmse) and (r.rmse > max_rmse):
            continue
        results.append(r)

    # merge duplicates
    merged = merge_peak_fits(
        results, merge_distance_cm1=merge_distance_cm1, overlap_factor=overlap_factor
    )
    return merged


def rank_peaks(
    peaks: list[PeakFitResult],
    *,
    by: str = "area",
    top_k: int | None = None,
    min_separation_cm1: float | None = None,
) -> list[PeakFitResult]:
    """
    Rank peaks by a chosen metric and optionally enforce a minimum separation
    (greedy selection).
    """
    if not peaks:
        return []

    by = (by or "area").lower().strip()

    def _finite_or_neg_inf(x: float) -> float:
        return x if np.isfinite(x) else -np.inf

    def _key_amp(p: PeakFitResult) -> float:
        return _finite_or_neg_inf(p.amplitude)

    def _key_qc(p: PeakFitResult) -> float:
        return _finite_or_neg_inf(p.qc_score)

    def _key_area(p: PeakFitResult) -> float:
        return _finite_or_neg_inf(p.area)

    if by in ("amp", "amplitude", "height"):
        keyfunc = _key_amp
    elif by in ("qc", "quality", "score"):
        keyfunc = _key_qc
    else:  # area default
        keyfunc = _key_area

    ordered = sorted(peaks, key=keyfunc, reverse=True)

    if min_separation_cm1 is None or min_separation_cm1 <= 0:
        return ordered[:top_k] if top_k is not None else ordered

    selected: list[PeakFitResult] = []
    min_sep = float(min_separation_cm1)

    for p in ordered:
        if all(abs(p.mu - q.mu) >= min_sep for q in selected):
            selected.append(p)
        if top_k is not None and len(selected) >= int(top_k):
            break

    return selected


def rank_peaks_strict(
    peaks: list[PeakFitResult],
    *,
    by: str = "area",
    top_k: int | None = None,
    min_separation_cm1: float = 4.0,
    overlap_factor: float = 0.75,
) -> list[PeakFitResult]:
    """
    Rank peaks by a chosen metric and enforce a *strict* exclusion rule:
    a new peak is rejected if it is too close to any already selected peak.

    Exclusion threshold:
        threshold = max(min_separation_cm1, 0.5*(FWHM_i + FWHM_j)*overlap_factor)

    This is typically more robust than center-distance alone when peaks have
    significant width / overlap.
    """
    if not peaks:
        return []
    ordered = rank_peaks(peaks, by=by, top_k=None, min_separation_cm1=None)
    min_sep = float(min_separation_cm1 or 0.0)
    ov = float(overlap_factor or 0.0)

    selected: list[PeakFitResult] = []
    for p in ordered:
        ok = True
        for q in selected:
            thresh = min_sep
            if np.isfinite(p.fwhm) and np.isfinite(q.fwhm) and p.fwhm > 0 and q.fwhm > 0:
                thresh = max(thresh, 0.5 * (float(p.fwhm) + float(q.fwhm)) * ov)
            if abs(float(p.mu) - float(q.mu)) < thresh:
                ok = False
                break
        if ok:
            selected.append(p)
            if top_k is not None and len(selected) >= int(top_k):
                break
    return selected


def main_peaks_as_dicts(
    peaks: list[PeakFitResult],
    *,
    top_k: int = 10,
    rank_by: str = "area",
    min_separation_cm1: float = 4.0,
    overlap_factor: float = 0.75,
) -> list[dict[str, float]]:
    """
    Convenience helper to export the selected main peaks (top-K) as a list of dicts
    (for plotting / downstream pipelines).
    """
    selected = rank_peaks_strict(
        peaks,
        by=rank_by,
        top_k=top_k,
        min_separation_cm1=min_separation_cm1,
        overlap_factor=overlap_factor,
    )
    out: list[dict[str, float]] = []
    for i, p in enumerate(selected, start=1):
        out.append(
            {
                "rank": float(i),
                "mu": float(p.mu),
                "area": float(p.area),
                "amplitude": float(p.amplitude),
                "fwhm": float(p.fwhm),
                "sigma": float(p.sigma),
                "r2": float(p.r2),
                "rmse": float(p.rmse),
                "qc_score": float(p.qc_score),
            }
        )
    return out


def main_peak_points_as_dicts(
    candidates: list[PeakCandidate],
    x: np.ndarray,
    y_preprocessed: np.ndarray,
    *,
    top_k: int = 10,
    min_separation_cm1: float = 6.0,
) -> list[dict[str, float]]:
    """
    Return TOP-K main peak *grid points* (x[idx], y[idx]) from PeakCandidate list.
    Ranking uses candidate.score (by construction this is typically prominence).
    Distance constraint enforced on x.

    Output dict keys:
      - peak_center_cm-1
      - peak_y
      - prominence
      - idx
      - rank
    """
    x, y = _finite_xy(x, y_preprocessed)
    if not candidates or x.size == 0:
        return []

    # Trim to valid indices
    valid = [c for c in candidates if (c.idx is not None and 0 <= int(c.idx) < x.size)]
    if not valid:
        return []

    # Sort descending by score/prominence
    valid.sort(key=lambda c: float(c.score), reverse=True)

    selected: list[PeakCandidate] = []
    for c in valid:
        if all(
            abs(float(x[int(c.idx)]) - float(x[int(s.idx)])) >= float(min_separation_cm1)
            for s in selected
        ):
            selected.append(c)
        if len(selected) >= int(top_k):
            break

    out: list[dict[str, float]] = []
    for rank, c in enumerate(selected, start=1):
        idx = int(c.idx)
        out.append(
            {
                "peak_center_cm-1": float(x[idx]),
                "peak_y": float(y[idx]),
                "prominence": float(c.score),
                "idx": float(idx),
                "rank": float(rank),
            }
        )
    # sort by x for readability in plots
    out.sort(key=lambda d: d["peak_center_cm-1"])
    return out


def fixed_vector_features(
    peaks: list[PeakFitResult],
    *,
    top_k: int = 10,
    rank_by: str = "area",
    min_separation_cm1: float = 4.0,
    include: Iterable[str] = ("center", "area", "fwhm", "amplitude", "r2"),
    fill_value: float = float("nan"),
    prefix: str = "p",
) -> dict[str, float]:
    """
    Convert peaks into a fixed-length feature vector (wide format).
    """
    inc = [str(s).lower().strip() for s in include]
    top = rank_peaks_strict(peaks, by=rank_by, top_k=top_k, min_separation_cm1=min_separation_cm1)

    out: dict[str, float] = {}
    for i in range(int(top_k)):
        p = top[i] if i < len(top) else None
        for field in inc:
            col = f"{prefix}{i+1}_{field}"
            if p is None:
                out[col] = float(fill_value)
            else:
                if field in ("center", "mu", "position"):
                    out[col] = float(p.mu)
                elif field in ("area",):
                    out[col] = float(p.area)
                elif field in ("fwhm", "width"):
                    out[col] = float(p.fwhm)
                elif field in ("sigma",):
                    out[col] = float(p.sigma)
                elif field in ("amplitude", "amp", "height"):
                    out[col] = float(p.amplitude)
                elif field in ("r2",):
                    out[col] = float(p.r2)
                elif field in ("rmse",):
                    out[col] = float(p.rmse)
                elif field in ("aic",):
                    out[col] = float(p.aic)
                elif field in ("bic",):
                    out[col] = float(p.bic)
                elif field in ("qc", "qc_score", "score"):
                    out[col] = float(p.qc_score)
                else:
                    out[col] = float(fill_value)
    return out


def aggregate_features(peaks: list[PeakFitResult]) -> dict[str, float]:
    """
    Robust spectrum-level summary metrics.
    """
    if not peaks:
        return {
            "n_peaks": 0.0,
            "total_area": 0.0,
            "max_amplitude": 0.0,
            "mean_fwhm": float("nan"),
            "median_fwhm": float("nan"),
            "mean_r2": float("nan"),
        }
    areas = np.array([p.area for p in peaks if np.isfinite(p.area)], dtype=float)
    amps = np.array([p.amplitude for p in peaks if np.isfinite(p.amplitude)], dtype=float)
    fwhm = np.array([p.fwhm for p in peaks if np.isfinite(p.fwhm)], dtype=float)
    r2s = np.array([p.r2 for p in peaks if np.isfinite(p.r2)], dtype=float)

    def safe_stat(arr, fn, default=float("nan")):
        return float(fn(arr)) if arr.size else float(default)

    return {
        "n_peaks": float(len(peaks)),
        "total_area": safe_stat(areas, np.sum, 0.0),
        "max_amplitude": safe_stat(amps, np.max, 0.0),
        "mean_fwhm": safe_stat(fwhm, np.mean),
        "median_fwhm": safe_stat(fwhm, np.median),
        "mean_r2": safe_stat(r2s, np.mean),
        "median_r2": safe_stat(r2s, np.median),
    }


def features_as_dicts(peaks: list[PeakFitResult]) -> list[dict[str, float]]:
    """
    Long-format features: one dict per peak.
    """
    out = []
    for p in peaks:
        out.append(
            {
                "peak_center_cm-1": float(p.mu),
                "amplitude": float(p.amplitude),
                "sigma": float(p.sigma),
                "fwhm_cm-1": float(p.fwhm),
                "area": float(p.area),
                "baseline_b0": float(p.baseline_b0),
                "baseline_b1": float(p.baseline_b1),
                "r2": float(p.r2),
                "rmse": float(p.rmse),
                "aic": float(p.aic),
                "bic": float(p.bic),
                "n_points": float(p.n_points),
                "qc_score": float(p.qc_score),
            }
        )
    return out

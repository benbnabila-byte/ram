"""
raman_preprocess_pipeline.py — Raman AI Preprocessing Pipeline (Optech)
-----------------------------------------------------------------------
Goal
----
Provide a single, reliable pipeline that guarantees *consistent (x, y) pairs*
throughout every step, and exposes explicit outputs needed for:
- preprocessing (AI-ready y_preprocessed on a common x_preprocessed grid)
- derivatives (y_derivative, y_second_derivative on the *same* x_preprocessed)
- peak picking + local Gaussian fitting + feature extraction (long + wide + aggregate)

Key guarantees
--------------
1) Every stage returns sanitized (x, y): 1D float, finite, sorted by x, same length.
2) y_preprocessed / y_derivative / y_second_derivative always share the same x.
3) Feature extraction uses -d²I/dx² for candidates, then fits Gaussians on y_preprocessed.

Modules used (preprocessing/)
-----------------------------
NoiseFilter, BaselineCorrector, Calibrator, Normalizer, Resampler, QCReporter,
plus peak_features.py for peaks and features.
"""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from preprocessing.baseline_correction import BaselineCorrector
from preprocessing.calibrate import Calibrator
from preprocessing.noise_filter import NoiseFilter
from preprocessing.normalize import Normalizer
from preprocessing.peak_features import (
    aggregate_features,
    features_as_dicts,
    fit_peaks_locally,
    fixed_vector_features,
    main_peak_points_as_dicts,
    main_peaks_as_dicts,
    pick_peaks_from_derivative_zeros,
    pick_peaks_from_second_derivative,
    pick_peaks_simple,
)

# from preprocessing.qc_report import QCReporter
from preprocessing.resample import Resampler


def _as_1d_float(a: Any) -> np.ndarray:
    return np.asarray(a, dtype=float).ravel()


def _sanitize_xy(
    x: np.ndarray, y: np.ndarray, *, tag: str, warnings: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    x = _as_1d_float(x)
    y = _as_1d_float(y)

    # drop non-finite
    m = np.isfinite(x) & np.isfinite(y)
    if not np.all(m):
        warnings.append(f"[{tag}] removed {int((~m).sum())} non-finite (x,y) pairs.")
        x = x[m]
        y = y[m]

    # enforce same length (trim)
    if x.size != y.size:
        n = int(min(x.size, y.size))
        warnings.append(
            f"[{tag}] length mismatch (len(x)={x.size}, len(y)={y.size}) -> trimmed to {n}."
        )
        x = x[:n]
        y = y[:n]

    # sort by x
    if x.size >= 2:
        order = np.argsort(x)
        if not np.all(order == np.arange(x.size)):
            warnings.append(f"[{tag}] x was not sorted; sorted ascending.")
            x = x[order]
            y = y[order]

    # drop duplicate x values (keep first)
    if x.size >= 2:
        dx = np.diff(x)
        if np.any(dx == 0):
            _, idx = np.unique(x, return_index=True)
            idx = np.sort(idx)
            removed = int(x.size - idx.size)
            if removed > 0:
                warnings.append(f"[{tag}] removed {removed} duplicate x values.")
            x = x[idx]
            y = y[idx]

    return x, y


def _apply_roi(
    x: np.ndarray,
    y: np.ndarray,
    *,
    roi_min: float | None,
    roi_max: float | None,
    tag: str,
    warnings: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Crop to a region-of-interest in x (inclusive bounds) while keeping (x,y) aligned.

    If ROI keeps <5 points, we keep the original (x,y) and emit a warning.
    """
    if (roi_min is None) and (roi_max is None):
        return x, y

    lo = -np.inf if roi_min is None else float(roi_min)
    hi = np.inf if roi_max is None else float(roi_max)
    if hi < lo:
        lo, hi = hi, lo
        warnings.append(f"[{tag}] ROI bounds were reversed; swapped to min={lo:g}, max={hi:g}.")

    m = (x >= lo) & (x <= hi)
    n_after = int(m.sum())
    if n_after < 5:
        warnings.append(f"[{tag}] ROI [{lo:g}, {hi:g}] kept only {n_after} points; ROI ignored.")
        return x, y

    if n_after != x.size:
        warnings.append(
            f"[{tag}] applied ROI [{lo:g}, {hi:g}] -> kept {n_after}/{int(x.size)} points."
        )
    return x[m], y[m]


def _median_dx(x: np.ndarray) -> float:
    if x.size < 2:
        return 1.0
    dx = np.diff(x)
    dx = dx[np.isfinite(dx)]
    if dx.size == 0:
        return 1.0
    m = float(np.median(dx))
    return m if m > 0 else 1.0


def _savgol_derivatives(
    x: np.ndarray,
    y: np.ndarray,
    *,
    window: int = 15,
    polyorder: int = 3,
    compute_first: bool = True,
    compute_second: bool = True,
) -> dict[str, np.ndarray]:
    """
    Savitzky–Golay smoothing + derivatives with respect to x (physical units).

    Uses delta = median(diff(x)), so derivatives are in "per cm^-1".
    """
    x = _as_1d_float(x)
    y = _as_1d_float(y)
    n = int(y.size)

    # enforce odd window <= n
    window = int(window)
    if window < 5:
        window = 5
    if window % 2 == 0:
        window += 1
    if window > n:
        window = n if (n % 2 == 1) else max(5, n - 1)

    polyorder = int(min(max(2, polyorder), window - 2))
    delta = _median_dx(x)

    y_smooth = savgol_filter(
        y, window_length=window, polyorder=polyorder, deriv=0, delta=delta, mode="interp"
    )
    out = {"y_smooth": y_smooth}

    if compute_first:
        y_d1 = savgol_filter(
            y, window_length=window, polyorder=polyorder, deriv=1, delta=delta, mode="interp"
        )
        out["y_d1"] = y_d1
    if compute_second:
        y_d2 = savgol_filter(
            y, window_length=window, polyorder=polyorder, deriv=2, delta=delta, mode="interp"
        )
        out["y_d2"] = y_d2

    return out


def _filter_kwargs(cls, cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Filter cfg to only parameters accepted by cls.__init__.
    Prevents crashes when cfg contains 'enabled' or other meta-keys.
    """
    sig = inspect.signature(cls.__init__)
    allowed = set(sig.parameters.keys()) - {"self"}
    return {k: v for k, v in cfg.items() if k in allowed}


class RamanPreprocessPipeline:
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}

        self.preproc_enabled = cfg.get("enabled", True)

        # --- Calibration ---
        calib_cfg = cfg.get("calibration", {})
        self.calibrator = (
            Calibrator(
                calib_artifact=calib_cfg.get("calib_path", None),
                response_file=calib_cfg.get("response_path", None),
            )
            if bool(calib_cfg.get("enabled", False))
            else None
        )

        # --- Region of Interest (ROI) ---
        roi_cfg = cfg.get("roi", {})
        self.roi_enabled = bool(roi_cfg.get("enabled", False))
        self.roi_min = float(roi_cfg["min"]) if self.roi_enabled else None
        self.roi_max = float(roi_cfg["max"]) if self.roi_enabled else None

        # --- Noise ---
        noise_cfg = cfg.get("noise", {})
        self.noise_filter = (
            NoiseFilter(
                spike_sigma=noise_cfg.get("spike_sigma", 5.0),
                spike_window=noise_cfg.get("spike_window", 3),
                sg_window=noise_cfg.get("sg_window", 15),
                sg_polyorder=noise_cfg.get("sg_polyorder", 3),
                wavelet=noise_cfg.get("wavelet", None),
                wavelet_level=noise_cfg.get("wavelet_level", 2),
            )
            if bool(noise_cfg.get("enabled", True))
            else None
        )

        # --- Baseline ---
        baseline_cfg = cfg.get("baseline", {})
        self.baseline_corrector = (
            BaselineCorrector(
                method=baseline_cfg.get("method", "als"),
                lam=baseline_cfg.get("lam", 1e6),
                p=baseline_cfg.get("p", 0.001),
                niter=baseline_cfg.get("niter", 10),
            )
            if bool(baseline_cfg.get("enabled", True))
            else None
        )

        # --- Normalization ---
        normalize_cfg = cfg.get("normalize", {})
        self.normalizer = (
            Normalizer(
                method=normalize_cfg.get("method", "snv"),
            )
            if bool(normalize_cfg.get("enabled", True))
            else None
        )

        # --- Resample ---
        resample_cfg = cfg.get("resample", {})
        self.resampler = (
            Resampler(
                n_points=resample_cfg.get("n_points", None),
                step=resample_cfg.get("step", None),
                kind=resample_cfg.get("kind", "linear"),
            )
            if bool(resample_cfg.get("enabled", True))
            else None
        )

        if (
            self.resampler is not None
            and self.resampler.n_points is None
            and self.resampler.step is not None
            and self.roi_enabled
        ):
            assert self.roi_min is not None
            assert self.roi_max is not None

            lo, hi = self.roi_min, self.roi_max
            self.resampler.n_points = int(round((hi - lo) / self.resampler.step)) + 1
            self.resampler.step = None

        # --- QC Report ---
        # qc_cfg = dict(cfg.get("qc") or {})
        # qc_cfg.pop("enabled", None)

        # self.out_dir = os.path.join(os.getcwd(), "docs")
        # self.out_dir.mkdir(parents=True, exist_ok=True)
        # qc_cfg["out_dir"] = str(self.out_dir)
        # self.qc_reporter = QCReporter(**_filter_kwargs(QCReporter, qc_cfg))

        # --- Derivatives ---
        deriv_cfg = cfg.get("deriv", {})
        self.deriv_enabled = bool(deriv_cfg.get("enabled", True))
        self.deriv_window = deriv_cfg.get("window", 21)
        self.deriv_polyorder = deriv_cfg.get("polyorder", 3)

        # --- Feature extraction ---
        feat_cfg = cfg.get("feature_extraction", {})
        self.features_enabled = bool(feat_cfg.get("enabled", False))

        # Peak picking
        self.peak_method = feat_cfg.get("peak_method", "d0")
        self.peak_prominence = (
            float(feat_cfg["prominence"]) if feat_cfg.get("prominence") is not None else None
        )
        self.peak_distance_cm1 = float(feat_cfg.get("distance_cm1", 6.0))
        self.peak_y_min_frac = float(feat_cfg.get("y_min_frac_of_max", 0.02))
        self.peak_curvature_sigma_mult = float(feat_cfg.get("curvature_sigma_mult", 2.0))
        self.peak_max_peaks = int(feat_cfg.get("max_peaks", 80))

        # Peak fitting
        self.fit_window_cm1 = float(feat_cfg.get("fit_window_cm1", 12.0))
        self.fit_baseline = feat_cfg.get("fit_baseline", "linear")
        self.fit_min_r2 = float(feat_cfg.get("fit_min_r2", 0.85))
        self.fit_merge_distance_cm1 = float(feat_cfg.get("fit_merge_distance_cm1", 4.0))
        self.fit_overlap_factor = float(feat_cfg.get("fit_overlap_factor", 0.75))

        # Feature selection
        self.features_top_k = int(feat_cfg.get("top_k", 10))
        self.features_rank_by = feat_cfg.get("rank_by", "area")
        self.features_min_separation_cm1 = float(
            feat_cfg.get("min_separation_cm1", self.peak_distance_cm1)
        )
        self.features_wide_include = feat_cfg.get(
            "wide_include", ["center", "area", "fwhm", "amplitude", "r2"]
        )

    def run(self, x: np.ndarray, y: np.ndarray, x_unit: str = "cm^-1") -> dict[str, Any]:
        warnings: list[str] = []

        if x_unit not in ["px", "cm^-1"]:
            raise ValueError(f"Unsupported x_unit '{x_unit}'; expected 'px' or 'cm^-1'.")

        x_raw, y_raw = _sanitize_xy(x, y, tag="raw", warnings=warnings)

        if self.preproc_enabled:

            # 1) calibration
            config_coeffs = None
            if self.calibrator is None:
                if x_unit == "px":
                    warnings.append(
                        "Calibration is required when x_unit is 'px' to convert to 'cm^-1'."
                    )
                x_cal, y_cal = x_raw, y_raw
            else:
                x_cal, y_cal, config_coeffs = self.calibrator.apply(x_raw, y_raw)
                x_cal, y_cal = _sanitize_xy(x_cal, y_cal, tag="calibration", warnings=warnings)
                x_unit = "cm^-1"

            # 2) ROI
            roi_info = {
                "enabled": bool(self.roi_enabled),
                "min": self.roi_min,
                "max": self.roi_max,
                "applied": False,
                "n_before": int(x_cal.size),
                "n_after": int(x_cal.size),
            }

            if self.roi_enabled and x_unit == "cm^-1":
                x_roi, y_roi = _apply_roi(
                    x_cal,
                    y_cal,
                    roi_min=roi_info["min"],
                    roi_max=roi_info["max"],
                    tag="roi",
                    warnings=warnings,
                )
                x_roi, y_roi = _sanitize_xy(x_roi, y_roi, tag="roi", warnings=warnings)
                roi_info["applied"] = x_roi.size != x_cal.size
                roi_info["n_after"] = int(x_roi.size)
            elif self.roi_enabled and x_unit != "cm^-1":
                warnings.append("ROI is only applied when x_unit is 'cm^-1'; skipping ROI.")
                x_roi, y_roi = x_cal, y_cal
            else:
                x_roi, y_roi = x_cal, y_cal

            # 3) noise
            if self.noise_filter is None:
                x_denoised, y_denoised = x_roi, y_roi
            else:
                x_denoised, y_denoised = self.noise_filter.apply(x_roi, y_roi)
                x_denoised, y_denoised = _sanitize_xy(
                    x_denoised, y_denoised, tag="noise", warnings=warnings
                )

            # 4) baseline
            if self.baseline_corrector is None:
                x_base, y_basecorr, y_baseline = x_denoised, y_denoised, np.zeros_like(y_denoised)
            else:
                x_base, y_basecorr, y_baseline = self.baseline_corrector.apply(
                    x_denoised, y_denoised
                )
                x_base, y_basecorr = _sanitize_xy(
                    x_base, y_basecorr, tag="baseline", warnings=warnings
                )
                _, y_baseline = _sanitize_xy(
                    x_base, y_baseline, tag="baseline_curve", warnings=warnings
                )

            # 5) normalization
            if self.normalizer is None:
                x_norm, y_norm = x_base, y_basecorr
            else:
                x_norm, y_norm = self.normalizer.apply(x_base, y_basecorr)
                x_norm, y_norm = _sanitize_xy(x_norm, y_norm, tag="normalize", warnings=warnings)

            # 6) resample
            if self.resampler is None:
                x_resampled, y_resampled = x_norm, y_norm
            else:
                x_resampled, y_resampled = self.resampler.apply(x_norm, y_norm)
                x_resampled, y_resampled = _sanitize_xy(
                    x_resampled, y_resampled, tag="resample", warnings=warnings
                )

            # End of preprocessing
            x_preprocessed, y_preprocessed = x_resampled, y_resampled

            # 7a) Derivatives
            if self.deriv_enabled:
                deriv = _savgol_derivatives(
                    x_preprocessed,
                    y_preprocessed,
                    window=self.deriv_window,
                    polyorder=self.deriv_polyorder,
                    compute_first=True,
                    compute_second=True,
                )
                y_d0 = deriv["y_smooth"] if self.peak_method == "d0_smooth" else y_preprocessed
                y_d1 = deriv["y_d1"]
                y_d2 = deriv["y_d2"]
            else:
                y_d0 = y_preprocessed
                y_d1 = np.zeros_like(y_preprocessed)
                y_d2 = np.zeros_like(y_preprocessed)

            # 7b) Peak Features
            peak_candidates: list[dict[str, float]] = []
            peak_fits: list[dict[str, float]] = []
            peak_agg: dict[str, float] = {}
            peak_wide: dict[str, float] = {}
            peak_main: list[dict[str, float]] = []
            peak_main_points: list[dict[str, float]] = []

            if self.features_enabled:
                if self.deriv_enabled:
                    if self.peak_method in ("d0", "d0_smooth", "derivative_zero"):
                        candidates = pick_peaks_from_derivative_zeros(
                            x_preprocessed,
                            y_d0,
                            y_d1,
                            y_d2,
                            prominence=self.peak_prominence,
                            distance_cm1=self.peak_distance_cm1,
                            max_peaks=self.peak_max_peaks,
                            require_second_derivative_negative=True,
                            y_min_frac_of_max=self.peak_y_min_frac,
                            curvature_sigma_mult=self.peak_curvature_sigma_mult,
                        )
                        if (
                            (len(candidates) < self.features_top_k)
                            and (self.peak_prominence is not None)
                            and (self.peak_prominence > 0)
                        ):  # Fallback: relax prominence if too few peaks were found
                            candidates = pick_peaks_from_derivative_zeros(
                                x_preprocessed,
                                y_d0,
                                y_d1,
                                y_d2,
                                prominence=0.0,
                                distance_cm1=self.peak_distance_cm1,
                                max_peaks=self.peak_max_peaks,
                                require_second_derivative_negative=True,
                                y_min_frac_of_max=self.peak_y_min_frac,
                                curvature_sigma_mult=self.peak_curvature_sigma_mult,
                            )

                    elif self.peak_method in ("d2", "second_derivative"):
                        candidates = pick_peaks_from_second_derivative(
                            x_preprocessed,
                            y_d0,
                            y_d2,
                            prominence=self.peak_prominence,
                            distance_cm1=self.peak_distance_cm1,
                            max_peaks=self.peak_max_peaks,
                            refine_to_local_max=True,
                            refine_window_cm1=6.0,
                        )
                    else:
                        raise ValueError(
                            f"Unsupported peak_method with derivatives: {self.peak_method}\nSupported methods: 'd0' (or 'derivative_zero'), 'd0_smooth', 'd2' (or 'second_derivative')"
                        )
                else:
                    if self.peak_method in ("d0", "derivative_zero"):
                        candidates = pick_peaks_simple(
                            x_preprocessed,
                            y_preprocessed,
                            prominence=self.peak_prominence,
                            distance_cm1=self.peak_distance_cm1,
                            max_peaks=self.peak_max_peaks,
                            y_min_frac_of_max=self.peak_y_min_frac,
                        )
                    else:
                        raise ValueError(
                            f"Unsupported peak_method without derivatives: {self.peak_method}\nSupported methods: 'd0' (or 'derivative_zero')"
                        )

                peak_candidates = [
                    {"mu0": float(c.mu_est), "score": float(c.score), "idx": float(c.idx)}
                    for c in candidates
                ]

                peak_main_points = main_peak_points_as_dicts(
                    candidates,
                    x_preprocessed,
                    y_preprocessed,
                    top_k=self.features_top_k,
                    min_separation_cm1=self.features_min_separation_cm1,
                )

                fits = fit_peaks_locally(
                    x_preprocessed,
                    y_preprocessed,
                    candidates,
                    window_cm1=self.fit_window_cm1,
                    baseline=self.fit_baseline,
                    min_r2=self.fit_min_r2,
                    merge_distance_cm1=self.fit_merge_distance_cm1,
                    overlap_factor=self.fit_overlap_factor,
                )
                peak_fits = features_as_dicts(fits)
                peak_agg = aggregate_features(fits)
                peak_wide = fixed_vector_features(
                    fits,
                    top_k=self.features_top_k,
                    rank_by=self.features_rank_by,
                    min_separation_cm1=self.features_min_separation_cm1,
                    include=self.features_wide_include,
                    prefix="p",
                )
                peak_main = main_peaks_as_dicts(
                    fits,
                    top_k=self.features_top_k,
                    rank_by=self.features_rank_by,
                    min_separation_cm1=self.features_min_separation_cm1,
                    overlap_factor=self.fit_overlap_factor,
                )

            # QC: interpolate raw onto x_preprocessed to compare apples-to-apples
            # y_raw_interp = np.interp(x_preprocessed, x_raw, y_raw)
            # qc_metrics = self.qc_reporter.evaluate(x_preprocessed, y_raw_interp, y_preprocessed)
            # qc_report_pdf, qc_report_xlsx = self.qc_reporter.generate_report(
            #     sample_id, x_preprocessed, y_raw_interp, y_preprocessed, qc_metrics
            # )

        else:
            warnings.append("Preprocessing is disabled; returning raw (x,y) with no modifications.")

            x_cal, y_cal, config_coeffs = x_raw, y_raw, None
            roi_info = {}
            x_roi, y_roi = x_raw, y_raw
            x_denoised, y_denoised = x_raw, y_raw
            x_base, y_basecorr, y_baseline = x_raw, y_raw, np.zeros_like(y_raw)
            x_norm, y_norm = x_raw, y_raw
            x_preprocessed, y_preprocessed = x_raw, y_raw
            y_d0, y_d1, y_d2 = y_raw, np.zeros_like(y_raw), np.zeros_like(y_raw)
            peak_candidates, peak_fits, peak_agg, peak_wide, peak_main, peak_main_points = (
                [],
                [],
                {},
                {},
                [],
                [],
            )

        results: dict[str, Any] = {
            "warnings": warnings,
            # raw
            "x_raw": x_raw,
            "y_raw": y_raw,
            # calibration
            "x_calibrated": x_cal,
            "y_calibrated": y_cal,
            "config_coeffs": config_coeffs,
            # roi
            "roi": roi_info,
            "x_roi": x_roi,
            "y_roi": y_roi,
            # denoised
            "x_denoised": x_denoised,
            "y_denoised": y_denoised,
            # baseline
            "x_baseline": x_base,
            "y_baseline": y_baseline,
            "y_baseline_corrected": y_basecorr,
            # normalization
            "x_normalized": x_norm,
            "y_normalized": y_norm,
            # resampled / preprocessed
            "x_preprocessed": x_preprocessed,
            "y_preprocessed": y_preprocessed,
            # derivatives (same x)
            "y_smooth": y_d0,
            "y_derivative": y_d1,
            "y_second_derivative": y_d2,
            # QC
            # "qc_metrics": qc_metrics,
            # "qc_report_pdf": qc_report_pdf,
            # "qc_report_xlsx": qc_report_xlsx,
            # Features
            "peak_candidates": peak_candidates,
            "peak_fits": peak_fits,
            "peak_main": peak_main,
            "peak_main_points": peak_main_points,
            "peak_features_wide": peak_wide,
            "peak_features_agg": peak_agg,
        }

        return results

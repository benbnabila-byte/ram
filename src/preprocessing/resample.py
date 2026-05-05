"""
resample.py — Raman AI Preprocessing Module (Optech)
----------------------------------------------------
Author : Tristan Tardif-Morency
Project: Raman AI – Calibration & Preprocessing Pipeline (Optech 2025)

Purpose
-------
Resample Raman spectra onto a **uniform wavenumber grid with a fixed number
of points N**, which is especially convenient when training machine learning
models (same vector length for all spectra).

Two usage modes are supported:

1. Fixed number of points (recommended)
   - n_points = N (int)
   - The new axis is built with numpy.linspace(x_min, x_max, N).

2. Legacy fixed step (Δν)
   - step = Δν (float, in cm⁻¹)
   - The new axis is built with numpy.arange(x_min, x_max, step).

If both n_points and step are provided, n_points takes precedence.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import interp1d  # type: ignore


# -------------------------------------------------------------------------
# 🔹 Utilitaires internes
# -------------------------------------------------------------------------
def _build_uniform_axis(
    x: np.ndarray,
    n_points: int | None = None,
    step: float | None = None,
) -> np.ndarray:
    """
    Build a new uniform axis from x.

    Parameters
    ----------
    x : np.ndarray
        Original Raman shift axis (cm⁻¹).
    n_points : int, optional
        Desired number of points in the new axis. If not None, this
        takes precedence over `step`.
    step : float, optional
        Desired spacing Δν in cm⁻¹ (legacy mode).

    Returns
    -------
    x_new : np.ndarray
        New uniform axis.
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    if x_arr.size < 2:
        raise ValueError("x must contain at least 2 points to build a uniform axis.")

    x_min = float(x_arr.min())
    x_max = float(x_arr.max())

    if n_points is not None:
        n = int(n_points)
        if n < 2:
            raise ValueError("n_points must be >= 2.")
        return np.linspace(x_min, x_max, n)

    if step is None:
        raise ValueError("Resampling requires either n_points or step to be provided.")
    if step <= 0:
        raise ValueError("step must be > 0.")

    # Legacy behaviour: regular grid defined by a constant step
    return np.arange(x_min, x_max, float(step))


def interp_spectrum(
    x: np.ndarray,
    y: np.ndarray,
    n_points: int | None = None,
    step: float | None = None,
    kind: str = "linear",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Interpolate a Raman spectrum onto a uniform axis.

    Parameters
    ----------
    x : np.ndarray
        Raman shift axis (cm⁻¹).
    y : np.ndarray
        Intensities.
    n_points : int, optional
        Desired number of samples for the output spectrum.
    step : float, optional
        Desired spacing (Δν) in cm⁻¹ (legacy).
    kind : str
        Interpolation method ('linear', 'cubic', 'quadratic'...).
        When SciPy is not available, falls back to linear interpolation.

    Returns
    -------
    x_new : np.ndarray
        New uniform axis.
    y_new : np.ndarray
        Interpolated intensities on x_new.
    """
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"x and y must have the same shape, got {x_arr.shape} vs {y_arr.shape}")

    x_new = _build_uniform_axis(x_arr, n_points=n_points, step=step)

    # If SciPy is available, use interp1d; otherwise fall back to numpy.interp
    if interp1d is not None:
        f = interp1d(
            x_arr,
            y_arr,
            kind=kind,
            fill_value="extrapolate",
            bounds_error=False,
        )
        y_new = f(x_new)
    else:
        # Fallback: linear interpolation only
        y_new = np.interp(x_new, x_arr, y_arr)

    return x_new, y_new


# -------------------------------------------------------------------------
# 🔹 Classe Resampler
# -------------------------------------------------------------------------
class Resampler:
    """
    Resample Raman spectra onto a uniform axis.

    Typical usage (recommended for AI training):

    >>> resampler = Resampler(n_points=1024, kind="linear")
    >>> x_rs, y_rs = resampler.apply(x_raw, y_raw)

    All spectra will share the same length (1024 here), which is ideal
    for feeding into machine learning models.
    """

    def __init__(
        self,
        n_points: int | None = None,
        step: float | None = None,
        kind: str = "linear",
    ) -> None:
        """
        Parameters
        ----------
        n_points : int, optional
            Desired number of points in the output spectrum.
            If provided, this takes precedence over `step`.
        step : float, optional
            Legacy constant step Δν in cm⁻¹. Only used if n_points is None.
        kind : str
            Interpolation method ('linear', 'cubic', etc.).
        """
        if n_points is None and step is None:
            raise ValueError("Resampler requires at least one of n_points or step to be specified.")

        self.n_points = int(n_points) if n_points is not None else None
        self.step = float(step) if step is not None else None
        self.kind = kind

    def apply(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Apply interpolation to obtain a uniform wavenumber grid.

        Returns
        -------
        x_resampled : np.ndarray
        y_resampled : np.ndarray
        """
        return interp_spectrum(
            x,
            y,
            n_points=self.n_points,
            step=self.step,
            kind=self.kind,
        )

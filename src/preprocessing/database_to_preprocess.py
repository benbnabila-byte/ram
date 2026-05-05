"""
Purpose: Load Raman spectra from *database-style CSV files* into a consistent
[name, x, y] pandas DataFrame, then validate and clean them.

This module is NOT for raw instrument formats (.asc, multi-column Signal/Dark, etc.).
It is meant for CSV exports where each file already contains explicit X/Y columns.
"""

import warnings
from collections import Counter, defaultdict
from collections.abc import MutableSet
from pathlib import Path

import numpy as np
import pandas as pd

_X_ALIASES = ("raman", "shift", "wavenumber", "cm-1", "cm⁻¹", "1/cm", "x")
_Y_ALIASES = ("intensity", "counts", "signal", "y", "a.u", "au")
_NAME_ALIASES = ("name", "sample", "id", "filename", "label", "title", "specimen", "species")


def load_db_csv_file(
    path: str | Path,
    x_col: str | None = None,
    y_col: str | None = None,
    name_col: str | None = None,
) -> pd.DataFrame:
    """
    Load a single database CSV into a [name, x, y] DataFrame and validate it.

    Parameters
    ----------
    path : str | Path
        Path to the CSV file.
    x_col, y_col : str | None, optional
        Names of the X and Y columns. If None, they are inferred from the header
        and simple numeric checks.
    name_col : str | None, optional
        Column to use as spectrum name. If None or not found, fallback to the
        file stem.

    Returns
    -------
    pd.DataFrame
        One row with columns ["name", "x", "y"], where x and y are 1D float arrays.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CSV file not found: {p}")

    df_raw, x_final, y_final, name_final = _csv_read_checked(p, x_col, y_col, name_col)
    name = _csv_name(df_raw, name_final, p.stem)
    row = _csv_to_row(name, df_raw, x_final, y_final)

    df = pd.DataFrame([row], columns=["name", "x", "y"])
    return _validate_and_clean_spectra_df(df)


def load_db_csv_folder(
    path: str | Path,
    pattern: str = "*.csv",
    x_col: str | None = None,
    y_col: str | None = None,
    name_col: str | None = None,
) -> pd.DataFrame:
    """
    Load all *database CSV* files from a folder into a [name, x, y] DataFrame
    and validate them.

    Parameters
    ----------
    path : str | Path
        Folder containing CSV files.
    pattern : str, default "*.csv"
        Glob pattern to select CSV files.
    x_col, y_col : str | None, optional
        Names of the X and Y columns. If None, they are inferred for the first file
        and reused for subsequent files when possible.
    name_col : str | None, optional
        Column to use as spectrum name. If None or not found, fallback to the
        file stem.

    Returns
    -------
    pd.DataFrame
        One row per file, columns ["name", "x", "y"], where x and y are 1D float arrays.
    """
    warn_flags: set[str] = set()

    base = Path(path)
    if not base.is_dir():
        raise NotADirectoryError(f"Folder not found: {base}")

    files = sorted(base.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files match pattern '{pattern}' in folder '{base}'")

    rows: list[dict] = []
    x_detected: str | None = None
    y_detected: str | None = None

    for i, p in enumerate(files):
        prefer_x = x_detected if i else x_col
        prefer_y = y_detected if i else y_col

        df_raw, x_detected, y_detected, name_detected = _csv_read_checked(
            p, prefer_x, prefer_y, name_col, warn_flags=warn_flags
        )
        name = _csv_name(df_raw, name_detected, p.stem)
        rows.append(_csv_to_row(name, df_raw, x_detected, y_detected))

    df = pd.DataFrame(rows, columns=["name", "x", "y"])
    return _validate_and_clean_spectra_df(df)


def _csv_read_checked(
    path: Path,
    x_col: str | None,
    y_col: str | None,
    name_col: str | None,
    *,
    min_conf: float = 0.7,
    warn_flags: MutableSet[str] | None = None,
) -> tuple[pd.DataFrame, str, str, str | None]:
    hdr = pd.read_csv(path, nrows=0)
    cols = list(hdr.columns)

    if name_col and name_col not in cols:
        _warn_once(
            "name_col_missing",
            (
                f"{path.name}: name_col '{name_col}' not found; trying header aliases, "
                "and falling back to filename stem if none are suitable."
            ),
            warn_flags,
            stacklevel=3,
        )
        name_col = None

    if not name_col:
        inferred_name = _csv_infer_name_column(cols)
        if inferred_name is not None:
            name_col = inferred_name

    if x_col in cols and y_col in cols:
        x_col, y_col = str(x_col), str(y_col)
        usecols = [x_col, y_col] + ([name_col] if isinstance(name_col, str) else [])
        df = pd.read_csv(path, usecols=list(dict.fromkeys(usecols)))
        return df, x_col, y_col, name_col

    df_all = pd.read_csv(path)
    mapping, conf = _csv_infer_xy_columns(df_all, prefer_x=x_col, prefer_y=y_col)

    if mapping["x_col"] is None or mapping["y_col"] is None or conf < min_conf:
        raise ValueError(
            f"Could not detect X/Y in {path.name}. "
            f"Found columns: {list(df_all.columns)} (confidence={conf:.2f})"
        )

    if (x_col and mapping["x_col"] != x_col) or (y_col and mapping["y_col"] != y_col):
        _warn_once(
            "xy_col_fallback",
            (
                f"{path.name}: Falling back to detected columns: "
                f"X='{mapping['x_col']}', Y='{mapping['y_col']}' "
                f"(confidence={conf:.2f})."
            ),
            warn_flags,
            stacklevel=3,
        )

    usecols = [mapping["x_col"], mapping["y_col"]] + (
        [name_col] if isinstance(name_col, str) else []
    )
    df = df_all[list(dict.fromkeys(usecols))].copy()
    assert isinstance(mapping["x_col"], str) and isinstance(mapping["y_col"], str)
    return df, mapping["x_col"], mapping["y_col"], name_col


def _warn_once(
    key: str, msg: str, warn_flags: MutableSet[str] | None, *, stacklevel: int = 2
) -> None:
    """Emit a RuntimeWarning only once per `key` if a warn_flags set is provided."""
    if warn_flags is not None:
        if key in warn_flags:
            return
        warn_flags.add(key)
    warnings.warn(msg, RuntimeWarning, stacklevel=stacklevel)


def _csv_infer_name_column(cols: list[str]) -> str | None:
    """
    Infer a 'name' column from header aliases.

    Returns
    -------
    str | None
        The chosen column name, or None if no reasonable candidate.
    """
    scores: dict[str, int] = {}
    for c in cols:
        s = c.lower().strip()
        scores[c] = sum(alias in s for alias in _NAME_ALIASES)

    candidates = [c for c, s in scores.items() if s > 0]
    if not candidates:
        return None

    return max(candidates, key=lambda c: scores[c])


def _csv_infer_xy_columns(
    df: pd.DataFrame, *, prefer_x: str | None = None, prefer_y: str | None = None
) -> tuple[dict, float]:

    def score_header(col: str, tokens: tuple[str, ...]) -> int:
        c = col.lower().strip()
        return sum(t in c for t in tokens)

    sx: defaultdict[str, int] = defaultdict(int)
    sy: defaultdict[str, int] = defaultdict(int)
    for c in df.columns:
        sx[c] += score_header(c, _X_ALIASES)
        sy[c] += score_header(c, _Y_ALIASES)

    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        frac_num = np.isfinite(s).mean()
        if frac_num > 0.8:
            sx[c] += 1
            sy[c] += 1
            s_clean = s[np.isfinite(s)]
            if s_clean.size:
                q05 = np.nanquantile(s_clean, 0.05, method="nearest")
                if 50 <= q05 <= 4000:
                    sx[c] += 1

    if prefer_x and prefer_x in df.columns:
        sx[prefer_x] += 2
    if prefer_y and prefer_y in df.columns:
        sy[prefer_y] += 2

    x_col = max(sx.keys(), key=lambda k: sx[k], default=None)
    y_col = max(sy.keys(), key=lambda k: sy[k], default=None)

    if x_col == y_col:
        x_candidates = sorted(sx.keys(), key=lambda k: sx[k], reverse=True)
        y_candidates = sorted(sy.keys(), key=lambda k: sy[k], reverse=True)
        if len(x_candidates) > 1:
            x_col = x_candidates[1]
        elif len(y_candidates) > 1:
            y_col = y_candidates[1]

    if (x_col is None) or (y_col is None) or (x_col == y_col):
        return {"x_col": None, "y_col": None}, 0.0

    max_x, max_y = sx[x_col], sy[y_col]
    conf = 0.5 * (min(max_x, 4) / 4 + min(max_y, 4) / 4)
    return {"x_col": x_col, "y_col": y_col}, conf


def _csv_name(df: pd.DataFrame, name_col: str | None, fallback: str) -> str:
    return str(df[name_col].iloc[0]) if (name_col and name_col in df.columns) else fallback


def _csv_to_row(name: str, df: pd.DataFrame, x_col: str, y_col: str) -> dict:
    x = df[x_col].to_numpy(dtype=np.float64)
    y = df[y_col].to_numpy(dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size:
        order = np.argsort(x)
        x, y = x[order], y[order]
        x_unique, idx = np.unique(x, return_index=True)
        x, y = x_unique, y[idx]
    return {"name": name, "x": x, "y": y}


def _validate_and_clean_spectra_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate spectra DataFrame and clean spectra:
    - Check required columns and basic structure
    - Ensure name is str, x and y are 1D arrays of equal length
    - Remove NaNs / infs
    - Sort by x if not already sorted

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns "name", "x", "y".
        "x" and "y" are 1D arrays of equal length.

    Returns
    -------
    pd.DataFrame
        Columns ["name", "x", "y"], with validated/cleaned arrays.
    """
    required = {"name", "x", "y"}
    if not required.issubset(df.columns):
        missing = required - set(df.columns)
        raise ValueError(
            f"DataFrame must contain columns {sorted(required)}; missing: {sorted(missing)}"
        )

    rows: list[dict[str, object]] = []
    empty_spectra: list[str] = []

    for i, (name, x, y) in enumerate(df[["name", "x", "y"]].itertuples(index=False, name=None)):
        if not isinstance(name, str):
            raise TypeError(f"Row {i}: 'name' must be str, got {type(name).__name__}")

        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        if x_arr.ndim != 1 or y_arr.ndim != 1:
            raise ValueError(f"Row {i}: x and y must be 1D arrays")
        if x_arr.size != y_arr.size:
            raise ValueError(f"Row {i}: x and y lengths differ ({x_arr.size} vs {y_arr.size})")

        mask = np.isfinite(x_arr) & np.isfinite(y_arr)
        x_arr, y_arr = x_arr[mask], y_arr[mask]

        if x_arr.size > 1 and np.any(np.diff(x_arr) < 0):
            order = np.argsort(x_arr)
            x_arr, y_arr = x_arr[order], y_arr[order]

        if x_arr.size == 0:
            empty_spectra.append(name)

        rows.append({"name": name, "x": x_arr, "y": y_arr})

    if empty_spectra:
        counts = Counter(empty_spectra)
        unique_names = list(dict.fromkeys(empty_spectra))
        preview = ", ".join(f"{n} ({counts[n]})" for n in unique_names[:5])
        if len(unique_names) > 5:
            preview += ", ..."
        warnings.warn(
            f"⚠️  {len(empty_spectra)}/{len(df)} spectra became empty after cleaning: {preview}",
            RuntimeWarning,
            stacklevel=2,
        )

    return pd.DataFrame(rows, columns=["name", "x", "y"])

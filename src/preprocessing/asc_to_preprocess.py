"""
ASC loaders for two raw Raman formats.

Both loaders return a DataFrame with columns:
    - "name": str, spectrum identifier
    - "x": 1D np.ndarray of pixel indices
    - "y": 1D np.ndarray of signal (raw - dark) in a.u.

Metadata (ONLY the fields you care about) is attached directly as a FLAT dict:

    df.attrs = {
        "acquisition_mode": str | None,   # from footer
        "state": str,                     # from filename OR folder name (folder_pairs)
        "component1": str | None,         # from filename OR folder name (folder_pairs)
        "concentration1_exact": float | None,   # from exact CSV wide format
        "component2": str | None,         # only if state == "A2"
        "concentration2_exact": float | None,   # from exact CSV wide format
        "laser_power_mW": float | None,   # from filename OR folder name if present
        "integration_time_ms": float,     # from filename/folder tokens (mandatory)
    }

Folder pairs have TWO sources of metadata:
  1) Folder name (subfolder "title"): state/components/power/time (if encoded)
  2) Each .asc file footer: acquisition_mode + exposure time cross-check

Exact concentrations CSV (wide format)
--------------------------------------
Expected columns like:
  filename,Para,Urea,AmSu
  20260128_11h09_A_Para_1gL_m1_380mW_5000ms,1.42,,
  20260128_14h14_A2_Para-Urea_7.5gL-120gL_m1_380mW_2000ms,1.48,96.02,

Lookup rule:
  - match row by filename == Path(...).stem (or folder.name for folder_pairs)
  - concentration for a component comes from its column, e.g. row["Para"]

Folder_pairs strict rule (your request)
---------------------------------------
- For folder_pairs, we ONLY use folder.name to look up exact concentrations.
- If folder.name is not present in the CSV index -> raise an error (data missing).
- No fallback to first file stem.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

AscMode = Literal["single_multicol", "folder_pairs"]

_STATE_SET = {"A", "S", "V", "L", "A2"}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def load_asc_spectrum(
    source: str | Path,
    mode: AscMode,
    *,
    exact_conc_csv: str | Path | None = None,
) -> pd.DataFrame:
    source_path = Path(source)

    exact_df: pd.DataFrame | None = None
    if exact_conc_csv is not None:
        exact_df = _read_exact_conc_wide(Path(exact_conc_csv))

    if mode == "single_multicol":
        return _load_single_multicol_asc(source_path, exact_df=exact_df)
    elif mode == "folder_pairs":
        return _load_folder_pairs_asc(source_path, exact_df=exact_df)
    else:
        raise ValueError(f"Unknown mode: {mode!r}")


# ---------------------------------------------------------------------------
# Footer parsing (relevant only)
# ---------------------------------------------------------------------------


def _parse_relevant_footer_params(path: Path) -> dict[str, str]:
    keep_keys = {"Acquisition Mode", "Exposure Time (secs)"}

    params: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if ":" not in line:
                continue
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()

            if key in keep_keys and key:
                params[key] = value

    return params


def _integration_time_from_footer_ms(footer_params: dict[str, str]) -> float | None:
    s = footer_params.get("Exposure Time (secs)")
    if not s:
        return None
    try:
        secs = float(s.replace(",", "."))
        return round(1000.0 * secs)
    except Exception:
        return None


def _crosscheck_integration_time(
    *,
    file: Path,
    integration_time_ms: float | None,
    footer_params: dict[str, str],
) -> float | None:
    footer_ms = _integration_time_from_footer_ms(footer_params)

    # Cas 1 : les deux sont valides
    if integration_time_ms is not None and footer_ms is not None:
        a = int(round(float(integration_time_ms)))
        b = int(round(float(footer_ms)))
        if a != b:
            # Cas 2 : mismatch → warning, on garde le titre
            warnings.warn(
                f"Integration time mismatch: "
                f"parsed={integration_time_ms} ms vs footer={footer_ms} ms. "
                f"Returning parsed value.",
                RuntimeWarning,
                stacklevel=2,
            )
        return integration_time_ms  # égal ou mismatch : titre gagne

    # Cas 3 : titre valide, footer absent/invalide → warning, on garde le titre
    if integration_time_ms is not None and footer_ms is None:
        warnings.warn(
            f"Integration time missing from footer: "
            f"using parsed value ({integration_time_ms} ms).",
            RuntimeWarning,
            stacklevel=2,
        )
        return integration_time_ms

    # Cas 4 : titre absent, footer valide → warning, on prend le footer
    if integration_time_ms is None and footer_ms is not None:
        warnings.warn(
            f"Integration time missing from filename: " f"using footer value ({footer_ms} ms).",
            RuntimeWarning,
            stacklevel=2,
        )
        return footer_ms

    # Cas 5 : aucune source → warning, on retourne None
    warnings.warn(
        "Integration time could not be determined: " "missing from both filename and footer.",
        RuntimeWarning,
        stacklevel=2,
    )
    return None


# ---------------------------------------------------------------------------
# Exact concentrations (wide CSV)
# ---------------------------------------------------------------------------


def _read_exact_conc_wide(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "filename" not in df.columns:
        raise ValueError(f"{path} must contain a 'filename' column.")

    df["filename"] = df["filename"].astype(str).str.strip()
    df = df.set_index("filename", drop=False)
    return df


def _lookup_exact_conc_wide(
    exact_df: pd.DataFrame | None,
    *,
    filename_stem: str,
    component: str | None,
) -> float | None:
    if exact_df is None or component is None:
        return None

    if filename_stem not in exact_df.index:
        return None

    if component not in exact_df.columns:
        return None

    val = exact_df.loc[filename_stem, component]
    if pd.isna(val):
        return None

    try:
        return float(val)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Filename/folder token parsing
# ---------------------------------------------------------------------------


def _extract_value_before_unit(token: str, unit: str) -> float | None:
    """
    Return the numeric value immediately preceding *unit* inside *token*,
    or None if the unit is not found or the characters before it don't form
    a valid number.

    Allowed characters before the unit (scanned right-to-left):
      - ASCII digits 0-9
      - '.'  (decimal separator)
      - 'p'  (alternate decimal separator, only valid between two digits)

    The unit match is case-sensitive and must match exactly (e.g. 'mW' will
    NOT match 'MW' or 'mw').  The unit must appear at the end of the token
    OR be immediately followed by a non-alphanumeric character (so that
    '5000ms' matches 'ms' but '5000mss' does not).
    """
    # Find all occurrences of the exact unit string in token
    pattern = re.escape(unit)
    for m in re.finditer(pattern, token):
        start, end = m.start(), m.end()

        # Unit must end at the last character of the token (or be followed by
        # a non-alphanumeric boundary) to avoid partial matches like "mWs".
        if end < len(token) and token[end].isalnum():
            continue

        # Scan backwards from start, collecting digit / dot / 'p' chars
        raw_chars: list[str] = []
        i = start - 1
        while i >= 0:
            ch = token[i]
            if ch.isdigit() or ch == "." or ch == "p":
                raw_chars.append(ch)
                i -= 1
            else:
                break

        if not raw_chars:
            continue  # nothing numeric before the unit

        # The characters were collected right-to-left; reverse to get the number
        value_str = "".join(reversed(raw_chars))

        # 'p' is only valid as a decimal separator between two digits.
        # If the collected string starts with 'p' there is no leading digit,
        # so the whole match is invalid.
        if value_str.startswith("p"):
            continue

        # Replace 'p' with '.' but only when it sits between two digits
        value_str = re.sub(r"(?<=\d)p(?=\d)", ".", value_str)

        # After substitution the string must consist only of digits and at most
        # one dot (i.e. be a valid non-negative decimal number)
        if not re.fullmatch(r"\d+(?:\.\d+)?", value_str):
            continue

        return float(value_str)

    return None


def _parse_float_from_token(token: str, suffix: str) -> float | None:
    return _extract_value_before_unit(token, suffix)


def _split_a2_token_pair(token: str) -> tuple[str, str] | None:
    if "-" not in token:
        return None
    left, right = token.split("-", 1)
    left = left.strip()
    right = right.strip()
    if not left or not right:
        return None
    return left, right


def _normalize_token(token: str) -> str:
    return token.strip().replace(",", ".")


def _try_parse_concentration_token(token: str) -> float | str | None:
    """
    Try to interpret a token as a concentration value (optionally with a unit).

    Recognised units: gL or g/L, any mix of upper/lower case
    (e.g. 'GL', 'gl', 'G/l', 'g/L' are all valid).
    Normalised to 'gL' or 'g/L' (standard casing) in the output.
    A bare number (no unit) is also accepted.

    The 'p' character is treated as a decimal separator when it sits between
    two digits (e.g. '7p5gL' → '7.5gL'), consistent with filename conventions.

    Examples accepted:
        '0.5'     → 0.5
        '10'      → 10
        '12.5gL'  → '12.5gL'
        '7p5GL'   → '7.5gL'   (normalised)
        '2.0g/L'  → '2.0g/L'
        '120GL'   → '120gL'
    """
    # Strip a trailing replica/index suffix (e.g. '12.5gL-2', '40gL-1') before
    # matching the unit, so that the index is not mistaken for part of the token.
    token = re.sub(r"-\d+$", "", token)

    # Match a recognised unit suffix (case-insensitive) at the very end.
    # Try g/L before gL so the slash variant is not shadowed.
    m = re.search(r"(g/L|gL)$", token, re.IGNORECASE)
    if m:
        # Normalise to standard casing
        "g/L" if "/" in m.group() else "gL"

        # Scan backwards from the unit start, collecting digits / dots / 'p'
        raw_chars: list[str] = []
        i = m.start() - 1
        while i >= 0:
            ch = token[i]
            if ch.isdigit() or ch == "." or ch == "p":
                raw_chars.append(ch)
                i -= 1
            else:
                break

        if raw_chars:
            value_str = "".join(reversed(raw_chars))

            # 'p' is only a decimal separator between two digits;
            # a leading 'p' means no digit preceded it — reject.
            if not value_str.startswith("p"):
                value_str = re.sub(r"(?<=\d)p(?=\d)", ".", value_str)
                if re.fullmatch(r"\d+(?:\.\d+)?", value_str):
                    try:
                        val = float(value_str)
                        return val
                    except ValueError:
                        pass

    # A bare number without a unit is NOT a valid standalone concentration.
    # (The shared-unit case like '120-40gL' is handled in _split_concentration_pair,
    # which appends the unit before calling this function.)
    return None


def _split_concentration_pair(token: str) -> tuple[float | str | None, float | str | None] | None:
    """
    Split a concentration-pair token on the '-' separator and parse each half.

    Accepted formats (case-sensitive units):
      - 120gL-40gL
      - 7p5gL-120gL   (p as decimal separator)
      - 120-40gL      (shared trailing unit)
      - 120g/L-40g/L
    """
    token_norm = _normalize_token(token)

    if not token_norm or "-" not in token_norm:
        return None

    # Try splitting on '-' into exactly two parts, trying each '-' as the
    # boundary (left-to-right) so that e.g. '7p5gL-120gL' is handled even
    # when 'p' could in theory be confused.
    for split_pos in range(len(token_norm)):
        if token_norm[split_pos] != "-":
            continue
        left = token_norm[:split_pos]
        right = token_norm[split_pos + 1 :]

        if not left or not right:
            continue

        c1 = _try_parse_concentration_token(left)

        # _try_parse_concentration_token strips trailing replica suffixes internally.
        c2 = _try_parse_concentration_token(right)

        if c1 is not None and c2 is not None:
            return c1, c2

        # Shared trailing unit: right has a unit, left is a bare number.
        # e.g. '120-40gL'  →  (120.0, 40.0)
        if c2 is not None:
            right_for_unit = re.sub(r"-\d+$", "", right)
            m_unit = re.search(r"(g/L|gL)$", right_for_unit, re.IGNORECASE)
            if m_unit:
                unit = m_unit.group()
                c1_with_unit = _try_parse_concentration_token(f"{left}{unit}")
                if c1_with_unit is not None:
                    return c1_with_unit, c2

    return None


def _parse_tokens_metadata(tokens: list[str]) -> dict:
    # state
    state = None
    state_idx = None
    for i, t in enumerate(tokens):
        if t in _STATE_SET:
            state = t
            state_idx = i
            break
    if state is None or state_idx is None:
        raise ValueError(
            f"Could not find state token in tokens={tokens} (expected one of {_STATE_SET})"
        )

    # integration time (mandatory)
    integration_time_ms = None
    for t in reversed(tokens):
        ms = _parse_float_from_token(t, "ms")
        if ms is not None:
            integration_time_ms = float(ms)
            break

    # laser power (optional)
    laser_power_mW = None
    for t in tokens:
        mw = _parse_float_from_token(t, "mW")
        if mw is not None:
            laser_power_mW = float(mw)
            break

    component1: str | None = None
    component2: str | None = None
    concentration1_from_name = None
    concentration2_from_name = None

    if state != "A2":
        if state_idx + 1 >= len(tokens):
            raise ValueError(f"Too few tokens to parse component: tokens={tokens}")

        component1 = tokens[state_idx + 1]

        # Scan all remaining tokens for a concentration value (position-independent)
        for t in tokens[state_idx + 2 :]:
            c = _try_parse_concentration_token(t)
            if c is not None:
                concentration1_from_name = c
                break

    else:
        if state_idx + 1 >= len(tokens):
            raise ValueError(f"Too few tokens to parse A2 components: tokens={tokens}")

        comp_token = tokens[state_idx + 1]
        packed = _split_a2_token_pair(comp_token)

        if packed is not None:
            # Format compacté :
            # ..._A2_Urea-AmSu_120gL-40gL_...
            component1, component2 = packed

            # Scan all remaining tokens for the concentration pair
            for t in tokens[state_idx + 2 :]:
                conc_pair = _split_concentration_pair(t)
                if conc_pair is not None:
                    concentration1_from_name, concentration2_from_name = conc_pair
                    break

        else:
            # Format séparé :
            # ..._A2_Urea_AmSu_120gL_40gL_...
            if state_idx + 2 >= len(tokens):
                raise ValueError(f"Too few tokens to parse split A2 components: tokens={tokens}")

            component1 = tokens[state_idx + 1]
            component2 = tokens[state_idx + 2]

            if state_idx + 3 < len(tokens):
                concentration1_from_name = _try_parse_concentration_token(tokens[state_idx + 3])

            if state_idx + 4 < len(tokens):
                concentration2_from_name = _try_parse_concentration_token(tokens[state_idx + 4])

    return {
        "state": state,
        "component1": component1,
        "component2": component2,
        "concentration1_from_name": concentration1_from_name,
        "concentration2_from_name": concentration2_from_name,
        "laser_power_mW": laser_power_mW,
        "integration_time_ms": (
            float(integration_time_ms) if integration_time_ms is not None else None
        ),
    }


def _warn_missing_concentration(
    *,
    label: str,
    state: str,
    comp1: str | None,
    comp2: str | None,
    c1_exact: float | None,
    c2_exact: float | None,
    c1_from_name: float | None,
    c2_from_name: float | None,
) -> None:
    """
    Emit a RuntimeWarning when a concentration cannot be resolved from any source
    (neither exact CSV nor filename) for aqueous states A and A2.
    """
    if state == "A":
        if c1_exact is None and c1_from_name is None:
            warnings.warn(
                f"No concentration found for aqueous sample {label!r} "
                f"(component={comp1!r}): not in CSV and not parsed from filename.",
                RuntimeWarning,
                stacklevel=3,
            )
    elif state == "A2":
        missing = []
        if c1_exact is None and c1_from_name is None:
            missing.append(str(comp1))
        if c2_exact is None and c2_from_name is None:
            missing.append(str(comp2))
        if len(missing) == 2:
            warnings.warn(
                f"No concentration found for aqueous A2 sample {label!r} "
                f"(missing={missing}): not in CSV and not parsed from filename.",
                RuntimeWarning,
                stacklevel=3,
            )
        elif len(missing) == 1:
            warnings.warn(
                f"No concentration found for one component of aqueous A2 sample {label!r} "
                f"(missing={missing}): not in CSV and not parsed from filename.",
                RuntimeWarning,
                stacklevel=3,
            )


def _build_flat_attrs(
    *,
    acquisition_mode: str | None,
    parsed_meta: dict[str, object],
    concentration1_exact: float | None,
    concentration2_exact: float | None,
) -> dict[str, object]:
    return {
        "acquisition_mode": acquisition_mode,
        "state": parsed_meta["state"],
        "component1": parsed_meta["component1"],
        "concentration1_exact": concentration1_exact,
        "component2": parsed_meta["component2"],
        "concentration2_exact": concentration2_exact,
        "laser_power_mW": parsed_meta["laser_power_mW"],
        "integration_time_ms": parsed_meta["integration_time_ms"],
        "x_unit": "px",
    }


# ---------------------------------------------------------------------------
# Small helpers (data logic)
# ---------------------------------------------------------------------------


def _decide_raw_dark_order(
    y1: NDArray[np.float64],
    y2: NDArray[np.float64],
    *,
    n_check: int = 50,
) -> bool:
    mask = np.isfinite(y1) & np.isfinite(y2)
    idx = np.nonzero(mask)[0][:n_check]
    if idx.size == 0:
        return True

    d12 = y1[idx] - y2[idx]
    d21 = y2[idx] - y1[idx]

    frac_pos_12 = np.mean(d12 > 0.0)
    frac_pos_21 = np.mean(d21 > 0.0)

    return not (frac_pos_21 > frac_pos_12)


def _drop_negative_spectra(df: pd.DataFrame, *, context: str) -> pd.DataFrame:
    to_keep_idx: list[int] = []
    dropped_names: list[str] = []

    for idx, row in df.iterrows():
        y = row["y"]
        if isinstance(y, np.ndarray):
            if np.nanmin(y) < 0:
                dropped_names.append(str(row["name"]))
                continue
        to_keep_idx.append(idx)

    if dropped_names:
        preview = ", ".join(dropped_names[:5])
        if len(dropped_names) > 5:
            preview += ", ..."
        warnings.warn(
            f"{len(dropped_names)} spectra dropped from {context} "
            f"because they contain negative values: {preview}",
            RuntimeWarning,
            stacklevel=2,
        )

    return df.loc[to_keep_idx].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Mode 1: single multi-column .asc
# ---------------------------------------------------------------------------


def _load_single_multicol_asc(
    path: Path,
    *,
    exact_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"ASC file not found: {path}")

    tokens = path.stem.split("_")
    parsed_meta = _parse_tokens_metadata(tokens)

    c1 = _lookup_exact_conc_wide(
        exact_df, filename_stem=path.stem, component=parsed_meta["component1"]
    )
    c2 = _lookup_exact_conc_wide(
        exact_df, filename_stem=path.stem, component=parsed_meta["component2"]
    )

    # warn if concentration(s) could not be resolved (aqueous only)
    _warn_missing_concentration(
        label=path.stem,
        state=str(parsed_meta["state"]),
        comp1=parsed_meta["component1"],
        comp2=parsed_meta["component2"],
        c1_exact=c1,
        c2_exact=c2,
        c1_from_name=parsed_meta["concentration1_from_name"],
        c2_from_name=parsed_meta["concentration2_from_name"],
    )

    footer_params = _parse_relevant_footer_params(path)
    parsed_meta["integration_time_ms"] = _crosscheck_integration_time(
        file=path,
        integration_time_ms=parsed_meta["integration_time_ms"],
        footer_params=footer_params,
    )

    raw = pd.read_csv(path, sep=r"\s+", header=None, comment="#", dtype=str)
    numeric = raw.apply(pd.to_numeric, errors="coerce").dropna(subset=[0])

    x = numeric.iloc[:, 0].to_numpy(dtype=int)

    n_cols = numeric.shape[1]
    if (n_cols - 1) % 2 != 0:
        raise ValueError(f"Expected 1 + 2*M columns, got {n_cols}")
    n_spectra = (n_cols - 1) // 2

    y1_test = numeric.iloc[:, 1].to_numpy(dtype=float)
    y2_test = numeric.iloc[:, 2].to_numpy(dtype=float)
    raw_first = _decide_raw_dark_order(y1_test, y2_test, n_check=5)

    rows: list[dict[str, object]] = []
    for k in range(n_spectra):
        col_a = 1 + 2 * k
        col_b = 2 + 2 * k

        if raw_first:
            y_raw = numeric.iloc[:, col_a].to_numpy(dtype=float)
            y_dark = numeric.iloc[:, col_b].to_numpy(dtype=float)
        else:
            y_raw = numeric.iloc[:, col_b].to_numpy(dtype=float)
            y_dark = numeric.iloc[:, col_a].to_numpy(dtype=float)

        rows.append({"name": f"{path.stem}_spec{k+1}", "x": x.copy(), "y": y_raw - y_dark})

    df = pd.DataFrame(rows, columns=["name", "x", "y"])
    df = _drop_negative_spectra(df, context=str(path))

    df.attrs = _build_flat_attrs(
        acquisition_mode=footer_params.get("Acquisition Mode"),
        parsed_meta=parsed_meta,
        concentration1_exact=c1,
        concentration2_exact=c2,
    )
    return df


# ---------------------------------------------------------------------------
# Mode 2: folder of raw/dark paired .asc files
# ---------------------------------------------------------------------------


def _load_folder_pairs_asc(
    folder: Path,
    *,
    exact_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    files = sorted(folder.glob("*.asc"))
    if not files:
        raise FileNotFoundError(f"No .asc files found in folder: {folder}")
    if len(files) % 2 != 0:
        raise ValueError(f"Expected an even number of .asc files in {folder}, found {len(files)}.")

    # metadata from folder name
    folder_tokens = folder.name.split("_")
    parsed_meta = _parse_tokens_metadata(folder_tokens)

    # STRICT: exact conc for folder_pairs must be found using folder.name
    if exact_df is not None and folder.name not in exact_df.index:
        raise KeyError(
            f"Exact concentration data missing for folder_pairs: "
            f"folder.name='{folder.name}' not found in exact_conc_csv index."
        )

    c1 = _lookup_exact_conc_wide(
        exact_df, filename_stem=folder.name, component=parsed_meta["component1"]
    )
    c2 = _lookup_exact_conc_wide(
        exact_df, filename_stem=folder.name, component=parsed_meta["component2"]
    )

    # warn if concentration(s) could not be resolved (aqueous only)
    _warn_missing_concentration(
        label=folder.name,
        state=str(parsed_meta["state"]),
        comp1=parsed_meta["component1"],
        comp2=parsed_meta["component2"],
        c1_exact=c1,
        c2_exact=c2,
        c1_from_name=parsed_meta["concentration1_from_name"],
        c2_from_name=parsed_meta["concentration2_from_name"],
    )

    # acquisition mode from footer (should be same)
    footer0 = _parse_relevant_footer_params(files[0])
    acq0 = footer0.get("Acquisition Mode")

    for p in files:
        fp = _parse_relevant_footer_params(p)
        if fp.get("Acquisition Mode") != acq0:
            warnings.warn(
                f"Acquisition Mode differs in folder {folder.name}: "
                f"{p.name}={fp.get('Acquisition Mode')} vs {files[0].name}={acq0}",
                RuntimeWarning,
                stacklevel=2,
            )

        parsed_meta["integration_time_ms"] = _crosscheck_integration_time(
            file=p,
            integration_time_ms=parsed_meta["integration_time_ms"],
            footer_params=fp,
        )

    rows: list[dict[str, object]] = []
    raw_is_first: bool | None = None

    for pair_index in range(0, len(files), 2):
        path1 = files[pair_index]
        path2 = files[pair_index + 1]

        x1, y1 = _load_two_column_asc(path1)
        x2, y2 = _load_two_column_asc(path2)

        if x1.shape != x2.shape or not np.allclose(x1, x2):
            raise ValueError(f"Pixel indices differ between:\n  {path1}\n  {path2}")

        if raw_is_first is None:
            raw_is_first = _decide_raw_dark_order(y1, y2, n_check=5)

        y = (y1 - y2) if raw_is_first else (y2 - y1)

        rows.append(
            {"name": f"{os.path.basename(folder)}_spec{(pair_index // 2) + 1}", "x": x1, "y": y}
        )

    df = pd.DataFrame(rows, columns=["name", "x", "y"])
    df = _drop_negative_spectra(df, context=str(folder))

    df.attrs = _build_flat_attrs(
        acquisition_mode=acq0,
        parsed_meta=parsed_meta,
        concentration1_exact=c1,
        concentration2_exact=c2,
    )
    return df


def _load_two_column_asc(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not path.is_file():
        raise FileNotFoundError(f"ASC file not found: {path}")

    raw = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        comment="#",
        dtype=str,
        engine="python",
        on_bad_lines="skip",
    )

    if raw.shape[1] < 2:
        raise ValueError(
            f"{path} must have at least 2 columns (pixels + signal), found {raw.shape[1]}."
        )

    numeric = raw.apply(pd.to_numeric, errors="coerce").dropna(subset=[0])

    if numeric.shape[1] < 2:
        raise ValueError(f"After dropping non-numeric rows in {path}, fewer than 2 columns remain.")

    x = numeric.iloc[:, 0].to_numpy(dtype=int)
    y = numeric.iloc[:, 1].to_numpy(dtype=float)
    return x, y


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------


def average_spectra(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) == 0:
        raise ValueError("Cannot average an empty DataFrame.")

    x = df.iloc[0]["x"]
    ys = np.stack(df["y"].to_numpy())

    y_mean = ys.mean(axis=0)
    y_std = ys.std(axis=0, ddof=1)

    names = df["name"].tolist()
    prefix = _common_name_prefix(names)
    avg_name = prefix + "_avg"

    out = pd.DataFrame(
        [{"name": avg_name, "x": x.copy(), "y_avg": y_mean, "y_std": y_std}],
        columns=["name", "x", "y_avg", "y_std"],
    )
    out.attrs = dict(df.attrs)
    return out


def _common_name_prefix(names: list[str]) -> str:
    if not names:
        return "average"
    prefix = os.path.commonprefix(names).strip("_- ")
    return prefix if prefix else "average"

"""Utilities for substance identification and quantification.

This module provides functions to:
- Load and group spectra from campaign dates
- Compute median spectra every k repetitions
- Cache and parallel preprocessing
- Extract data for identification (binary classification)
- Extract data for quantification (regression)
- Train and evaluate models
"""

import hashlib
import json
import pickle
import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from preprocessing.asc_to_preprocess import load_asc_spectrum
from preprocessing.preprocess_to_AI import preprocess_dataframe_to_df
from preprocessing.raman_preprocess_pipeline import RamanPreprocessPipeline

# =============================================================================
# DATA LOADING
# =============================================================================


def load_campaign_dates_single_multicol(
    raw_root: Path,
    dates: list[str],
) -> dict[str, pd.DataFrame]:
    """Load spectra from multiple campaign dates.

    Each date folder should contain:
      - asc/ (folder with .asc files)
      - exact_aqueous_concentrations.csv (optional)

    Parameters
    ----------
    raw_root : Path
        Root directory containing campaign date folders
    dates : list[str]
        List of campaign dates to load

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys: unique spectrum identifiers (campaign_date__spectrum_name)
        Values: individual DataFrames with 3 columns (name, x, y)
                and metadata in .attrs
    """
    spectra_dict: dict[str, pd.DataFrame] = {}

    for date in dates:
        date_dir = raw_root / date
        asc_dir = date_dir / "asc"

        if not asc_dir.is_dir():
            raise FileNotFoundError(f"Missing folder: {asc_dir}")

        # Chercher le CSV de concentrations exactes pour cette date
        exact_csv_path = date_dir / "exact_aqueous_concentrations.csv"

        exact_csv: Path | None
        if exact_csv_path.is_file():
            exact_csv = exact_csv_path
        else:
            exact_csv = None
            warnings.warn(
                f"No exact_aqueous_concentrations.csv found for date {date}. "
                f"Concentrations will be None.",
                RuntimeWarning,
                stacklevel=2,
            )

        for f in sorted(asc_dir.glob("*.asc")):
            df = load_asc_spectrum(f, mode="single_multicol", exact_conc_csv=exact_csv)

            # Ajouter métadonnées de provenance dans attrs
            df.attrs["campaign_date"] = date
            df.attrs["source_file"] = f.name
            df.attrs["source_stem"] = f.stem

            # Créer une entrée par spectre individuel
            for idx, row in df.iterrows():
                spectrum_uid = f"{date}__{row['name']}"

                # DataFrame individuel avec attrs complets
                single_spec = pd.DataFrame([{"name": row["name"], "x": row["x"], "y": row["y"]}])
                single_spec.attrs = df.attrs.copy()

                spectra_dict[spectrum_uid] = single_spec

    if not spectra_dict:
        raise ValueError("No .asc files loaded. Check paths.")

    return spectra_dict


# =============================================================================
# MEDIAN GROUPING
# =============================================================================


def median_every_k_by_test_with_meta(
    spectra_dict: dict[str, pd.DataFrame],
    k: int = 5,
    *,
    drop_remainder: bool = False,
) -> dict[str, pd.DataFrame]:
    """Group repetitions by blocks of k and return median spectrum of each block.

    For each test (name without _specXX), group repetitions by blocks of size k
    and compute the median spectrum.

    Parameters
    ----------
    spectra_dict : dict[str, pd.DataFrame]
        Dictionary of individual spectra with metadata in .attrs
    k : int
        Block size (e.g. 5)
    drop_remainder : bool
        If True, drop the last block if it contains fewer than k spectra

    Returns
    -------
    dict[str, pd.DataFrame]
        One entry per median spectrum block, with preserved metadata in .attrs
    """
    if k <= 0:
        raise ValueError("k must be >= 1")

    # Group by test_name
    grouped: dict[str, list[tuple[str, pd.DataFrame]]] = {}
    for uid, df in spectra_dict.items():
        name = df.iloc[0]["name"]
        test_name = re.sub(r"_spec\d+$", "", str(name))

        if test_name not in grouped:
            grouped[test_name] = []
        grouped[test_name].append((uid, df))

    median_dict: dict[str, pd.DataFrame] = {}

    for test_name, spectra_list in grouped.items():
        # Sort by spectrum index
        def _spec_idx(uid_df_tuple: tuple[str, pd.DataFrame]) -> int:
            name = uid_df_tuple[1].iloc[0]["name"]
            m = re.search(r"_spec(\d+)$", str(name))
            return int(m.group(1)) if m else 10**9

        spectra_list.sort(key=_spec_idx)

        # Verify same x grid
        x0 = spectra_list[0][1].iloc[0]["x"]
        for uid, df in spectra_list:
            if not np.array_equal(x0, df.iloc[0]["x"]):
                raise ValueError(f"x grid mismatch inside test '{test_name}'")

        # Metadata from first spectrum
        first_attrs = spectra_list[0][1].attrs.copy()

        n_rep = len(spectra_list)
        n_blocks = n_rep // k if drop_remainder else int(np.ceil(n_rep / k))

        for b in range(n_blocks):
            start = b * k
            end = min(start + k, n_rep)

            if drop_remainder and (end - start) < k:
                break

            block = spectra_list[start:end]

            # Compute median
            ys = np.stack([df.iloc[0]["y"] for _, df in block])
            y_med = np.median(ys, axis=0)

            # Create new DataFrame
            median_name = f"{test_name}_g{b+1:02d}"
            median_df = pd.DataFrame([{"name": median_name, "x": x0.copy(), "y": y_med}])

            # Copy attrs + add group info
            median_df.attrs = first_attrs.copy()
            median_df.attrs["n_rep"] = len(block)
            median_df.attrs["group_index"] = b + 1
            median_df.attrs["is_median"] = True

            # UID for median spectrum
            campaign_date = first_attrs.get("campaign_date", "unknown")
            median_uid = f"{campaign_date}__{median_name}"

            median_dict[median_uid] = median_df

    return median_dict


# =============================================================================
# CACHE UTILITIES
# =============================================================================


def get_config_hash(config: dict[str, Any]) -> str:
    """Generate a unique hash based on the configuration.

    Parameters
    ----------
    config : dict
        Preprocessing configuration

    Returns
    -------
    str
        8-character hash of the configuration
    """
    config_str = json.dumps(config, sort_keys=True)
    return hashlib.md5(config_str.encode()).hexdigest()[:8]


def save_preprocessed_dict(
    preprocessed_dict: dict[str, pd.DataFrame],
    config: dict[str, Any],
    output_dir: Path,
    name: str = "preprocessed",
) -> Path:
    """Save preprocessed spectra dictionary to cache.

    Parameters
    ----------
    preprocessed_dict : dict[str, pd.DataFrame]
        Preprocessed spectra
    config : dict
        Preprocessing configuration
    output_dir : Path
        Cache directory
    name : str
        Base name for cache file

    Returns
    -------
    Path
        Path to saved cache file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_hash = get_config_hash(config)
    output_file = output_dir / f"{name}_{config_hash}.pkl"

    data_to_save = {
        "preprocessed_dict": preprocessed_dict,
        "config": config,
        "n_spectra": len(preprocessed_dict),
    }

    print(f"Saving {len(preprocessed_dict)} preprocessed spectra to:")
    print(f"   {output_file}")

    with open(output_file, "wb") as f:
        pickle.dump(data_to_save, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = output_file.stat().st_size / (1024 * 1024)
    print(f"   ✓ Saved successfully ({size_mb:.1f} MB)")

    return output_file


def load_preprocessed_dict(
    input_file: Path, verify_config: dict[str, Any] | None = None
) -> dict[str, pd.DataFrame] | None:
    """Load preprocessed spectra dictionary from cache.

    Parameters
    ----------
    input_file : Path
        Path to cache file
    verify_config : dict or None
        If provided, verify that cached config matches

    Returns
    -------
    dict[str, pd.DataFrame] or None
        Preprocessed spectra, or None if verification fails
    """
    input_file = Path(input_file)

    if not input_file.exists():
        return None

    print("Loading preprocessed spectra from:")
    print(f"   {input_file}")

    with open(input_file, "rb") as f:
        data = pickle.load(f)

    preprocessed_dict = data["preprocessed_dict"]
    saved_config = data["config"]
    n_spectra = data.get("n_spectra", len(preprocessed_dict))

    print(f"   ✓ Loaded {n_spectra} preprocessed spectra")

    # Verify config if requested
    if verify_config is not None:
        saved_hash = get_config_hash(saved_config)
        current_hash = get_config_hash(verify_config)

        if saved_hash != current_hash:
            print("   ⚠️  WARNING: Config has changed since preprocessing!")
            print(f"      Saved config hash:   {saved_hash}")
            print(f"      Current config hash: {current_hash}")
            return None  # Force recompute
        else:
            print(f"   ✓ Config verified (hash: {saved_hash})")

    return preprocessed_dict


def find_cache_file(cache_dir: Path, name: str, config: dict[str, Any]) -> Path | None:
    """Find cache file corresponding to the config.

    Parameters
    ----------
    cache_dir : Path
        Cache directory
    name : str
        Base name for cache file
    config : dict
        Preprocessing configuration

    Returns
    -------
    Path or None
        Path to cache file if it exists, None otherwise
    """
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        return None

    config_hash = get_config_hash(config)
    cache_file = cache_dir / f"{name}_{config_hash}.pkl"

    return cache_file if cache_file.exists() else None


# =============================================================================
# PARALLEL PREPROCESSING
# =============================================================================


def _worker_preprocess(args):
    """Worker function — instancie le pipeline localement."""
    x, y, cfg = args
    # Import local au worker pour éviter les problèmes de sérialisation

    pipeline = RamanPreprocessPipeline(cfg)
    return pipeline.run(x, y)


def preprocess_spectra_dict_parallel(
    spectra_dict: dict[str, pd.DataFrame],
    config: dict[str, Any],
    n_workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    if n_workers is None:
        n_workers = 4

    items = list(spectra_dict.items())
    print(f"🔄 Preprocessing {len(items)} spectra using {n_workers} processes...")

    # Construire un DataFrame avec seulement x, y + nom (picklable)
    rows = []
    for uid, df in items:
        row = df.iloc[0].to_dict()
        rows.append({"x": row["x"], "y": row["y"], "name": row.get("name", uid)})

    combined_df = pd.DataFrame(rows)

    try:
        result_df = preprocess_dataframe_to_df(
            combined_df,
            config=config,
            n_workers=n_workers,
        )
    except Exception as e:
        warnings.warn(f"Preprocessing failed: {e}", RuntimeWarning, stacklevel=2)
        return {}

    if len(result_df) == 0:
        warnings.warn(
            "preprocess_dataframe_to_df returned empty DataFrame.", RuntimeWarning, stacklevel=2
        )
        return {}

    # Reconstruire le dict en préservant les attrs
    preprocessed_dict: dict[str, pd.DataFrame] = {}
    for i, (uid, original_df) in enumerate(items):
        try:
            single_spec = pd.DataFrame([result_df.iloc[i]])
            single_spec.attrs = original_df.attrs.copy()
            single_spec.attrs["preprocessed"] = True
            preprocessed_dict[uid] = single_spec
        except Exception as e:
            warnings.warn(f"Failed to rebuild spectrum {uid}: {e}", RuntimeWarning, stacklevel=2)

    print(f"   ✓ Successfully preprocessed {len(preprocessed_dict)}/{len(items)} spectra")
    return preprocessed_dict


def preprocess_with_cache(
    spectra_dict: dict[str, pd.DataFrame],
    config: dict[str, Any],
    cache_dir: Path,
    cache_name: str = "preprocessed",
    n_workers: int | None = None,
    force_recompute: bool = False,
) -> dict[str, pd.DataFrame]:
    """Preprocess spectra with automatic caching.

    This function checks for a cached version of the preprocessed spectra
    with the same configuration. If found, loads from cache. Otherwise,
    preprocesses in parallel and saves to cache.

    Parameters
    ----------
    spectra_dict : dict[str, pd.DataFrame]
        Raw spectra to preprocess
    config : dict
        Preprocessing configuration
    cache_dir : Path
        Directory for cache files
    cache_name : str
        Base name for cache file
    n_workers : int or None
        Number of threads for parallel preprocessing
    force_recompute : bool
        If True, ignore cache and recompute

    Returns
    -------
    dict[str, pd.DataFrame]
        Preprocessed spectra
    """
    # Try to load from cache
    preprocessed_dict = None

    if not force_recompute:
        cache_file = find_cache_file(cache_dir, cache_name, config)
        if cache_file:
            preprocessed_dict = load_preprocessed_dict(cache_file, verify_config=config)

    # If no cache or config mismatch, compute
    if preprocessed_dict is None:
        print("\n" + "=" * 70)
        print("No valid cache found - Computing preprocessing...")
        print("=" * 70 + "\n")

        preprocessed_dict = preprocess_spectra_dict_parallel(
            spectra_dict, config, n_workers=n_workers
        )

        # Save to cache
        print("\n" + "=" * 70)
        print("Saving to cache...")
        print("=" * 70 + "\n")
        save_preprocessed_dict(preprocessed_dict, config, cache_dir, cache_name)

    return preprocessed_dict


# =============================================================================
# DATA EXTRACTION FOR ML
# =============================================================================


def extract_identification_data_from_dict(
    spectra_dict: dict[str, pd.DataFrame],
    *,
    substances: list[str],
    feature_type: str = "spectra",
) -> dict[str, Any]:
    """Extract data for binary identification (present/absent).

    Parameters
    ----------
    spectra_dict : dict[str, pd.DataFrame]
        Preprocessed spectra with metadata in .attrs
    substances : list[str]
        List of substances to identify
    feature_type : str
        "spectra" (full spectra) or "peaks" (peak features)

    Returns
    -------
    dict
        Contains: X (features), y_presence (dict substance->labels),
                  uids, states
    """
    X_list = []
    y_presence: dict[str, list[int]] = {sub: [] for sub in substances}
    uids = []
    states = []

    for uid, df in spectra_dict.items():
        attrs = df.attrs
        row = df.iloc[0]

        # Extract features
        if feature_type == "spectra":
            X_sample = row.get("y_preprocessed")
            if X_sample is None:
                continue

        elif feature_type == "peaks":
            # Build feature vector from peak_features
            peak_agg = row.get("peak_features_agg", {})
            peak_wide = row.get("peak_features_wide", {})

            if not peak_agg and not peak_wide:
                continue

            # Combine all numeric features
            features = []
            for val in peak_agg.values():
                if isinstance(val, (int, float)):
                    features.append(val)
            for val in peak_wide.values():
                if isinstance(val, (int, float)):
                    features.append(val)

            if not features:
                continue

            X_sample = np.array(features)
        else:
            raise ValueError(f"Unknown feature_type: {feature_type}")

        # Extract present components
        comp1 = attrs.get("component1")
        comp2 = attrs.get("component2")
        state = attrs.get("state", "")

        components_present = set()
        if comp1:
            components_present.add(comp1)
        if comp2:
            components_present.add(comp2)

        # Create binary labels for each substance
        for substance in substances:
            label = 1 if substance in components_present else 0
            y_presence[substance].append(label)

        X_list.append(X_sample)
        uids.append(uid)
        states.append(state)

    # Convert to arrays
    X = np.vstack(X_list)
    y_presence_arrays = {sub: np.array(y) for sub, y in y_presence.items()}

    return {
        "X": X,
        "y_presence": y_presence_arrays,
        "uids": uids,
        "states": states,
    }


def extract_quantification_data_from_dict(
    spectra_dict: dict[str, pd.DataFrame],
    *,
    substances: list[str],
    feature_type: str = "spectra",
    use_water_normalization: bool = False,
    water_peak_col: str = "p1_area",
) -> dict[str, dict[str, Any]]:
    """Extract data for concentration quantification (regression).

    Parameters
    ----------
    spectra_dict : dict[str, pd.DataFrame]
        Preprocessed spectra with metadata in .attrs
    substances : list[str]
        List of substances to quantify
    feature_type : str
        "spectra" (full spectra) or "peaks" (peak features)
    use_water_normalization : bool
        Whether to normalize by water peak
    water_peak_col : str
        Column name for water peak (if normalizing)

    Returns
    -------
    dict[str, dict]
        For each substance: X, y (concentrations), uids, states
    """
    result: dict[str, dict[str, Any]] = {}

    for substance in substances:
        X_list = []
        y_list = []
        uids = []
        states = []

        for uid, df in spectra_dict.items():
            attrs = df.attrs
            row = df.iloc[0]

            # Get concentration for this substance
            comp1 = attrs.get("component1")
            comp2 = attrs.get("component2")
            conc1 = attrs.get("concentration1_exact")
            conc2 = attrs.get("concentration2_exact")

            concentration = None
            if substance == comp1 and conc1 is not None:
                concentration = float(conc1)
            elif substance == comp2 and conc2 is not None:
                concentration = float(conc2)

            # Skip if substance not present
            if concentration is None or concentration <= 0:
                continue

            # Extract features
            if feature_type == "spectra":
                X_sample = row.get("y_preprocessed")
                if X_sample is None:
                    continue

            elif feature_type == "peaks":
                peak_agg = row.get("peak_features_agg", {})
                peak_wide = row.get("peak_features_wide", {})

                if not peak_agg and not peak_wide:
                    continue

                features = []
                for val in peak_agg.values():
                    if isinstance(val, (int, float)):
                        features.append(val)
                for val in peak_wide.values():
                    if isinstance(val, (int, float)):
                        features.append(val)

                if not features:
                    continue

                X_sample = np.array(features)
            else:
                raise ValueError(f"Unknown feature_type: {feature_type}")

            # Optional water normalization
            if use_water_normalization:
                water_val = row.get(water_peak_col)
                if water_val is not None and water_val > 0:
                    concentration = concentration / float(water_val)
                else:
                    continue

            X_list.append(X_sample)
            y_list.append(concentration)
            uids.append(uid)
            states.append(attrs.get("state", ""))

        if X_list:
            result[substance] = {
                "X": np.vstack(X_list),
                "y": np.array(y_list),
                "uids": uids,
                "states": states,
            }
        else:
            result[substance] = {
                "X": np.array([]),
                "y": np.array([]),
                "uids": [],
                "states": [],
            }

    return result


def print_quantification_data_summary(data: dict[str, dict[str, Any]]) -> None:
    """Print summary of quantification data.

    Parameters
    ----------
    data : dict[str, dict]
        Output from extract_quantification_data_from_dict
    """
    print("\n" + "=" * 70)
    print("QUANTIFICATION DATA SUMMARY")
    print("=" * 70)

    for substance, info in data.items():
        y = info["y"]
        X = info["X"]
        states = info["states"]

        if len(y) == 0:
            print(f"\n{substance}:")
            print("  No data available")
            continue

        print(f"\n{substance}:")
        print(f"  N samples      : {len(y)}")
        print(f"  Concentration range: {y.min():.2f} - {y.max():.2f} g/L")
        print(f"  Mean ± Std     : {y.mean():.2f} ± {y.std():.2f} g/L")
        print(f"  Feature dim    : {X.shape[1]}")

        # Count by state
        state_counts: dict[str, int] = {}
        for s in states:
            state_counts[s] = state_counts.get(s, 0) + 1
        print(f"  States         : {state_counts}")

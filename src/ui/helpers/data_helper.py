from __future__ import annotations

import base64
import hashlib
import re as _re
import tempfile
import warnings
from pathlib import Path
from typing import Any

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from preprocessing.asc_to_preprocess import (
    AscMode,
    _normalize_token,
    _split_concentration_pair,
    _try_parse_concentration_token,
    load_asc_spectrum,
)
from preprocessing.database_to_preprocess import load_db_csv_folder
from ui.helpers.data_cache import DataCache
from ui.ids.training_data_ids import ID_UPLOAD_REMOVE_BTN_TRAINING_DATA

# =========================
# Dataset configuration
# =========================

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
DATA_DIR = BASE_DIR / "data"

DATASETS: dict[str, dict[str, Any]] = {
    "optech_measured_2026-01-28": {
        "label": "Optech — Mesures 2 (2026)",
        "root": DATA_DIR / "raw" / "2026-01-28" / "asc",
        "format": "asc_files",
        "exact_conc_csv": DATA_DIR / "raw" / "2026-01-28" / "exact_aqueous_concentrations.csv",
        "spectra_states": "67 (S, A, A2, L)",
        "classes": "Sulfate d'ammonium (32) – Paracétamol (28) – Urée (24)",
        "n_rep_per_spectrum": "≈ 50",
    },
    "optech_measured_2025-12-11": {
        "label": "Optech — Mesures 1 (2025)",
        "root": DATA_DIR / "raw" / "2025-12-11" / "asc",
        "format": "asc_files",
        "exact_conc_csv": DATA_DIR / "raw" / "2025-12-11" / "exact_aqueous_concentrations.csv",
        "spectra_states": "43 (A, S, V, L)",
        "classes": "Paracétamol (33)",
        "n_rep_per_spectrum": "≈ 50",
    },
    "flanagan_glavin": {
        "label": "Flanagan & Glavin",
        "root": DATA_DIR / "external" / "flanagan_glavin" / "csv",
        "format": "csv_folder",
        "spectra_states": "3510 (L)",
        "type": "Composés chimiques pour le développement d'ingrédients pharmaceutiques actifs",
        "n_classes": 32,
        "n_spectra_per_class": "100—145",
        "n_rep_per_spectrum": 1,
        "defaults": {
            "state": "L",
            "species_from": "name",
        },
    },
    "rruff_reduced": {
        "label": "RRUFF (réduite)",
        "root": DATA_DIR / "external" / "rruff_reduced" / "csv",
        "format": "csv_folder",
        "spectra_states": "386 (S)",
        "type": "Minéraux",
        "n_classes": 10,
        "n_spectra_per_class": "33—49",
        "n_rep_per_spectrum": 1,
        "defaults": {
            "state": "S",
            "species_from": "name",
        },
    },
    "rruff_less_reduced": {
        "label": "RRUFF (moins réduite)",
        "root": DATA_DIR / "external" / "rruff_less_reduced" / "csv",
        "format": "csv_folder",
        "spectra_states": "2276 (S)",
        "type": "Minéraux",
        "n_classes": 143,
        "n_spectra_per_class": "≥ 10",
        "n_rep_per_spectrum": 1,
        "defaults": {
            "state": "S",
            "species_from": "name",
        },
    },
    "sshade": {
        "label": "SSHADE",
        "root": DATA_DIR / "external" / "sshade" / "csv",
        "format": "csv_folder",
        "spectra_states": "65 (S)",
        "type": "Minéraux, à utiliser avec prudence",
        "n_classes": 44,
        "n_spectra_per_class": "1—8",
        "n_rep_per_spectrum": 1,
        "defaults": {
            "state": "S",
            "species_from": "name",
        },
    },
    "optech_preproject_tylenol": {
        "label": "Optech — Tylenol (2025)",
        "root": DATA_DIR / "external" / "optech_preproject" / "asc",
        "format": "asc_files",
        "spectra_states": "13 (S)",
        "classes": "Paracétamol (13)",
        "n_rep_per_spectrum": "≈ 50",
    },
    "optech_preproject_carrots": {
        "label": "Optech — Carottes (2020)",
        "root": DATA_DIR / "external" / "optech_preproject" / "asc",
        "format": "asc_folders",
        "spectra_states": "5 (S)",
        "classes": "Carottes (5)",
        "n_rep_per_spectrum": "≈ 50",
    },
}

# =========================
# Cached loaders
# =========================

_raw_cache = DataCache(cache_dir="data_cache", version="1.0")
_db_folder_memory: dict[str, pd.DataFrame] = {}
_asc_memory: dict[str, pd.DataFrame] = {}
_spectrum_memory: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def load_asc_cached(path: str, mode: AscMode, exact_conc_csv: str | None = None):
    mem_key = f"{path}|{mode}|{exact_conc_csv}"

    if mem_key in _asc_memory:
        return _asc_memory[mem_key]

    cached = _raw_cache.get(path, mode=str(mode), exact_conc_csv=exact_conc_csv)
    if cached is not None:
        _asc_memory[mem_key] = cached
        return cached

    result = load_asc_spectrum(Path(path), mode, exact_conc_csv=exact_conc_csv)
    _raw_cache.set(result, path, mode=str(mode), exact_conc_csv=exact_conc_csv)
    _asc_memory[mem_key] = result
    return result


def load_db_folder_cached(path: str, pattern: str = "*.csv") -> pd.DataFrame:
    if path in _db_folder_memory:
        return _db_folder_memory[path]

    cached = _raw_cache.get(path, mode=pattern)
    if cached is not None:
        _db_folder_memory[path] = cached
        return cached

    result = load_db_csv_folder(Path(path), pattern=pattern)
    _raw_cache.set(result, path, mode=pattern)
    _db_folder_memory[path] = result
    return result


# =========================
# Helpers dataset
# =========================


def _dataset_key_from_label_or_key(dataset_value: str | None) -> str | None:
    """
    Accepte soit une clé de DATASETS, soit un label affiché.
    Retourne toujours la clé si trouvée, sinon None.
    """
    if dataset_value is None:
        return None

    if dataset_value in DATASETS:
        return dataset_value

    for key, cfg in DATASETS.items():
        if cfg.get("label") == dataset_value:
            return key

    return None


def _exact_conc_csv_from_dataset_value(dataset_value: str | None) -> str | None:
    """
    Récupère exact_conc_csv à partir d'une clé OU d'un label dataset.
    """
    dataset_key = _dataset_key_from_label_or_key(dataset_value)
    if dataset_key is None:
        return None

    exact_conc_csv = DATASETS.get(dataset_key, {}).get("exact_conc_csv")
    return str(exact_conc_csv) if exact_conc_csv is not None else None


def _dataset_label_from_dataset_value(dataset_value: str | None) -> str:
    """
    Retourne le label affichable du dataset.
    Si dataset_value est déjà un label inconnu de DATASETS, on le garde.
    """
    dataset_key = _dataset_key_from_label_or_key(dataset_value)
    if dataset_key is not None:
        return DATASETS.get(dataset_key, {}).get("label", dataset_key)

    if dataset_value:
        return dataset_value

    return "Fichiers importés"


# =========================
# Helpers manual upload
# =========================


def _extract_concentrations_from_filename_tokens(
    tokens: list[str],
    component1: str | None,
    component2: str | None,
) -> tuple[float | str | None, float | str | None]:
    """
    Cas standards pris en charge :
    - A_AmSu_30gL
    - A2_Urea_AmSu_120gL_40gL
    - A2_Urea-AmSu_120gL-40gL
    """
    if not tokens:
        return None, None

    normalized_tokens = [_normalize_token(tok) for tok in tokens]
    lower_tokens = [tok.lower() for tok in normalized_tokens]

    c1_name = component1.lower() if component1 else None
    c2_name = component2.lower() if component2 else None

    conc1 = None
    conc2 = None

    # Cas compacté : A2_Urea-AmSu_120gL-40gL
    if component1 is not None and component2 is not None:
        for i, tok in enumerate(lower_tokens[:-1]):
            if tok == f"{c1_name}-{c2_name}" or tok == f"{c2_name}-{c1_name}":
                pair = _split_concentration_pair(normalized_tokens[i + 1])
                if pair is not None:
                    if tok == f"{c1_name}-{c2_name}":
                        return pair[0], pair[1]
                    return pair[1], pair[0]

    # Cas séparé standard : nom d'espèce puis concentration dans le token suivant
    for i, tok in enumerate(lower_tokens):
        if c1_name is not None and tok == c1_name and i + 1 < len(normalized_tokens):
            parsed = _try_parse_concentration_token(normalized_tokens[i + 1])
            if parsed is not None:
                conc1 = parsed

        if c2_name is not None and tok == c2_name and i + 1 < len(normalized_tokens):
            parsed = _try_parse_concentration_token(normalized_tokens[i + 1])
            if parsed is not None:
                conc2 = parsed

    # Cas A2 séparé mais les espèces sont dans l'ordre avant les deux concentrations
    # ex: A2_Urea_AmSu_120gL_40gL
    if conc1 is None and conc2 is None and component1 is not None and component2 is not None:
        for i in range(len(lower_tokens) - 3):
            if lower_tokens[i] == c1_name and lower_tokens[i + 1] == c2_name:
                parsed1 = _try_parse_concentration_token(normalized_tokens[i + 2])
                parsed2 = _try_parse_concentration_token(normalized_tokens[i + 3])
                if parsed1 is not None:
                    conc1 = parsed1
                if parsed2 is not None:
                    conc2 = parsed2
                break

    # Fallback : scan libre de tous les tokens (position-independent)
    # Utile quand la concentration est loin du nom du composant dans le nom de fichier
    # ex: A_Para_P10mW_t1100ms_m3_info_tests_3p2gL
    if conc1 is None and component1 is not None:
        for tok in normalized_tokens:
            parsed = _try_parse_concentration_token(tok)
            if parsed is not None:
                conc1 = parsed
                break

    if conc2 is None and component2 is not None:
        for tok in normalized_tokens:
            parsed = _try_parse_concentration_token(tok)
            if parsed is not None and parsed != conc1:
                conc2 = parsed
                break

    return conc1, conc2


def _inject_uploaded_name_concentrations(df: pd.DataFrame, origin_name: str) -> pd.DataFrame:
    """
    Pour les fichiers importés seulement :
    si le loader n'a pas rempli concentration*_from_name, on tente de les extraire
    directement à partir du nom du fichier.
    """
    meta = dict(df.attrs) if hasattr(df, "attrs") else {}
    tokens = Path(origin_name).stem.split("_")

    component1 = meta.get("component1")
    component2 = meta.get("component2")

    if component1 is None and component2 is None:
        df.attrs = meta
        return df

    conc1_from_name, conc2_from_name = _extract_concentrations_from_filename_tokens(
        tokens=tokens,
        component1=component1,
        component2=component2,
    )

    if meta.get("concentration1_from_name") is None and conc1_from_name is not None:
        meta["concentration1_from_name"] = conc1_from_name

    if meta.get("concentration2_from_name") is None and conc2_from_name is not None:
        meta["concentration2_from_name"] = conc2_from_name

    df.attrs = meta
    return df


# =========================
# Item → metadata (INVARIANT)
# =========================


def item_metadata(item: dict) -> dict[str, Any]:
    """
    Métadonnées normalisées, IDENTIQUES pour ASC et DB.
    """
    return {
        "uid": item["uid"],
        "name": item["name"],
        "dataset": item["dataset"],
        "source": item["source"],
        "aggregation_method": item.get("aggregation_method", None),
        "aggregation_group_size": item.get("aggregation_group_size", None),
        "aggregation_requested_group_size": item.get("aggregation_requested_group_size", None),
        "aggregation_group_index": item.get("aggregation_group_index", None),
        "state": item["state"],
        "species_1": item["species_1"],
        "concentration_1": item["concentration_1"],
        "species_2": item["species_2"],
        "concentration_2": item["concentration_2"],
        "laser_power_mW": item["laser_power_mW"],
        "integration_ms": item["integration_ms"],
        "acquisition_mode": item["acquisition_mode"],
        "n_repetitions": item.get("n_repetitions"),
        "_x_unit": item.get("_x_unit"),
    }


# =========================
# ASC → item (UN SEUL item avec toutes les répétitions)
# =========================


def asc_spectrum_to_item(
    path: str | Path,
    *,
    mode: AscMode,
    dataset_key: str,
) -> dict[str, Any]:
    """
    Retourne UN SEUL item qui représente le fichier/dossier complet.
    Le nombre de répétitions est stocké dans les métadonnées.

    Pour les fichiers sélectionnés depuis un dataset :
    - on privilégie les concentrations exactes du CSV
    - pas de fallback vers le nom
    """

    cfg = DATASETS.get(dataset_key, {})
    dataset_label = cfg.get("label", dataset_key)
    exact_conc_csv = cfg.get("exact_conc_csv")

    df = load_asc_cached(str(path), mode, exact_conc_csv=exact_conc_csv)
    if len(df) == 0:
        return {}

    meta = df.attrs
    path = Path(path).resolve()

    uid = hashlib.sha256(str(path).encode()).hexdigest()[:16]
    n_repetitions = len(df)

    if mode == "single_multicol":
        name = path.stem
    else:
        name = path.name

    return {
        "uid": uid,
        "name": name,
        "dataset": dataset_label,
        "state": meta.get("state"),
        "species_1": meta.get("component1"),
        "concentration_1": meta.get("concentration1_exact"),
        "species_2": meta.get("component2"),
        "concentration_2": meta.get("concentration2_exact"),
        "laser_power_mW": meta.get("laser_power_mW"),
        "integration_ms": meta.get("integration_time_ms"),
        "acquisition_mode": meta.get("acquisition_mode"),
        "n_repetitions": n_repetitions,
        "source": "measurements",
        "_x_unit": "px",
        "_path": str(path),
        "_mode": mode,
    }


# =========================
# DB → items
# =========================


def db_spectra_to_items(folder: str | Path, *, dataset_key: str):
    df = load_db_folder_cached(str(folder))
    cfg = DATASETS.get(dataset_key, {})
    defaults = cfg.get("defaults", {})
    dataset_label = cfg.get("label", dataset_key)

    items = []
    for i, row in df.iterrows():
        uid = hashlib.sha256(f"{folder}:{row['name']}:{i+1:04d}".encode()).hexdigest()[:16]
        species_from_col = defaults.get("species_from")
        species_1_value = row["name"] if species_from_col else None

        items.append(
            {
                "uid": uid,
                "name": row["name"] + f"_{i:04d}",
                "dataset": dataset_label,
                "state": defaults.get("state"),
                "species_1": species_1_value,
                "concentration_1": None,
                "species_2": None,
                "concentration_2": None,
                "laser_power_mW": None,
                "integration_ms": None,
                "acquisition_mode": None,
                "n_repetitions": 1,
                "source": "database",
                "_folder": str(folder),
                "_index": i,
                "_x_unit": "cm^-1",
            }
        )

    return items


# =========================
# Item → spectrum (ASC) - RETOURNE TOUS LES SPECTRES
# =========================


def _load_asc_spectrum_from_item(item: dict):
    """
    Retourne les spectres pour un item ASC.

    - Pour un item normal : tous les spectres.
    - Pour un item agrégé : le bloc agrégé correspondant à aggregation_group_index.

    Retour : x (1D), y_agg (1D), y_all (2D)
    """

    df = load_asc_cached(
        item["_path"],
        item["_mode"],
        exact_conc_csv=_exact_conc_csv_from_dataset_value(item.get("dataset")),
    )

    x = df.iloc[0]["x"]
    y_all = np.stack([row["y"] for _, row in df.iterrows()])

    if "aggregation_method" in item and item.get("aggregation_group_index") is not None:
        method = item["aggregation_method"]
        group_size = item["aggregation_group_size"]
        idx = item["aggregation_group_index"]

        start = idx * group_size
        end = min(start + group_size, y_all.shape[0])
        block = y_all[start:end]

        if method == "mean" or method == "none":
            y_agg = block.mean(axis=0)
        elif method == "median":
            y_agg = np.median(block, axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")

        y_all = block
    else:
        y_agg = y_all[0]

    return x, y_agg, y_all


# =========================
# Item → spectrum (DB)
# =========================


def _load_db_spectrum_from_item(
    item: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pour compatibilité avec ASC, retourne le même format.
    """
    df = load_db_folder_cached(item["_folder"])
    row = df.iloc[item["_index"]]

    x = np.asarray(row["x"])
    y = np.asarray(row["y"])
    y_all = y.reshape(1, -1)

    return x, y, y_all


def load_spectrum_from_item(item: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    uid = item["uid"]
    if uid in _spectrum_memory:
        return _spectrum_memory[uid]

    if item["source"] == "measurements":
        result = _load_asc_spectrum_from_item(item)
    elif item["source"] == "database":
        result = _load_db_spectrum_from_item(item)
    else:
        raise ValueError(f"Unknown item source: {item['source']}")

    _spectrum_memory[uid] = result
    return result


def expand_asc_item_with_aggregation(
    item: dict,
    method: str,
    group_size: int | None,
    drop_remainder: bool = False,
) -> list[dict]:
    """
    Remplace un item original par plusieurs items agrégés.
    Aucune donnée n'est stockée dans l'item.
    """

    display_method = method
    if method == "none":
        method = "mean"
        group_size = 1

    df = load_asc_cached(
        item["_path"],
        item["_mode"],
        exact_conc_csv=_exact_conc_csv_from_dataset_value(item.get("dataset")),
    )
    n_reps = len(df)

    if group_size is None or group_size <= 0 or group_size >= n_reps:
        group_size = n_reps

    n_blocks = (n_reps + group_size - 1) // group_size

    new_items = []
    for idx in range(n_blocks):
        start = idx * group_size
        end = min(start + group_size, n_reps)
        actual_block_size = end - start

        if drop_remainder and actual_block_size < group_size:
            continue

        new_item = item.copy()
        new_item["aggregation_method"] = display_method
        new_item["aggregation_group_size"] = actual_block_size
        new_item["aggregation_requested_group_size"] = group_size
        new_item["aggregation_group_index"] = idx
        new_item["parent_uid"] = item["uid"]

        new_item["uid"] = hashlib.sha256(
            f"{item['uid']}_agg_{method}_{group_size}_{idx}".encode()
        ).hexdigest()[:16]

        new_item["name"] = f"{item['name']}_agg_{method}_{group_size}_#{idx+1}"

        new_items.append(new_item)

    return new_items


def build_raw_spectrum_figure(item: dict, agg_method: str, x_unit: str) -> go.Figure:
    if x_unit == "cm^-1":
        x_unit = "cm⁻¹"

    x, y_agg, y_all = load_spectrum_from_item(item)

    n_reps = y_all.shape[0]
    traces = []

    for i in range(n_reps):
        traces.append(
            go.Scatter(
                x=x,
                y=y_all[i],
                mode="lines",
                line=dict(width=1, color="rgba(100, 150, 200, 0.4)"),
                showlegend=(i == 0 and n_reps > 1),
                name="Répétitions",
                hoverinfo="skip",
            )
        )

    mapped_method = {"mean": "Moyenne", "median": "Médiane"}

    traces.append(
        go.Scatter(
            x=x,
            y=y_agg,
            mode="lines",
            line=dict(width=2, color="black"),
            showlegend=n_reps > 1,
            name=mapped_method.get(agg_method, "Spectre"),
        )
    )

    fig = go.Figure(
        data=traces,
        layout=go.Layout(
            title={"text": "Spectre brut", "x": 0.5, "xanchor": "center"},
            xaxis_title=f"Déplacement Raman ({x_unit})",
            yaxis_title="Intensité (u.a.)",
            height=420,
            showlegend=(n_reps > 1),
            legend=dict(x=0.02, y=0.98, bgcolor="rgba(255,255,255,0.8)"),
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis=dict(
                gridcolor="rgba(200,200,200,0.3)",
                showline=True,
                linewidth=1,
                linecolor="black",
            ),
            yaxis=dict(
                gridcolor="rgba(200,200,200,0.3)",
                showline=True,
                linewidth=1,
                linecolor="black",
            ),
        ),
    )

    fig.update_layout(margin=dict(l=0, r=0, t=50, b=20))
    return fig


# =========================
# Helpers - uploaded ASC -> items
# =========================


def asc_dataframe_to_item(
    df: pd.DataFrame,
    *,
    origin_name: str,
    dataset_label: str,
    source: str = "measurements",
    uid_seed: str | None = None,
    path_for_reload: str | None = None,
    mode: AscMode = "single_multicol",
    x_unit: str = "px",
) -> dict[str, Any]:
    """
    Construit un item au FORMAT INVARIANT à partir d'un DataFrame ASC déjà chargé.
    """
    if len(df) == 0:
        return {}

    meta = df.attrs if hasattr(df, "attrs") else {}
    n_repetitions = len(df)

    if uid_seed is None:
        uid_seed = f"{dataset_label}|{origin_name}|{n_repetitions}"

    uid = hashlib.sha256(uid_seed.encode()).hexdigest()[:16]

    item = {
        "uid": uid,
        "name": origin_name,
        "dataset": dataset_label,
        "state": meta.get("state"),
        "species_1": meta.get("component1"),
        "concentration_1": (
            meta.get("concentration1_exact")
            if meta.get("concentration1_exact") is not None
            else meta.get("concentration1_from_name")
        ),
        "species_2": meta.get("component2"),
        "concentration_2": (
            meta.get("concentration2_exact")
            if meta.get("concentration2_exact") is not None
            else meta.get("concentration2_from_name")
        ),
        "laser_power_mW": meta.get("laser_power_mW"),
        "integration_ms": meta.get("integration_time_ms"),
        "acquisition_mode": meta.get("acquisition_mode"),
        "n_repetitions": n_repetitions,
        "source": source,
        "_x_unit": x_unit,
    }

    if path_for_reload is not None:
        item["_path"] = path_for_reload
        item["_mode"] = mode

    return item


def uploaded_asc_bytes_to_item(
    file_bytes: bytes,
    *,
    filename: str,
    dataset_value: str | None = None,
    keep_temp_file: bool = True,
) -> dict[str, Any]:
    """
    Charge un fichier .asc reçu depuis l'interface et le convertit en item invariant.

    Pour les imports :
    - pas de CSV exact
    - on veut récupérer automatiquement la concentration depuis le nom
    """
    suffix = Path(filename).suffix if Path(filename).suffix else ".asc"
    stem = Path(filename).stem

    dataset_label = "Import"
    exact_conc_csv = None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / filename
        tmp_path.write_bytes(file_bytes)

        df = load_asc_spectrum(
            tmp_path,
            mode="single_multicol",
            exact_conc_csv=exact_conc_csv,
        )

        if len(df) == 0:
            return {}

        df = _inject_uploaded_name_concentrations(df, filename)

        if keep_temp_file:
            persistent_dir = Path(tempfile.gettempdir()) / "ramanai_uploaded_asc"
            persistent_dir.mkdir(parents=True, exist_ok=True)

            uid_seed = f"{dataset_label}|{filename}|{len(file_bytes)}"
            stable_prefix = hashlib.sha256(uid_seed.encode()).hexdigest()[:16]
            persistent_path = persistent_dir / f"{stable_prefix}_{stem}{suffix}"
            persistent_path.write_bytes(file_bytes)

            reload_path = str(persistent_path)
        else:
            reload_path = None

        return asc_dataframe_to_item(
            df,
            origin_name=stem,
            dataset_label=dataset_label,
            source="measurements",
            uid_seed=f"{dataset_label}|{filename}|upload",
            path_for_reload=reload_path,
            mode="single_multicol",
            x_unit="px",
        )


def uploaded_asc_contents_to_item(
    content: str,
    *,
    filename: str,
    dataset_value: str | None = None,
    keep_temp_file: bool = True,
) -> dict[str, Any]:
    """
    Variante pratique pour le contenu base64 provenant directement de dcc.Upload.
    """
    if "," not in content:
        raise ValueError(f"Contenu upload invalide pour {filename}")

    _, b64_data = content.split(",", 1)
    file_bytes = base64.b64decode(b64_data)

    return uploaded_asc_bytes_to_item(
        file_bytes,
        filename=filename,
        dataset_value=dataset_value,
        keep_temp_file=keep_temp_file,
    )


def _shorten_exc(exc: Exception) -> str:
    """Traduit les exceptions d'importation connues en messages courts en français."""
    msg = str(exc)
    m = _re.match(r"Could not find state token in tokens=(\[.*?\])", msg)
    if m:
        return f"état (S, A, A2, L, V) manquant dans le nom de fichier {m.group(1)}"
    return msg


def uploaded_asc_batch_to_items(
    contents: list[str] | None,
    filenames: list[str] | None,
    *,
    dataset_value: str | None = None,
    keep_temp_file: bool = True,
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """
    Convertit une liste de fichiers uploadés en items invariants.
    Retourne :
    - items valides
    - messages de statut : liste de (message, status) où status ∈ {"ok", "warning", "error"}
      Un fichier chargé avec succès mais ayant des warnings produit deux entrées :
      une "ok" et une ou plusieurs "warning".
    """
    if not contents or not filenames:
        return [], [("Aucun fichier fourni.", "error")]

    items: list[dict[str, Any]] = []
    messages: list[tuple[str, str]] = []

    for content, filename in zip(contents, filenames):
        if not filename.lower().endswith(".asc"):
            messages.append((f"{filename} : extension non supportée.", "error"))
            continue

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                item = uploaded_asc_contents_to_item(
                    content,
                    filename=filename,
                    dataset_value=dataset_value,
                    keep_temp_file=keep_temp_file,
                )

            if item:
                items.append(item)
                n_rep = item.get("n_repetitions", 0)
                messages.append((f"{filename} ({n_rep} répétitions)", "ok"))
                for w in caught:
                    messages.append((str(w.message), "warning"))
            else:
                messages.append((f"{filename} : fichier vide.", "error"))
                for w in caught:
                    messages.append((str(w.message), "warning"))
        except Exception as exc:
            messages.append((f"{filename} : erreur d'importation ({_shorten_exc(exc)}).", "error"))

    return items, messages


def _build_upload_status(items: list[dict]) -> Any:
    if not items:
        return "Aucun fichier téléchargé pour l'instant."

    rows = []
    for i, item in enumerate(items):
        rows.append(
            dbc.ListGroupItem(
                dbc.Row(
                    [
                        dbc.Col(f"✅ {item['filename']}", className="d-flex align-items-center"),
                        dbc.Col(
                            dbc.Button(
                                "✕",
                                id={"type": ID_UPLOAD_REMOVE_BTN_TRAINING_DATA, "index": i},
                                size="sm",
                                color="link",
                                className="text-danger p-0",
                            ),
                            width="auto",
                        ),
                    ],
                    className="g-0 align-items-center",
                ),
                className="py-1 px-2",
            )
        )

    return dbc.ListGroup(rows, flush=True)


def uploaded_asc_batch_to_metadata(
    contents: list[str] | None,
    filenames: list[str] | None,
) -> tuple[list[dict[str, Any]], list[tuple[str, bool]]]:
    """
    Validation légère des fichiers uploadés : vérifie seulement l'extension
    et stocke le contenu base64 brut. Aucun parsing ASC effectué ici.
    Retourne :
    - metadata_items : liste de {filename, content} pour parsing différé
    - messages de statut : liste de (message, succès)
    """
    if not contents or not filenames:
        return [], [("Aucun fichier fourni.", False)]

    metadata_items: list[dict[str, Any]] = []
    messages: list[tuple[str, bool]] = []

    for content, filename in zip(contents, filenames):
        if not filename.lower().endswith(".asc"):
            messages.append((f"{filename} : extension non supportée.", False))
            continue

        metadata_items.append({"filename": filename, "content": content})
        messages.append((f"{filename}", True))

    return metadata_items, messages

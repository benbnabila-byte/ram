from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd


def make_training_uid(batch_uid: str, preproc_config: dict, ai_config: dict) -> str:
    payload = json.dumps(
        {"batch_uid": batch_uid, "ai_config": ai_config},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# Extraction X commune
# ─────────────────────────────────────────────────────────────────────────────


def _get_X(
    preproc_df: pd.DataFrame, data_type: str, valid_uids: set[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Extrait la matrice X et la liste des uids depuis le DataFrame prétraité."""
    column_map = {
        "raw": "y_raw",
        "preprocessed": "y_preprocessed",
        "features": "peak_features_agg",
    }
    x_col = column_map.get(data_type, "y_preprocessed")

    if x_col not in preproc_df.columns:
        raise ValueError(
            f"Colonne '{x_col}' introuvable dans le DataFrame prétraité."
            + (
                " Assurez-vous que le prétraitement a été lancé avec les features activées."
                if data_type == "features"
                else ""
            )
        )

    if valid_uids is not None:
        preproc_df = preproc_df[preproc_df["uid"].isin(valid_uids)]

    uids = preproc_df["uid"].tolist()
    rows_x = preproc_df[x_col].tolist()

    if data_type == "features":
        X_list = []
        for r in rows_x:
            if isinstance(r, dict):
                features = [v for v in r.values() if isinstance(v, (int, float))]
            else:
                features = list(np.asarray(r, dtype=np.float64))
            X_list.append(np.array(features, dtype=np.float64))
        X = np.vstack(X_list)
    else:
        X = np.vstack([np.asarray(r, dtype=np.float64) for r in rows_x])

    return X, uids


def _check_uids(uids: list[str], item_by_uid: dict) -> None:
    missing = [u for u in uids if u not in item_by_uid]
    if missing:
        raise ValueError(f"{len(missing)} uid(s) introuvables dans table_data : {missing[:3]}...")


# ─────────────────────────────────────────────────────────────────────────────
# Classification multi-classe
# ─────────────────────────────────────────────────────────────────────────────


def extract_Xy_classification(
    preproc_df: pd.DataFrame,
    data_type: str,
    table_data: list[dict],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    item_by_uid = {item["uid"]: item for item in table_data}
    X, uids = _get_X(preproc_df, data_type, valid_uids=set(item_by_uid.keys()))
    _check_uids(uids, item_by_uid)
    items = [item_by_uid[uid] for uid in uids]
    y = _build_y_classification(items)
    return X, y, uids


# ─────────────────────────────────────────────────────────────────────────────
# Quantification
# ─────────────────────────────────────────────────────────────────────────────


def extract_Xy_quantification(
    preproc_df: pd.DataFrame,
    data_type: str,
    table_data: list[dict],
) -> dict:
    item_by_uid = {item["uid"]: item for item in table_data}
    X_global, uids = _get_X(preproc_df, data_type, valid_uids=set(item_by_uid.keys()))
    _check_uids(uids, item_by_uid)
    items = [item_by_uid[uid] for uid in uids]
    substances = _detect_substances(items)

    by_substance = {}
    for substance in substances:
        y_presence = []
        X_reg_list = []
        y_reg_list = []
        uids_reg = []

        for i, item in enumerate(items):
            comp1 = item["species_1"]
            comp2 = item["species_2"]
            conc1 = item["concentration_1"]
            conc2 = item["concentration_2"]

            present = substance in (comp1, comp2)
            y_presence.append(1 if present else 0)

            concentration = None
            if substance == comp1 and conc1 is not None:
                concentration = float(conc1)
            elif substance == comp2 and conc2 is not None:
                concentration = float(conc2)

            if concentration is not None and concentration > 0:
                X_reg_list.append(X_global[i])
                y_reg_list.append(concentration)
                uids_reg.append(uids[i])

        by_substance[substance] = {
            "y_presence": np.array(y_presence, dtype=int),
            "X_reg": np.vstack(X_reg_list) if X_reg_list else np.empty((0, X_global.shape[1])),
            "y_reg": np.array(y_reg_list, dtype=np.float64),
            "uids_reg": uids_reg,
        }

    return {
        "X_global": X_global,
        "uids": uids,
        "substances": substances,
        "by_substance": by_substance,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _build_y_classification(items: list[dict]) -> np.ndarray:
    labels = []
    for item in items:
        s1 = item["species_1"] or "unknown"
        s2 = item["species_2"]
        label = "+".join(sorted([s1, s2])) if s2 else s1
        labels.append(label)
    return np.array(labels)


def _build_y_regression(items: list[dict]) -> tuple[np.ndarray, list[str]]:
    has_c2 = any(item["concentration_2"] is not None for item in items)

    rows = []
    for item in items:
        c1 = item["concentration_1"]
        if c1 is None:
            raise ValueError(
                f"concentration_1 est None pour uid={item['uid']} ({item['name']}). "
                "La régression nécessite des concentrations connues."
            )
        row = [float(c1)]
        if has_c2:
            c2 = item["concentration_2"]
            row.append(float(c2) if c2 is not None else 0.0)
        rows.append(row)

    y = np.array(rows, dtype=np.float64)

    targets = [items[0]["species_1"]]
    if has_c2:
        species_2_name = next(
            (item["species_2"] for item in items if item["species_2"] is not None),
            "species_2",
        )
        targets.append(species_2_name)

    return y, targets


def _detect_substances(items: list[dict]) -> list[str]:
    seen = {}
    for item in items:
        if item["species_1"]:
            seen[item["species_1"]] = True
        if item["species_2"]:
            seen[item["species_2"]] = True
    return list(seen.keys())


# Compatibilité ascendante
def extract_Xy(
    preproc_df: pd.DataFrame,
    data_type: str,
    table_data: list[dict],
    is_regression: bool,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str] | None]:
    item_by_uid = {item["uid"]: item for item in table_data}
    X, uids = _get_X(preproc_df, data_type, valid_uids=set(item_by_uid.keys()))
    _check_uids(uids, item_by_uid)
    items = [item_by_uid[uid] for uid in uids]

    if is_regression:
        mask = [item["concentration_1"] is not None for item in items]
        X = X[mask]
        items = [item for item, m in zip(items, mask) if m]
        uids = [uid for uid, m in zip(uids, mask) if m]
        y, reg_targets = _build_y_regression(items)
    else:
        y = _build_y_classification(items)
        reg_targets = None

    return X, y, uids, reg_targets

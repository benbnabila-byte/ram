import hashlib
import json
import pickle
from pathlib import Path

import pandas as pd


class PreprocessedCache:
    def __init__(self, cache_dir="preprocessed_cache", version="1.0"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.version = version

    def _make_key(self, uid: str, config: dict) -> str:
        payload = {
            "uid": uid,
            "config": config,
            "version": self.version,
        }
        raw = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.pkl"

    def load_one(self, uid: str, config: dict) -> dict | None:
        """Charge un seul résultat depuis le cache."""
        key = self._make_key(uid, config)
        path = self._path(key)
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)
        return None

    def save_one(
        self, uid: str, config: dict, result: dict, columns_to_keep: list[str] | None = None
    ) -> None:
        """Sauvegarde un seul résultat dans le cache."""
        key = self._make_key(uid, config)
        path = self._path(key)
        if columns_to_keep is not None:
            result = {k: v for k, v in result.items() if k in columns_to_keep}
        with open(path, "wb") as f:
            pickle.dump(result, f)

    def load_batch(
        self,
        items: list[dict],
        config_by_dataset: dict[str, dict],
    ) -> pd.DataFrame | None:
        """
        Tente de charger tous les résultats d'un batch depuis le cache.
        Retourne un DataFrame si tous les items sont en cache, None sinon.
        """
        if not items or not config_by_dataset:
            return None
        rows = []
        for item in items:
            uid = item["uid"]
            dataset = item.get("dataset", "")
            cfg = config_by_dataset.get(dataset, next(iter(config_by_dataset.values())))
            result = self.load_one(uid, cfg)
            if result is None:
                return None  # Un seul manquant → batch incomplet
            rows.append(result)
        return pd.DataFrame(rows)

    def get_available_columns(
        self,
        items: list[dict],
        config_by_dataset: dict[str, dict],
    ) -> set[str]:
        """Charge seulement le premier item pour détecter les colonnes disponibles."""
        if not items or not config_by_dataset:
            return set()
        item = items[0]
        dataset = item.get("dataset", "")
        cfg = config_by_dataset.get(dataset, next(iter(config_by_dataset.values())))
        result = self.load_one(item["uid"], cfg)
        if result is None:
            return set()
        return set(result.keys())

    def save_batch(
        self,
        result_df: pd.DataFrame,
        config_by_dataset: dict[str, dict],
        items: list[dict],
        columns_to_keep: list[str] | None = None,
    ) -> None:
        """Sauvegarde chaque résultat individuellement."""
        uid_to_dataset = {item["uid"]: item.get("dataset", "") for item in items}
        for _, row in result_df.iterrows():
            uid = row["uid"]
            dataset = uid_to_dataset.get(uid, "")
            cfg = config_by_dataset.get(dataset, next(iter(config_by_dataset.values())))
            self.save_one(uid, cfg, row.to_dict(), columns_to_keep)

    def split_cached(
        self,
        items: list[dict],
        config_by_dataset: dict[str, dict],
    ) -> tuple[list[dict], list[dict]]:
        """
        Retourne (cached_rows, missing_items).
        cached_rows : liste de dicts résultats déjà en cache
        missing_items : liste d'items à prétraiter
        """
        cached_rows = []
        missing_items = []
        for item in items:
            uid = item["uid"]
            dataset = item.get("dataset", "")
            cfg = config_by_dataset.get(dataset, next(iter(config_by_dataset.values())))
            result = self.load_one(uid, cfg)
            if result is not None:
                cached_rows.append(result)
            else:
                missing_items.append(item)
        return cached_rows, missing_items

from __future__ import annotations

import hashlib
import json
import pickle
from datetime import datetime
from pathlib import Path


class TrainingCache:
    """
    Cache des modèles entraînés.

    Chaque entrée = deux fichiers partageant la même clé SHA-256 :
      {key}.json  — métadonnées légères (date, configs, métriques) — scan rapide
      {key}.pkl   — objets modèles uniquement {"model_clf": ..., "model_reg": ...}

    Clé = hash(training_uid + version).
    """

    def __init__(self, cache_dir: str = "training_cache", version: str = "2.0") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.version = version

    def _make_key(self, training_uid: str) -> str:
        payload = json.dumps(
            {"training_uid": training_uid, "version": self.version}, sort_keys=True
        ).encode()
        return hashlib.sha256(payload).hexdigest()

    def _json_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _pkl_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.pkl"

    @staticmethod
    def _extract_models(result: dict) -> dict:
        """
        Toujours {"model_clf": ..., "model_reg": ...}.
        Pour la quantification, model_clf et model_reg sont des dicts
        {substance: model_object}.
        """
        mode = result.get("mode", "classification")

        if mode == "quantification":
            model_clf = {}
            model_reg_dict: dict = {}
            for substance, sub in result.get("models", {}).items():
                model_clf[substance] = (sub.get("identifier") or {}).get("model")
                q = sub.get("quantifier")
                model_reg_dict[substance] = q.get("model") if q is not None else None

            model_reg: dict | None = (
                None if all(v is None for v in model_reg_dict.values()) else model_reg_dict
            )
            return {"model_clf": model_clf, "model_reg": model_reg}

        else:
            return {
                "model_clf": result.get("model"),
                "model_reg": None,
            }

    @staticmethod
    def _extract_metrics(result: dict) -> dict:
        mode = result.get("mode", "classification")

        if mode == "quantification":
            models_metrics = {}
            for substance, sub in result.get("models", {}).items():
                models_metrics[substance] = {
                    "identifier": {
                        k: v for k, v in (sub.get("identifier") or {}).items() if k != "model"
                    },
                    "quantifier": (
                        {k: v for k, v in sub["quantifier"].items() if k != "model"}
                        if sub.get("quantifier") is not None
                        else None
                    ),
                }
            return {
                "mode": "quantification",
                "model_name": result.get("model_name"),
                "id_model_name": result.get("id_model_name"),
                "meta": result.get("meta", {}),
                "models": models_metrics,
            }
        else:
            return {
                "mode": "classification",
                "model_name": result.get("model_name"),
                "meta": result.get("meta", {}),
                "metrics": result.get("metrics", {}),
            }

    def save(
        self,
        training_uid: str,
        result: dict,
        ai_config: dict | None = None,
        preproc_config: dict | None = None,
        table_data: list[dict] | None = None,
    ) -> None:
        key = self._make_key(training_uid)

        models = self._extract_models(result)
        with open(self._pkl_path(key), "wb") as f:
            pickle.dump(models, f)

        metrics = self._extract_metrics(result)
        meta = {
            "training_uid": training_uid,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "ai_config": ai_config or {},
            "preproc_config": preproc_config or {},
            "table_data": table_data or [],
            "metrics": metrics,
        }
        with open(self._json_path(key), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def load_meta(self, training_uid: str) -> dict | None:
        """Charge uniquement les métadonnées JSON (rapide, pas de modèle)."""
        path = self._json_path(self._make_key(training_uid))
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return None

    def load_model(self, training_uid: str) -> dict | None:
        """Charge uniquement les objets modèles PKL (appelé à Verrouiller)."""
        path = self._pkl_path(self._make_key(training_uid))
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)
        return None

    def load(self, training_uid: str) -> dict | None:
        """
        Compatibilité ascendante : charge meta + models et les fusionne.
        Préférer load_meta() / load_model() séparément.
        """
        meta = self.load_meta(training_uid)
        models = self.load_model(training_uid)
        if meta is None:
            return None
        metrics = meta.get("metrics", {})
        return {**meta, **metrics, "models_pkl": models}

    def scan_all(self) -> list[dict]:
        """
        Scanne le répertoire cache et retourne la liste des métadonnées
        de tous les modèles enregistrés, triés du plus récent au plus ancien.
        Lit uniquement les .json — pas de déchargement de pickle.
        """
        entries = []
        for json_path in self.cache_dir.glob("*.json"):
            pkl_path = json_path.with_suffix(".pkl")
            if not pkl_path.exists():
                continue
            try:
                with open(json_path, encoding="utf-8") as f:
                    meta = json.load(f)
                meta["_key"] = json_path.stem
                entries.append(meta)
            except Exception:
                continue

        entries.sort(key=lambda e: e.get("saved_at", ""), reverse=True)
        return entries

    def load_meta_by_key(self, key: str) -> dict | None:
        """Charge les métadonnées directement par clé de fichier (depuis scan_all)."""
        path = self._json_path(key)
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return None

    def load_model_by_key(self, key: str) -> dict | None:
        """Charge les objets modèles directement par clé de fichier."""
        path = self._pkl_path(key)
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)
        return None

    def delete_by_key(self, key: str) -> None:
        """Supprime une entrée (json + pkl) par clé."""
        for path in (self._json_path(key), self._pkl_path(key)):
            if path.exists():
                path.unlink()

    def exists(self, training_uid: str) -> bool:
        key = self._make_key(training_uid)
        return self._json_path(key).exists() and self._pkl_path(key).exists()

    def update_model_to_full(self, training_uid: str, result: dict) -> None:
        """
        Remplace seulement le PKL par le modèle 100% — garde le JSON (métriques 80/20) intact,
        en ajoutant seulement le flag full_data=True.
        """
        key = self._make_key(training_uid)

        # Mettre à jour le PKL avec le nouveau modèle
        models = self._extract_models(result)
        with open(self._pkl_path(key), "wb") as f:
            pickle.dump(models, f)

        # Mettre à jour seulement le flag full_data dans le JSON
        json_path = self._json_path(key)
        if json_path.exists():
            with open(json_path, encoding="utf-8") as f:
                meta = json.load(f)
            meta["full_data"] = True
            meta["full_data_saved_at"] = datetime.now().isoformat(timespec="seconds")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

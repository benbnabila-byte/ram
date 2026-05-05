import hashlib
import json
import pickle
from pathlib import Path


class DataCache:
    """
    Cache persistant sur disque pour les DataFrames bruts (ASC et DB).

    La clé est construite à partir des mêmes arguments que l'ancien lru_cache :
      - path (str)
      - mode (str|None)
      - exact_conc_csv (str|None)

    Cela garantit une correspondance exacte avec le comportement précédent.
    """

    def __init__(self, cache_dir: str = "data_cache", version: str = "1.0"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.version = version

    def _make_key(self, path: str, mode: str | None, exact_conc_csv: str | None) -> str:
        payload = {
            "path": str(path),
            "mode": mode,
            "exact_conc_csv": str(exact_conc_csv) if exact_conc_csv is not None else None,
            "version": self.version,
        }
        raw = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.pkl"

    def get(self, path: str, mode: str | None = None, exact_conc_csv: str | None = None):
        key = self._make_key(path, mode, exact_conc_csv)
        cache_path = self._cache_path(key)
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                return pickle.load(f)
        return None

    def set(self, data, path: str, mode: str | None = None, exact_conc_csv: str | None = None):
        key = self._make_key(path, mode, exact_conc_csv)
        cache_path = self._cache_path(key)
        with open(cache_path, "wb") as f:
            pickle.dump(data, f)

    def invalidate(self, path: str, mode: str | None = None, exact_conc_csv: str | None = None):
        """Supprime une entrée spécifique du cache."""
        key = self._make_key(path, mode, exact_conc_csv)
        cache_path = self._cache_path(key)
        if cache_path.exists():
            cache_path.unlink()

    def clear(self):
        """Vide tout le cache disque."""
        for f in self.cache_dir.glob("*.pkl"):
            f.unlink()

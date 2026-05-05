import traceback
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Event, Value
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ui.helpers.data_helper import load_spectrum_from_item
from ui.helpers.preproc_manager_helper import (
    build_configs_by_dataset,
    make_batch_uid,
    preprocess_items_to_df,
)


class PreprocessingManager:
    def __init__(self) -> None:
        self._thread_executor = ThreadPoolExecutor(max_workers=1)

        self.future = None

        self.progress_counter: Synchronized | None = None
        self.stop_event: MpEvent | None = None

        self.table_data: list[dict] | None = None
        self.config: dict | None = None
        self.batch_uid: str | None = None

        self.preloaded: (
            list[
                tuple[
                    str,
                    NDArray[np.float64],
                    NDArray[np.float64],
                    str,
                    dict[str, Any],
                ]
            ]
            | None
        ) = None

        self._completed: bool = False

        self._cached_result = None
        self._n_cached = 0

        self._from_cache = False

        self._table_data_quant_multi: list[dict] | None = None
        self._table_data_quant_1classe: dict[str, list[dict]] | None = None

    @property
    def table_data_quant_multi(self) -> list[dict]:
        """Spectres A et A2 avec concentration_1 — calculé une seule fois."""
        if self._table_data_quant_multi is None:
            self._table_data_quant_multi = [
                item
                for item in (self.table_data or [])
                if item.get("state") in ("A", "A2") and item.get("concentration_1") is not None
            ]
        return self._table_data_quant_multi

    @property
    def table_data_quant_1classe(self) -> dict[str, list[dict]]:
        """Par substance : spectres A avec concentration — calculé une seule fois."""
        if self._table_data_quant_1classe is None:
            groups: dict[str, list[dict]] = {}
            for item in self.table_data or []:
                if item.get("state") != "A":
                    continue
                for species_key, conc_key in [
                    ("species_1", "concentration_1"),
                    ("species_2", "concentration_2"),
                ]:
                    s = item.get(species_key)
                    if s and item.get(conc_key) is not None:
                        groups.setdefault(s, []).append(item)
            self._table_data_quant_1classe = groups
        return self._table_data_quant_1classe

    def prepare(self, table_data: list[dict], config: dict):
        self._completed = False
        self.table_data = table_data
        self.config = config
        self.batch_uid = make_batch_uid(table_data, config) if table_data else None

        self._table_data_quant_multi = None
        self._table_data_quant_1classe = None

        if not table_data:
            self.preloaded = []
            self.progress_counter = Value("i", 0)
            self.stop_event = Event()
            self.future = None
            return

        self.config_by_dataset = build_configs_by_dataset(table_data, config)
        self.preloaded = [
            (
                item["uid"],
                *load_spectrum_from_item(item)[:2],
                item.get("_x_unit", "px"),
                self.config_by_dataset.get(
                    item.get("dataset", ""), next(iter(self.config_by_dataset.values()))
                ),
            )
            for item in table_data
        ]

        self.progress_counter = Value("i", 0)
        self.stop_event = Event()
        self.future = None

    def prepare_missing(self, table_data: list[dict], missing_items: list[dict], config: dict):
        """Prépare seulement les items manquants du cache."""
        self._completed = False
        self.preloaded = [
            (
                item["uid"],
                *load_spectrum_from_item(item)[:2],
                item.get("_x_unit", "px"),
                self.config_by_dataset.get(
                    item.get("dataset", ""), next(iter(self.config_by_dataset.values()))
                ),
            )
            for item in missing_items
        ]
        self.progress_counter = Value("i", 0)
        self.stop_event = Event()
        self.future = None
        # Dans prepare_missing
        self._n_cached = len(table_data) - len(missing_items)

    def begin(self):
        if self.progress_counter is None or self.stop_event is None:
            raise RuntimeError("PreprocessingManager not initialized")

        self.stop_event.clear()
        self.progress_counter.value = 0

        self.future = self._thread_executor.submit(
            preprocess_items_to_df,
            self.preloaded,
            self.progress_counter,
            self.stop_event,
        )

    def stop(self):
        if self.stop_event:
            self.stop_event.set()

    def is_done(self):
        return self.future is not None and self.future.done()

    def get_result_once(self):
        if self.future is None or not self.future.done():
            return None
        try:
            result = self.future.result()
            self.future = None
            self._completed = True
            return result
        except Exception as e:
            print(f"[PreprocessingManager] get_result_once failed: {e}")
            traceback.print_exc()
            self.future = None
            self._completed = False
            return None

    def shutdown(self):
        """À appeler à la fermeture de l'app uniquement."""
        self._thread_executor.shutdown(wait=False)

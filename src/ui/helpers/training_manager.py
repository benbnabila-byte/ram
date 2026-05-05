from __future__ import annotations

import sys
import traceback
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock

import pandas as pd

from ui.helpers.training_manager_helper import make_training_uid
from ui.helpers.training_runners import run_training


class _LogCapture:
    def __init__(self, cb):
        self._cb = cb

    def write(self, msg):
        if msg.strip():
            self._cb(msg.rstrip())

    def flush(self):
        pass


class TrainingManager:
    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.future: Future[dict] | None = None
        self.preproc_df: pd.DataFrame | None = None
        self.preproc_config: dict | None = None
        self.ai_config: dict | None = None
        self.batch_uid: str | None = None
        self.training_uid: str | None = None
        self.table_data: list[dict] | None = None
        self._completed: bool = False
        self._log_buffer: list[str] = []
        self._log_lock = Lock()

    def _append_log(self, msg):
        with self._log_lock:
            self._log_buffer.append(msg)

    def get_logs(self) -> list[str]:
        with self._log_lock:
            return list(self._log_buffer)

    def _run_and_capture(self, preproc_df, ai_config, table_data, full_data: bool = False):
        old_out, old_err = sys.stdout, sys.stderr
        cap = _LogCapture(self._append_log)
        sys.stdout = sys.stderr = cap
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = run_training(preproc_df, ai_config, table_data, full_data=full_data)
            for w in caught:
                self._append_log(f"[WARNING] {w.category.__name__}: {w.message}")
            return result
        except Exception:
            print(f"[ERREUR] {type(sys.exc_info()[1]).__name__}: {sys.exc_info()[1]}")
            return None
        finally:
            sys.stdout, sys.stderr = old_out, old_err

    def prepare(self, preproc_df, batch_uid, preproc_config, ai_config, table_data) -> None:
        self._completed = False
        self.future = None
        self.preproc_df = preproc_df
        self.preproc_config = preproc_config
        self.ai_config = ai_config
        self.batch_uid = batch_uid
        self.table_data = table_data
        self.training_uid = make_training_uid(batch_uid, preproc_config, ai_config)

    def begin(self, full_data: bool = False) -> None:
        if self.preproc_df is None or self.ai_config is None or self.table_data is None:
            raise RuntimeError("TrainingManager.prepare() non appelé.")

        self._log_buffer.clear()
        self.future = self._executor.submit(
            self._run_and_capture, self.preproc_df, self.ai_config, self.table_data, full_data
        )

    def is_done(self) -> bool:
        return self.future is not None and self.future.done()

    def get_result_once(self) -> dict | None:
        if self.future is None or not self.future.done():
            return None
        try:
            result = self.future.result()
            self.future = None
            self._completed = True
            return result
        except Exception as e:
            print(f"[TrainingManager] get_result_once failed: {e}")
            traceback.print_exc()
            self.future = None
            self._completed = False
            return None

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

# preproc_manager_helper.py
import copy
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from preprocessing.raman_preprocess_pipeline import RamanPreprocessPipeline

_worker_pipe: RamanPreprocessPipeline | None = None


def make_batch_uid(table_data, config: dict | None = None) -> str:
    uids = sorted(item["uid"] for item in table_data)
    base_str = "".join(uids)
    if config is not None:
        base_str += json.dumps(config, sort_keys=True)
    return hashlib.sha256(base_str.encode()).hexdigest()


def _optimal_workers(n_items: int, features_enabled: bool = False) -> int:
    cpu = os.cpu_count() or 8
    MAX_WORKERS = min(8, cpu)

    if n_items < 10:
        base = 1
    elif n_items < 25:
        base = 2
    elif n_items < 50:
        base = 3
    elif n_items < 100:
        base = 4
    elif n_items < 250:
        base = 5
    elif n_items < 500:
        base = 6
    elif n_items < 750:
        base = 7
    else:
        base = 8

    if features_enabled:
        if base in (3, 4):
            base += 1
        elif base in (5, 6, 7):
            base += 2

    return min(base, MAX_WORKERS)


def _init_worker(config: dict):
    global _worker_pipe
    _worker_pipe = RamanPreprocessPipeline(config=config)


def _process_item(args: tuple) -> dict:
    global _worker_pipe
    assert _worker_pipe is not None
    uid, x, y, x_unit = args
    res = _worker_pipe.run(x, y, x_unit=x_unit)
    res["uid"] = uid
    return res


def preprocess_items_to_df(
    preloaded: list[tuple],
    progress_counter=None,
    stop_event=None,
) -> pd.DataFrame | None:
    if not preloaded:
        return pd.DataFrame(columns=["uid"])

    groups: dict[str, list] = defaultdict(list)
    config_by_group: dict[str, dict] = {}

    for uid, x, y, x_unit, cfg in preloaded:
        cfg_key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
        groups[cfg_key].append((uid, x, y, x_unit))
        config_by_group[cfg_key] = cfg

    rows: list[dict | None] = [None] * len(preloaded)

    uid_to_idx = {uid: i for i, (uid, x, y, x_unit, cfg) in enumerate(preloaded)}

    for cfg_key, items in groups.items():
        if stop_event is not None and stop_event.is_set():
            return None

        cfg = config_by_group[cfg_key]
        features_enabled = cfg.get("feature_extraction", {}).get("enabled", False)
        n_workers = _optimal_workers(len(items), features_enabled=features_enabled)

        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(cfg,),
        ) as pool:
            futures = {
                pool.submit(_process_item, (uid, x, y, x_unit)): uid for uid, x, y, x_unit in items
            }

            for future in as_completed(futures):
                if stop_event is not None and stop_event.is_set():
                    for f in futures:
                        f.cancel()
                    return None

                uid = futures[future]
                result = future.result()
                rows[uid_to_idx[uid]] = result

                if progress_counter is not None:
                    with progress_counter.get_lock():
                        progress_counter.value += 1

    return pd.DataFrame(rows)


def build_configs_by_dataset(
    table_data: list[dict],
    config: dict,
) -> dict[str, dict]:
    """
    Construit un config résolu par dataset, en substituant la bonne
    calibration depuis config["calibration"]["assignments"].
    RamanPreprocessPipeline reçoit un config sans "assignments".
    """

    assignments = config.get("calibration", {}).get("assignments", {})
    base_calib = {
        "enabled": config.get("calibration", {}).get("enabled", True),
    }

    datasets = set(item.get("dataset", "") for item in table_data)

    configs: dict[str, dict] = {}
    for dataset in datasets:
        cfg = copy.deepcopy(config)
        assignment = assignments.get(dataset)

        cfg["calibration"] = {
            **base_calib,
            "calib_path": assignment["calib_path"] if assignment else None,
            "response_path": assignment.get("response_path") if assignment else None,
        }
        cfg["calibration"].pop("assignments", None)

        configs[dataset] = cfg

    return configs

from concurrent.futures import (
    ProcessPoolExecutor,
    as_completed,
)  # +2x plus rapide que sans, un peu plus rapide que ThreadPoolExecutor
from typing import Any

import pandas as pd

from preprocessing.raman_preprocess_pipeline import RamanPreprocessPipeline


def _process_row(args: tuple) -> dict:
    """Fonction top-level (picklable) pour le multiprocessing."""
    row_data, data_columns, metadata_columns, config = args

    pipe = RamanPreprocessPipeline(config=config)
    x, y = row_data[data_columns[0]], row_data[data_columns[1]]

    res = pipe.run(x, y)

    for col in metadata_columns:
        res[col] = row_data[col]

    return res


def preprocess_dataframe_to_df(
    df: pd.DataFrame,
    config: dict | None = None,
    n_workers: int | None = None,
    progress_counter=None,
    stop_event=None,
) -> pd.DataFrame:

    data_columns = ["x", "y"]

    metadata_columns = [col for col in df.columns if col not in data_columns]

    args_list = [
        (row.to_dict(), data_columns, metadata_columns, config) for _, row in df.iterrows()
    ]

    rows: list[dict[str, Any] | None] = [None] * len(args_list)

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_row, args): i for i, args in enumerate(args_list)}

        for future in as_completed(futures):
            if stop_event is not None and stop_event.is_set():
                executor.shutdown(cancel_futures=True)
                return None

            i = futures[future]
            rows[i] = future.result()

            if progress_counter is not None:
                with progress_counter.get_lock():
                    progress_counter.value += 1

    return pd.DataFrame(rows)

from pathlib import Path

import numpy as np
import pandas as pd

from acras.config import NORMALIZATION_CHUNK_SIZE
from acras.dataset_preparation import VALUES_PER_FRAME
from acras.dataset_preparation.dataset import (
    NORMALIZED_WEATHER_COLUMNS,
    SERIES_COLUMNS,
)
from acras.extractors.sonic import SERIES
from acras.training.dataset import read_manifest, open_frames

#: npz, not json: it stores float64 exactly, where a text format round-trips
#: through decimal. Keys are "<set>.<feature>.mean" / ".std".
NORMALIZATION_FILE = "normalization.npz"

#: The part whose statistics a model may actually apply. The others are stored
#: to measure drift between the day blocks, never to standardise with -- a part
#: scaled by its own distribution leaks that distribution into the inputs.
APPLIED_SET = "train"

#: Re-exported so `scripts/prepare_training.py` and anything else that already
#: imports it from here keeps working. The definition lives in
#: `dataset_preparation` because `AcrasWindows` builds the weather tensor from
#: the same list, and the two must not be able to disagree: `weather_code` is
#: dropped from the *middle* of `WEATHER_COLUMNS`, so a mismatch would slide
#: `is_day` onto another column's statistics rather than merely lose a column.
__all__ = ["NORMALIZATION_FILE", "APPLIED_SET", "NORMALIZED_WEATHER_COLUMNS", "normalize"]


def normalize(train: "pd.DataFrame", val: "pd.DataFrame", test: "pd.DataFrame",
              dataset_root_path: Path) -> dict:
    """Statistics per part, written to `normalization.npz` beside the dataset.

    Stored as plain arrays: six series of per-bin mean/std, plus one weather
    vector per statistic in `NORMALIZED_WEATHER_COLUMNS` order. A dead bin keeps
    its real std of 0 -- the caller checks before dividing rather than being
    handed a 1.0 that looks like a measurement.
    """
    root = Path(dataset_root_path)
    man = read_manifest(root)
    t = int(man["spec"]["history_seconds"])
    frames = open_frames(root)

    arrays = {
        "history_seconds": np.int64(t),
        "apply": np.array(APPLIED_SET),
        "weather_columns": np.array(NORMALIZED_WEATHER_COLUMNS),
    }
    for label, part in (("train", train), ("val", val), ("test", test)):
        if part is None or not len(part):
            continue
        stats = _return_normalized_set_values(part, history_seconds=t, frames=frames)
        arrays[f"{label}.rows"] = np.int64(len(part))
        for key in ("mean", "std"):
            # The weather columns go in as one vector in the declared order, so
            # nothing downstream has to re-derive which value is which.
            arrays[f"{label}.weather.{key}"] = np.array(
                [stats[column][key] for column in NORMALIZED_WEATHER_COLUMNS],
                dtype=np.float64,
            )
            for series_name in SERIES_COLUMNS:
                arrays[f"{label}.{series_name}.{key}"] = np.asarray(
                    stats[series_name][key], dtype=np.float64
                )
    np.savez(root / NORMALIZATION_FILE, **arrays)
    return arrays


def _return_normalized_set_values(set_to_normalize: "pd.DataFrame", history_seconds: int,
                                  frames: "np.memmap") -> dict:

    columns_to_normalize = list(NORMALIZED_WEATHER_COLUMNS)
    missing = [c for c in columns_to_normalize if c not in set_to_normalize.columns]
    if missing:
        raise KeyError(f"rows are missing weather columns {missing}")

    mean = set_to_normalize[columns_to_normalize].mean()
    std = set_to_normalize[columns_to_normalize].std()

    #now we need to normalize the audio as well

    s = np.zeros(VALUES_PER_FRAME, dtype=np.float64)
    ss = np.zeros(VALUES_PER_FRAME, dtype=np.float64)

    positions = set_to_normalize["position"].to_numpy()

    #we need to find which positions we need to access and add them once to the mean (no double counting)
    position_intervals = _find_position_spans_to_query(positions, t=history_seconds)

    n = 0
    for i in range(0, position_intervals.shape[0]):
        span_start = position_intervals[i,0]
        span_end = position_intervals[i,1]
        #merging leaves few but enormous spans -- 800k frames is 9.3 GB as float64.
        #the span says which frames to read, the chunk caps how many at once.
        for start in range(span_start, span_end, NORMALIZATION_CHUNK_SIZE):
            end = min(start + NORMALIZATION_CHUNK_SIZE, span_end)
            #float64 before squaring, not after: the values are int16 and the lf
            #floor reaches -206, so (block**2) on int16 wraps above |x| = 181
            block=np.asarray(frames[start:end], dtype=np.float64) #we do it per block to avoid loading all positions in memory
            n += block.shape[0]
            # or else we would use np arithmetic and not slow python loops
            su = (block**2).sum(axis=0)
            s += block.sum(axis=0)
            ss += su

    #now write the dict to return

    if n > 0:
        s /= n
        ss /= n
        ss = np.sqrt(ss - s**2)
    else:
        s = 0
        ss = 0

    return ({f"{column}": {"mean": mean[column], "std": std[column]} for column in columns_to_normalize} |
            {series_name: {"mean": s[series_slice], "std": ss[series_slice]} for series_name, series_slice in SERIES_COLUMNS.items()})


def _find_position_spans_to_query(positions: "np.ndarray", t: int) -> "np.ndarray":
    sorted = np.sort(positions)
    intervals = np.empty((len(sorted), 2), dtype=np.int64)
    for i in range(len(sorted)):
        intervals[i, 0] = sorted[i] - t + 1
        intervals[i, 1] = sorted[i] + 1

    merged_intervals = []
    #now merge intervals
    if intervals.shape[0] > 0:
        merged_intervals.append(intervals[0])
    for i in range(1, len(intervals)):
        ne = intervals[i]
        current = merged_intervals[-1]

        if ne[0] <= current[1]:
            merged_intervals[-1] = [merged_intervals[-1][0], max(ne[1], merged_intervals[-1][1])]
        else:
            merged_intervals.append(ne)

    return np.array(merged_intervals, dtype=np.int32)








"""A PyTorch `Dataset` over a packaged detection dataset.

`build_detection_dataset` writes three files, and this reads them:

    frames.bin      flat (n, 1451) int16 stream of 1 Hz sonic frames, no timestamps
    rows.parquet    one row per sampled second, carrying the resolved `position`
    manifest.json   what built it, including the frame count to check against

`segments.parquet` is deliberately not read. `position` is already resolved per
row, and the builder only kept rows whose whole history fits inside one segment,
so `frames[position - t + 1 : position + 1]` can never splice two recordings
together. The segment index is for auditing the build, not for training.

The audio is reached through `np.memmap`, not loaded. A memmap allocates no
memory: it maps the file and the kernel faults in 4 KiB pages on demand. Those
pages are clean page cache, so when the job's cgroup reaches its `--mem` limit
the kernel evicts them rather than killing the job -- a 5.5 GB file trains
comfortably under `--mem=5G`, where `np.fromfile` would be killed outright. One
sample is `t` consecutive frames, 174 KiB of sequential read at t=60, which is
an easy request for any storage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ..dataset_preparation.dataset import (
    NEGATIVE_SOURCES,
    NORMALIZED_WEATHER_COLUMNS,
    QUIET_SOURCE,
    SERIES_COLUMNS,
    SERIES_WIDTHS,
    VALUES_PER_FRAME,
)
from ..extractors.sonic import SERIES


#: npz, not json: it stores float64 exactly, where a text format round-trips
#: through decimal. Keys are "<set>.<feature>.mean" / ".std".
NORMALIZATION_FILE = "normalization.npz"

#: The pools a row can be drawn from, in the order `AcrasWindows.source` codes
#: them. `positive` first so the negatives keep the order they are mixed in.
ROW_SOURCES = ("positive", *NEGATIVE_SOURCES, QUIET_SOURCE)

#: Series the model consumes **for ACRAS2-8 only**. Named for the station on
#: purpose: `vlfAzimuth` and `vlfElevation` come back identically zero from this
#: station -- an upstream sensor fault, confirmed against a live API call and
#: against all 18,867 stored files per series -- while **ACRAS1-8 returns real
#: values for both**. So this is not a property of the data model, and a second
#: station must not silently inherit it.
#:
#: They also happen to be the *last* 225 columns of a frame, so dropping them is
#: a contiguous truncation rather than a gather.
LIVE_SERIES_ACRAS2 = tuple(
    name for name in SERIES_COLUMNS if name not in ("vlfAzimuth", "vlfElevation")
)

#: Frame width the model sees for ACRAS2-8, after that truncation: 1226 of 1451.
LIVE_VALUES_PER_FRAME_ACRAS2 = max(
    SERIES_COLUMNS[name].stop for name in LIVE_SERIES_ACRAS2
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

#: Bytes on disk per frame. int16, so two per value.
FRAME_BYTES = VALUES_PER_FRAME * 2


def read_manifest(root: Path) -> dict[str, Any]:
    """The manifest written at the end of the build."""
    return json.loads((Path(root) / "manifest.json").read_text())


def load_rows(root: Path, columns: list[str] | None = None) -> "pd.DataFrame":
    """The row index. Dates come back as `YYYY-MM-DD` strings, whatever pyarrow does.

    `group_day` is a parquet `date32`, which pandas hands back as `datetime.date`
    objects by default and as `datetime64` under other settings -- and `str()` of
    those two differ ('2025-08-07' versus '2025-08-07 00:00:00'). Normalising here
    means a `split.json` written on a laptop still matches on the cluster.
    """
    import pandas as pd

    rows = pd.read_parquet(Path(root) / "rows.parquet", columns=columns)
    if "group_day" in rows.columns:
        rows["group_day"] = pd.to_datetime(rows["group_day"]).dt.strftime("%Y-%m-%d")
    return rows


class AcrasWindows(Dataset):
    """One sample is `t` seconds of sonic history ending at a labelled second.

    Returns, per item:

        x                (t, 1451) int16   the window, unscaled
        weather          (13,)     float32 may contain NaN
        weather_missing  ()        float32 1.0 if any weather value was NaN
        y                ()        float32 the label, `present`

    Also carried, but **not** returned per item, for evaluation only: `source`
    (the pool each row came from, as codes into `ROW_SOURCES`) and
    `min_range_m`. A single pooled score hides whether it is carried by easy
    negatives -- `near` negatives sit 0.4 dB from random ambient while
    `aircraft` negatives are 12 dB louder -- so the eval loop needs to break
    results down by pool and by range. They stay off `__getitem__` because
    nothing in `forward` may see them.

    `x` stays **int16**. Casting to float32 here would double everything the
    loader queues, pins and pushes over PCIe for no gain: the cast and the
    per-bin normalisation both belong in `forward`, on the GPU. The six series
    are likewise left concatenated -- `torch.split(x, SERIES_WIDTHS, dim=-1)` in
    the model is a free view, where splitting here would mean collating eight
    tensors instead of four.

    NaN weather is passed through rather than filled. Standardise it in the
    model and then `nan_to_num`, which puts it at the training mean, and use
    `weather_missing` so the model can tell "average conditions" from "the meteo
    endpoint returned nothing" -- the build has real gaps of the second kind.
    """

    def __init__(
        self,
        root: Path | str,
        rows: "pd.DataFrame",
        *,
        history_seconds: int,
        n_frames: int | None = None,
        eps: np.float32=np.float32(0.001)
    ) -> None:
        root = Path(root)
        self.path = root / "frames.bin"
        self.t = int(history_seconds)
        if self.t < 1:
            raise ValueError(f"history_seconds must be at least 1, got {history_seconds}")


        self.eps = eps

        with np.load(root / NORMALIZATION_FILE) as normalization_values:
            # Per-bin statistics, so they also hold for a shorter history than
            # the one they were computed over, but not for a longer one.
            if normalization_values["history_seconds"] < self.t:
                raise ValueError("normalization must have been computed over at least t seconds")

            apply = str(normalization_values["apply"])

            self.weather_mean = normalization_values[f"{apply}.weather.mean"].astype(np.float32)
            self.weather_std = normalization_values[f"{apply}.weather.std"].astype(np.float32) + self.eps

            self.audio_vector_mean = np.concatenate(
                [normalization_values[f"{apply}.{series}.mean"].astype(np.float32) for series in SERIES])
            self.audio_vector_std = np.concatenate(
                [normalization_values[f"{apply}.{series}.std"].astype(np.float32) for series in SERIES]) + self.eps

            if self.audio_vector_mean.shape != (VALUES_PER_FRAME,) or self.audio_vector_std.shape != (
                    VALUES_PER_FRAME,):
                raise ValueError("constructed statistics do not have the required dimensions")

        self.n_frames = self.frame_count(root, n_frames)

        # Plain numpy arrays, never the DataFrame: with num_workers > 0 the
        # workers are forked, and Python refcounting writes to the header of
        # every object it touches, so a frame of strings and lists is copied
        # into each worker page by page. An array's data is one buffer that
        # refcounting never touches, so it stays shared.
        missing = [name for name in ("position", "present") if name not in rows.columns]
        if missing:
            raise KeyError(f"rows is missing {missing}; got {sorted(rows.columns)}")
        self.position = np.ascontiguousarray(rows["position"].to_numpy(dtype="int64"))
        self.target = np.ascontiguousarray(rows["present"].to_numpy(dtype="float32"))
        # NORMALIZED_WEATHER_COLUMNS, not WEATHER_COLUMNS: `weather_code` is a
        # nominal WMO code and is excluded from the features, and it sits in the
        # *middle* of the order -- taking all 14 here would slide `is_day` onto
        # `weather_code`'s statistics when the normaliser's 13-vector is applied.
        weather = rows.reindex(
            columns=list(NORMALIZED_WEATHER_COLUMNS)
        ).to_numpy(dtype="float32")
        self.weather = np.ascontiguousarray(weather)
        self.weather_missing = np.isnan(self.weather).any(axis=1).astype("float32")

        # Evaluation metadata. Codes rather than strings for the same reason the
        # rest of this is arrays: a column of Python strings is copied into every
        # forked worker page by page. -1 means the column was absent, so a
        # hand-built frame still works; the eval loop reports "unknown" for it.
        if "source" in rows.columns:
            codes = {name: index for index, name in enumerate(ROW_SOURCES)}
            source = rows["source"].map(codes).fillna(-1).to_numpy(dtype="int8")
        else:
            source = np.full(len(rows), -1, dtype="int8")
        self.source = np.ascontiguousarray(source)

        # How close the nearest target came during the label window; NaN on a
        # negative, which had nothing in the ball. Recall at 1 km and recall at
        # 5 km are different problems -- the lf band is +24 dB inside 1.5 km and
        # +6 dB beyond it -- so one pooled number averages two regimes.
        if "min_range_m" in rows.columns:
            min_range = rows["min_range_m"].to_numpy(dtype="float32")
        else:
            min_range = np.full(len(rows), np.nan, dtype="float32")
        self.min_range_m = np.ascontiguousarray(min_range)

        if len(self.position):
            # Checked once over the whole index instead of per item. The builder
            # guaranteed t-1 frames of history for *its* t; a larger t here
            # would reach past the start of a segment into unrelated audio.
            earliest = int(self.position.min())
            if earliest < self.t - 1:
                raise ValueError(
                    f"history_seconds={self.t} needs {self.t - 1} frames before every row, "
                    f"but the earliest position is {earliest}. The dataset was built with "
                    f"history_seconds={earliest + 1} or less; ask for at most that."
                )
            latest = int(self.position.max())
            if latest >= self.n_frames:
                raise ValueError(
                    f"a row points at frame {latest} but frames.bin holds {self.n_frames}; "
                    f"rows.parquet and frames.bin are from different builds"
                )

        # Opened on first use so each worker process maps the file itself. A
        # memmap built here survives fork but not spawn, and would hand every
        # worker the parent's descriptor.
        self.frames: np.memmap | None = None

    @staticmethod
    def frame_count(root: Path, n_frames: int | None) -> int:
        """Frames in frames.bin, cross-checked against the manifest.

        A truncated transfer is the quiet failure this exists to catch: 5 GB
        over a VPN that stops early leaves a file whose rows still index
        happily into it, and training proceeds on whatever bytes are there.
        """
        path = root / "frames.bin"
        size = path.stat().st_size
        if size % FRAME_BYTES:
            raise ValueError(
                f"{path} is {size} bytes, not a whole number of {FRAME_BYTES}-byte frames"
            )
        on_disk = size // FRAME_BYTES
        if n_frames is None:
            manifest = root / "manifest.json"
            if manifest.is_file():
                n_frames = int(json.loads(manifest.read_text())["frames"]["shape"][0])
        if n_frames is not None and n_frames != on_disk:
            raise ValueError(
                f"{path} holds {on_disk} frames but the manifest says {n_frames}. "
                f"The file is {'truncated' if on_disk < n_frames else 'longer than expected'}."
            )
        return on_disk

    def __len__(self) -> int:
        return len(self.position)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:

        #get the normalization columns

        if self.frames is None:
            self.frames = np.memmap(
                self.path, dtype="int16", mode="r", shape=(self.n_frames, VALUES_PER_FRAME)
            )
        position = int(self.position[index])
        # np.array copies out of the mapping. Without the copy the tensor stays
        # backed by the mmap and has to be materialised when it crosses the
        # worker queue anyway, at a less predictable moment.
        window = np.array(self.frames[position - self.t + 1 : position + 1])
        return {
            "x": torch.from_numpy(np.nan_to_num((window - self.audio_vector_mean) / self.audio_vector_std, nan=0.0)),
            "weather": torch.from_numpy(np.nan_to_num((self.weather[index] - self.weather_mean) / self.weather_std, nan=0.0)),
            "weather_missing": torch.tensor(self.weather_missing[index]),
            "y": torch.tensor(self.target[index]),
        }

    def positive_weight(self) -> float:
        """`pos_weight` for `BCEWithLogitsLoss`: negatives per positive."""
        positives = float(self.target.sum())
        if not positives:
            raise ValueError("this split has no positive rows")
        return (len(self.target) - positives) / positives


def split_series(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Split the last axis of a batch into the six series, in `SERIES` order.

    A free view, so call it in `forward` rather than in the Dataset. The widths
    cannot be recovered from frames.bin, which is a flat stream: they come from
    `SERIES_WIDTHS`, and the manifest records the series order they belong to.
    """
    return torch.split(x, list(SERIES_WIDTHS), dim=-1)

def open_frames(root: Path | str, n_frames: int | None = None) -> np.memmap:
    """The audio stream, read-only. Allocates nothing: pages fault in on access."""
    root = Path(root)
    return np.memmap(
        root / "frames.bin",
        dtype="int16",
        mode="r",
        shape=(AcrasWindows.frame_count(root, n_frames), VALUES_PER_FRAME),
    )

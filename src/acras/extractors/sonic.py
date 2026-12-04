"""Processed acoustic frames and immutable hourly Parquet manifests."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import hashlib
import logging
import math
from pathlib import Path
from typing import Any, Sequence

from ..storage.parquet import ParquetStore
from .base import WindowedExtractor
from .common import timestamp, utc_hour, window_params

log = logging.getLogger(__name__)


# Two analysis bands, read off the ACRAS program: vlf = 0-40 Hz (helicopter
# main-rotor fundamentals), lf = 40-800 Hz (blade harmonics, tail rotor).
# Spectrogram is power per frequency bin; Azimuth is the bearing the energy
# arrived from and Elevation its angle above the horizon.
#
# Spectrogram bins are frequency; azimuth and elevation are DOA (direction of
# arrival) distributions over angle, one intensity per angular bin, NOT one
# angle per frequency bin. The program plots all six as angle-vs-time heatmaps.
#
# Measured widths, 1451 values per frame in total:
#   lfSpectrogram  801   40-800 Hz, 0.95 Hz/bin: bin k = 40 + 0.95*k
#   vlfSpectrogram 200   0-40 Hz at 0.2 Hz/bin
#   lfAzimuth      180   360 deg at 2 deg/bin, running N-E-S-W
#   vlfAzimuth     180   same axis
#   lfElevation     45   0-90 deg at 2 deg/bin, horizon to overhead
#   vlfElevation    45   same axis
SERIES = (
    "lfSpectrogram", "lfAzimuth", "lfElevation",
    "vlfSpectrogram", "vlfAzimuth", "vlfElevation",
)


class SonicExtractor(WindowedExtractor):
    name = "sonic"
    path = "/sonic-data/historic"
    table = "sonic_frame_file"

    @property
    def window(self) -> timedelta:
        return self.config.sonic_window

    def params(self, scope: str, start: datetime, end: datetime) -> dict[str, Any]:
        return window_params(
            scope, start, end, selector="stationName", maximum=timedelta(hours=1)
        )

    def to_rows(
        self, scope: str, payload: Any, start: datetime, end: datetime
    ) -> list[Sequence[Any]]:
        if not isinstance(payload, dict):
            raise ValueError("Acoustic payload must be an object")
        # A missing band or array comes back null, per the API documentation.
        # Skip those and keep the series that did arrive: failing the window
        # would cost the other five too, and the retry would fail identically
        # forever. Unknown keys still raise -- that is a schema change, not an
        # absent measurement.
        unknown = set(payload) - set(SERIES)
        if unknown:
            raise ValueError(f"Unexpected acoustic series: {', '.join(sorted(unknown))}")
        rows = []
        for series in SERIES:
            frames = payload.get(series)
            if frames is None:
                log.info("%s[%s] %s: %s absent", self.name, scope, start.isoformat(), series)
                continue
            if not isinstance(frames, list):
                raise ValueError(f"{series} must be a frame array or null")
            for frame in frames:
                if not isinstance(frame, dict):
                    raise ValueError("Acoustic frame must be an object")
                raw_time = frame.get("startTime")
                if isinstance(raw_time, bool) or not isinstance(raw_time, int):
                    raise ValueError("Acoustic startTime must be epoch milliseconds")
                moment = timestamp(raw_time)
                if not start <= moment < end:
                    continue
                values = frame.get("values")
                if values is None or values == []:
                    continue
                if not isinstance(values, list) or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in values
                ):
                    raise ValueError("Acoustic values must be an array of finite numbers")
                rows.append((scope, series, moment, values))
        return rows

    def _write(self, rows: Sequence[Sequence[Any]]) -> int:
        groups = defaultdict(list)
        for station, series, moment, values in rows:
            groups[(station, series, utc_hour(moment))].append({"start_time": moment, "values": values})
        store = ParquetStore(self.config.data_dir)
        added = 0
        # A transaction-scoped advisory lock serializes each hour's read/merge/
        # manifest update, including across different downloader processes.
        for (station, series, hour), frames in sorted(groups.items()):
            lock_name = f"acras:sonic:{station}:{series}:{hour.isoformat()}"
            lock_id = int.from_bytes(hashlib.sha256(lock_name.encode()).digest()[:8], "big", signed=True)
            with self.conn.cursor() as cur:
                cur.execute("select pg_advisory_xact_lock(%s)", (lock_id,))
                cur.execute(
                    """select path from sonic_frame_file
                         where station_name = %s and series = %s and hour_start = %s""",
                    (station, series, hour),
                )
                old = cur.fetchone()
                stored = store.merge_hour(
                    station=station, series=series, hour_start=hour, frames=frames,
                    previous_path=Path(old["path"]) if old else None,
                )
                cur.execute(
                    """insert into sonic_frame_file
                         (station_name, series, hour_start, path, n_frames, values_per_frame, bytes)
                       values (%s, %s, %s, %s, %s, %s, %s)
                       on conflict (station_name, series, hour_start) do update set
                         path = excluded.path, n_frames = excluded.n_frames,
                         values_per_frame = excluded.values_per_frame,
                         bytes = excluded.bytes, written_at = now()""",
                    (station, series, hour, stored.path.as_posix(), stored.n_frames,
                     stored.values_per_frame, stored.bytes),
                )
                added += stored.frames_added
        return added

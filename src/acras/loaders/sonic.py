"""Acoustic frames for a station: manifest rows resolved to Parquet, one row
per frame with the six series side by side.

Paths come from `sonic_frame_file`, never from globbing the directory --
superseded versions of an hour stay on disk and a glob would double-count.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..extractors.sonic import SERIES, SonicExtractor
from ..storage.parquet import ParquetStore
from .base import WindowedLoader, _frame

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd


class SonicLoader(WindowedLoader):
    extractor_class = SonicExtractor
    columns = ("start_time", *SERIES)

    def load_date(self, scope: str, day: date, **filters: Any) -> "pd.DataFrame":
        """One UTC day. The unit sonic is selected and downloaded in."""
        start = datetime.combine(day, time.min, tzinfo=timezone.utc)
        return self.load(scope, start, start + timedelta(days=1), **filters)

    def manifest(self, scope: str, start: datetime, end: datetime) -> list[dict[str, Any]]:
        """Stored hours overlapping the range, without opening any file.

        `values_per_frame` comes from here, so array widths are known from one
        query. A series absent for an hour simply has no row.
        """
        with self.conn.cursor() as cur:
            cur.execute(
                """select series, hour_start, path, n_frames, values_per_frame, bytes
                     from sonic_frame_file
                    where station_name = %(station)s
                      and hour_start >= date_trunc('hour', %(start)s::timestamptz)
                      and hour_start < %(end)s
                    order by series, hour_start""",
                {"station": scope, "start": start, "end": end},
            )
            return cur.fetchall()

    def read(
        self, scope: str, start: datetime, end: datetime, **_: Any
    ) -> "pd.DataFrame":
        """One row per frame, six array columns, outer-joined on start_time.

        Outer so a frame present in five series is kept rather than dropped.
        A missing cell is NaN, whether the series was absent for the whole
        range or just for that frame -- test it with `df[series].isna()`, not
        by comparing to None.
        """
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        store = ParquetStore(self.config.data_dir)
        entries = self.manifest(scope, start, end)

        per_series: dict[str, "pd.Series"] = {}
        for series in SERIES:
            paths = [row["path"] for row in entries if row["series"] == series]
            if not paths:
                continue
            table = pa.concat_tables(
                [pq.read_table(store.resolve(Path(p))) for p in paths]
            )
            frame = table.to_pandas()
            frame = frame[(frame["start_time"] >= start) & (frame["start_time"] < end)]
            if frame.empty:
                continue
            per_series[series] = frame.set_index("start_time")["values"].rename(series)

        if not per_series:
            return _frame([], self.columns)

        wide = pd.concat(per_series.values(), axis=1).sort_index()
        for series in SERIES:
            if series not in wide.columns:
                wide[series] = float("nan")
        wide = wide[list(SERIES)]
        wide.index.name = "start_time"
        return wide.reset_index()

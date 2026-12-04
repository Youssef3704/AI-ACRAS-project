"""Loader base classes: the read side, and the only entry point for data.

Ask a loader for a range and it returns a DataFrame, fetching from the API
first if that range has not been fetched before. Nothing above this layer
calls an extractor.

Two rules matter:
  * Coverage is an `ingest_run` question, never a row count. An empty window is
    recorded 'ok' with rows_seen = 0; counting rows in the data table instead
    would re-download every empty window forever.
  * `WindowedExtractor.run()` already subtracts committed windows and requests
    only the holes, so `load()` can call it unconditionally -- it costs one
    SELECT and zero API calls when the range is already stored.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, Any, Sequence

from psycopg import Connection

from .. import db
from ..api import AcrasClient, stamp
from ..config import Config
from ..extractors.base import Extractor, uncovered_ranges

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

log = logging.getLogger(__name__)


def _frame(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> "pd.DataFrame":
    """Build a DataFrame, empty results included.

    pandas is imported here, not at module level: it lives in the `analysis`
    extra and the extractors and CLI must work without it. Columns are passed
    explicitly so an empty window still has the right schema.
    """
    import pandas as pd

    return pd.DataFrame(list(rows), columns=list(columns))


class Loader(ABC):
    """Common wiring. Subclass StaticLoader or WindowedLoader instead."""

    #: The extractor this loader owns and triggers on a miss.
    extractor_class: type[Extractor]
    #: Columns the read query returns, in order. Also the empty-frame schema.
    columns: Sequence[str] = ()

    def __init__(self, client: AcrasClient, conn: Connection, config: Config) -> None:
        self.conn = conn
        self.config = config
        self.extractor = self.extractor_class(client, conn, config)

    @property
    def name(self) -> str:
        """The extractor's audit key: what coverage is recorded against."""
        return self.extractor.name

    def _query(self, sql: str, params: Sequence[Any] | dict[str, Any]) -> "pd.DataFrame":
        """Stored rows only. Never fetches -- `load()` is what calls the extractor."""
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
            return _frame(cur.fetchall(), self.columns)


class StaticLoader(Loader):
    """Reference data with no time dimension: zones, the station registry.

    Fetch once if it has never succeeded, read the table from then on. There
    is no age rule, but `refetch=True` forces a re-read of the route: a new
    zone or station added upstream would otherwise never appear, because
    static routes have no scope key and so no range to look missing.
    (Windowed loaders need no equivalent -- a new scope has no ingest_run rows
    under its scope_key, so its whole range reads as missing and is fetched.)
    """

    @abstractmethod
    def read(self) -> "pd.DataFrame":
        """Stored reference rows, without fetching. Call `load()` instead."""

    def last_fetched(self) -> datetime | None:
        return db.last_successful_run(self.conn, self.name)

    def load(self, *, refetch: bool = False) -> "pd.DataFrame":
        if refetch or self.last_fetched() is None:
            log.info("%s: fetching (refetch=%s)", self.name, refetch)
            self.extractor.run()
        return self.read()


class WindowedLoader(Loader):
    """Time-ranged data: flight and meteo by zone, sonic by station.

    The scope must be exactly what the extractor queries the API with. Meteo is
    the trap: the route takes a zoneId and the response carries a stationId per
    record, so the scope is the zone alone and a station is a row filter.
    Keying coverage by zone+station would mark a zone-wide download as covering
    one station, and the next station would re-download the same window.
    """

    @abstractmethod
    def read(self, scope: str, start: datetime, end: datetime, **filters: Any) -> "pd.DataFrame":
        """Return the stored rows for this scope and range."""

    def plan(self, scope: str, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        """The sub-ranges `load()` would fetch. Empty means everything is stored.

        Reports without fetching, so a range's cost can be checked first --
        sonic is ~25.6 MB/hour/station against a 1 TB API.
        """
        stamp(start)
        stamp(end)
        if start >= end:
            raise ValueError("start must be earlier than end")
        covered = db.committed_windows(self.conn, self.name, scope, start, end)
        return list(uncovered_ranges(start, end, covered))

    def load(
        self, scope: str, start: datetime, end: datetime, **filters: Any
    ) -> "pd.DataFrame":
        """Fetch whatever is missing from this range, then read all of it.

        A failed window leaves a 'failed' audit row and appears in
        `ingest_gap`; the read still returns the rows that did arrive.
        """
        missing = self.plan(scope, start, end)
        if missing:
            log.info("%s[%s]: %d range(s) missing, fetching", self.name, scope, len(missing))
            self.extractor.run([scope], start, end)
        return self.read(scope, start, end, **filters)

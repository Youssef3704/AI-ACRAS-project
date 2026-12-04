"""Historical flight observations for a zone: everything stored, nothing filtered.

This is the cheap stream, and the one the expensive selection is derived from:
which sonic windows are worth downloading is answered by querying these rows.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from ..extractors.flight import FIELDS, FlightExtractor
from .base import WindowedLoader

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd


class FlightLoader(WindowedLoader):
    extractor_class = FlightExtractor

    # Built from the extractor's FIELDS so the two cannot drift. `row_hash`
    # (dedup key) and `ingested_at` (bookkeeping) stay out; `is_helicopter` is
    # in, as the label column the modelling work fills.
    columns = ("id", "zone_id", *(column for column, _ in FIELDS), "is_helicopter")

    def read(
        self, scope: str, start: datetime, end: datetime, **_: Any
    ) -> "pd.DataFrame":
        """Every observation for the zone in [start, end).

        Half-open to match `to_rows`, so a boundary row is not returned twice
        when consecutive ranges are read. Ordered by `date_time, id` because
        aircraft share timestamps and dataset builds should be reproducible.
        """
        return self._query(
            f"""select {', '.join(self.columns)}
                  from flight_data
                 where zone_id = %(zone)s
                   and date_time >= %(start)s and date_time < %(end)s
                 order by date_time, id""",
            {"zone": str(UUID(scope)), "start": start, "end": end},
        )

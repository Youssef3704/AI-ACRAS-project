"""Historical flight observations for a zone: everything stored, nothing filtered.

This is the cheap stream, and the one the expensive selection is derived from:
which sonic windows are worth downloading is answered by querying these rows.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Sequence
from uuid import UUID

from ..extractors.flight import FIELDS, FlightExtractor
from .base import WindowedLoader

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd


#: ADS-B emitter category for rotorcraft, the only helicopter category.
#: Set A is A0 no info, A1 light, A2 small, A3 large, A4 high-vortex large,
#: A5 heavy, A6 high performance, A7 rotorcraft.
ROTORCRAFT = "A7"


class FlightLoader(WindowedLoader):
    extractor_class = FlightExtractor

    # Built from the extractor's FIELDS so the two cannot drift. `row_hash`
    # (dedup key) and `ingested_at` (bookkeeping) stay out; `is_helicopter` is
    # in, as the label column the modelling work fills.
    columns = ("id", "zone_id", *(column for column, _ in FIELDS), "is_helicopter")

    def read(
        self,
        scope: str,
        start: datetime,
        end: datetime,
        *,
        categories: Sequence[str] | None = None,
        **_: Any,
    ) -> "pd.DataFrame":
        """Observations for the zone in [start, end).

        Half-open to match `to_rows`, so a boundary row is not returned twice
        when consecutive ranges are read. Ordered by `date_time, id` because
        aircraft share timestamps and dataset builds should be reproducible.

        `categories` narrows to airframes whose `aircraft.best_category` is one
        of the given ADS-B categories, and returns *all* of their rows. It is
        deliberately not a row-level `flight_data.category` test: a helicopter
        broadcasts its category intermittently, so matching row by row drops
        45% of its track. `aircraft.best_category` is upserted with a coalesce,
        so one A7 message tags the airframe for every row it ever sends.

        Filtering here and not in the extractor keeps the other traffic on
        disk, which is where the hard negatives come from.
        """
        return self._query(
            f"""select {', '.join('f.' + column for column in self.columns)}
                  from flight_data f
                 where f.zone_id = %(zone)s
                   and f.date_time >= %(start)s and f.date_time < %(end)s
                   and (%(categories)s::text[] is null
                        or f.icao24 in (select icao24 from aircraft
                                         where best_category = any(%(categories)s)))
                 order by f.date_time, f.id""",
            {
                "zone": str(UUID(scope)),
                "start": start,
                "end": end,
                "categories": list(categories) if categories is not None else None,
            },
        )

    def helicopters(
        self, scope: str, start: datetime, end: datetime
    ) -> "pd.DataFrame":
        """Every row of every rotorcraft airframe seen in the range."""
        return self.read(scope, start, end, categories=[ROTORCRAFT])

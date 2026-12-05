"""Historical flight observations. Aircraft presence is not an acoustic label."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import json
from typing import Any, Sequence
from uuid import UUID

from .. import db
from .base import WindowedExtractor
from .common import records, text, timestamp, window_params


# Ordered mapping to the existing schema. Expiring photo URLs are omitted.
FIELDS = (
    ("icao24", "icao24"), ("date_time", "dateTime"),
    ("source", "source"), ("source_id", "sourceId"), ("callsign", "callsign"),
    ("position_date_time", "positionDateTime"),
    ("last_contact_date_time", "lastContactDateTime"),
    ("latitude", "latitude"), ("longitude", "longitude"),
    ("baro_altitude_m", "baroAltitudeM"), ("geo_altitude_m", "geoAltitudeM"),
    ("ground_speed_ms", "groundSpeedMs"), ("true_track_deg", "trueTrackDeg"),
    ("vertical_rate_ms", "verticalRateMs"), ("on_ground", "onGround"),
    ("squawk", "squawk"), ("spi", "spi"), ("position_source", "positionSource"),
    ("category", "category"), ("registration", "registration"),
    ("icao_type_code", "icaoTypeCode"),
)


class FlightExtractor(WindowedExtractor):
    name = "flight"
    path = "/flight-data/historic"
    table = "flight_data"
    columns = ("row_hash", "zone_id", *(column for column, _ in FIELDS))
    conflict = "on conflict (row_hash) do nothing"

    @property
    def window(self) -> timedelta:
        return self.config.flight_window

    def params(self, scope: str, start: datetime, end: datetime) -> dict[str, Any]:
        return window_params(
            str(UUID(scope)), start, end, selector="zoneId", maximum=timedelta(hours=1)
        )

    def to_rows(
        self, scope: str, payload: Any, start: datetime, end: datetime
    ) -> list[Sequence[Any]]:
        zone = str(UUID(scope))
        rows = []
        for record in records(payload):
            moment = timestamp(record.get("dateTime"))
            if not start <= moment < end:
                continue
            text(record.get("icao24"), "icao24")
            values = []
            for column, key in FIELDS:
                value = record.get(key)
                if column == "callsign" and value is None:
                    value = record.get("callSign")
                if column.endswith("date_time") and value is not None:
                    value = timestamp(value)
                values.append(value)
            # Hash persisted fields plus scope. Changing photo URLs do not
            # create new observations. Neither aircraft flags nor labels enter.
            canonical = [zone, *[
                value.isoformat() if isinstance(value, datetime) else value for value in values
            ]]
            digest = hashlib.sha256(json.dumps(
                canonical, separators=(",", ":"), allow_nan=False
            ).encode()).digest()
            rows.append((digest, zone, *values))
        return rows

    def _write(self, rows: Sequence[Sequence[Any]]) -> int:
        written = super()._write(rows)
        db.insert_many(
            self.conn, "aircraft",
            ("icao24", "registration", "icao_type_code", "best_category", "first_seen", "last_seen"),
            self._airframes(rows),
            conflict="""on conflict (icao24) do update set
                registration = coalesce(excluded.registration, aircraft.registration),
                icao_type_code = coalesce(excluded.icao_type_code, aircraft.icao_type_code),
                best_category = coalesce(excluded.best_category, aircraft.best_category),
                first_seen = least(aircraft.first_seen, excluded.first_seen),
                last_seen = greatest(aircraft.last_seen, excluded.last_seen),
                updated_at = now()""",
        )
        return written

    def _airframes(self, rows: Sequence[Sequence[Any]]) -> list[tuple[Any, ...]]:
        """One upsert row per distinct airframe, merged the way the conflict is.

        A busy hour holds ~19,000 observations of only ~500 airframes. Upserting
        per observation ran 19,000 UPDATEs instead of 500, and because every
        Postgres UPDATE writes a new row version and marks the old one dead,
        `aircraft` reached 19.7M dead tuples and 1.4 GB for 8,000 live rows.

        Sorted by icao24 so concurrent runs take index locks in the same order.
        Two backfills at once previously deadlocked here, each holding a lock
        the other needed.
        """
        merged: dict[str, list[Any]] = {}
        for row in rows:
            data = dict(zip(self.columns, row))
            icao24 = data["icao24"]
            if icao24 is None:
                continue
            seen = data["date_time"]
            current = merged.get(icao24)
            if current is None:
                merged[icao24] = [
                    icao24, data["registration"], data["icao_type_code"],
                    data["category"], seen, seen,
                ]
                continue
            # coalesce / least / greatest, matching the ON CONFLICT clause so a
            # window merged here is indistinguishable from one merged by the
            # server across windows.
            for index, column in ((1, "registration"), (2, "icao_type_code"), (3, "category")):
                if current[index] is None:
                    current[index] = data[column]
            if seen is not None:
                current[4] = seen if current[4] is None else min(current[4], seen)
                current[5] = seen if current[5] is None else max(current[5], seen)
        return [tuple(value) for _, value in sorted(merged.items())]

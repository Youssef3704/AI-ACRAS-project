"""Loader tests. Synthetic payloads only, never a real ACRAS API call.

The offline tests cover schema contracts; the rest need a disposable
PostgreSQL (ACRAS_TEST_DATABASE_URL) because a loader's whole job is deciding
what to fetch from what the database already records.
"""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest


from acras.extractors.flight import FIELDS
from acras.extractors.sonic import SERIES
from acras.loaders import (
    FlightLoader, MeteoLoader, SonicLoader, StationsLoader, ZonesLoader,
)
from acras.loaders.base import _frame
from acras.loaders.meteo import WEATHER


STATION = "ACRAS2-8"
ZONE = "00000000-0000-0000-0000-000000000001"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


class Recorder:
    """An API client that records calls instead of making them."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, path, **params):
        self.calls.append(params)
        return self.payload(params) if callable(self.payload) else self.payload


def seed(conn):
    conn.execute(
        "insert into zone (id, name) values (%s, 'Synthetic zone') on conflict do nothing", (ZONE,)
    )
    conn.execute(
        "insert into station (id, name) values (1, %s) on conflict do nothing", (STATION,)
    )
    conn.commit()


# --------------------------------------------------------------- offline


def test_declared_columns_match_what_each_loader_selects():
    assert FlightLoader.columns[0:2] == ("id", "zone_id")
    assert FlightLoader.columns[-1] == "is_helicopter"
    assert all(column in FlightLoader.columns for column, _ in FIELDS)
    # Internal bookkeeping must not reach a DataFrame.
    assert "row_hash" not in FlightLoader.columns
    assert "ingested_at" not in FlightLoader.columns

    # The generated weather columns are the point of the meteo loader; the raw
    # jsonb they are derived from is deliberately left behind.
    assert all(column in MeteoLoader.columns for column in WEATHER)
    assert "content" not in MeteoLoader.columns
    assert "success" in MeteoLoader.columns

    assert SonicLoader.columns == ("start_time", *SERIES)


def test_empty_results_keep_the_declared_schema():
    """An empty window is normal, so df[column] must not start raising."""
    for loader in (FlightLoader, MeteoLoader, SonicLoader):
        frame = _frame([], loader.columns)
        assert list(frame.columns) == list(loader.columns)
        assert frame.empty


def test_a_backwards_range_is_rejected_before_any_query(config):
    loader = FlightLoader(None, None, config)
    with pytest.raises(ValueError, match="start must be earlier than end"):
        loader.plan(ZONE, START + HOUR, START)


# --------------------------------------------------- real PostgreSQL


def test_an_empty_window_is_never_refetched(database, config):
    """The rule the whole design rests on.

    A window the API answers with zero rows is recorded 'ok' with rows_seen=0,
    so coverage is an ingest_run fact and not a row count. Asking again must
    not reach the API, otherwise every quiet window re-downloads forever.
    """
    seed(database)
    client = Recorder([])
    loader = MeteoLoader(client, database, config)

    first = loader.load(ZONE, START, START + HOUR)
    assert first.empty
    assert len(client.calls) > 0
    assert database.execute(
        "select count(*) as n from meteo_data"
    ).fetchone()["n"] == 0
    assert database.execute(
        "select count(*) as n from ingest_run where status = 'ok' and rows_seen = 0"
    ).fetchone()["n"] > 0

    calls_after_first = len(client.calls)
    assert loader.plan(ZONE, START, START + HOUR) == []
    second = loader.load(ZONE, START, START + HOUR)
    assert second.empty
    assert len(client.calls) == calls_after_first, "a stored empty window was re-fetched"


def test_only_the_missing_part_of_a_range_is_fetched(database, config):
    seed(database)
    client = Recorder([])
    loader = MeteoLoader(client, database, config)

    loader.load(ZONE, START, START + HOUR)
    client.calls.clear()

    # Widen the range: the stored hour must not be requested a second time.
    loader.load(ZONE, START, START + 3 * HOUR)
    requested = [call["from"] for call in client.calls]
    assert requested, "the new part of the range was not fetched"
    assert all(moment >= (START + HOUR).strftime("%Y-%m-%dT%H:%M:%SZ") for moment in requested)
    assert loader.plan(ZONE, START, START + 3 * HOUR) == []


def test_flight_rows_are_half_open_and_ordered(database, config):
    seed(database)
    payload = [
        {"icao24": "abcdef", "dateTime": (START + timedelta(minutes=30)).isoformat(),
         "callsign": "INSIDE"},
        {"icao24": "abcdef", "dateTime": (START + HOUR).isoformat(), "callsign": "BOUNDARY"},
    ]
    loader = FlightLoader(Recorder(payload), database, config)
    frame = loader.load(ZONE, START, START + HOUR)

    assert list(frame.columns) == list(FlightLoader.columns)
    # The row exactly on `end` belongs to the next window, not this one.
    assert frame["callsign"].tolist() == ["INSIDE"]
    assert frame["is_helicopter"].tolist() == [False]
    assert loader.load(ZONE, START + HOUR, START + 2 * HOUR)["callsign"].tolist() == ["BOUNDARY"]


def test_meteo_station_is_a_row_filter_and_not_part_of_coverage(database, config):
    """Scope is the zone alone: the route is queried by zoneId.

    Narrowing to a station must change the rows returned without implying the
    zone was only partly fetched, or the next station re-downloads the window.
    """
    seed(database)
    payload = [{
        "id": str(uuid4()), "zoneId": ZONE, "stationId": station,
        "dateTime": START.isoformat(), "latitude": 1, "longitude": 1,
        "content": {"current": {"temperature_2m": 12.5 + station}},
    } for station in (1, 2)]
    client = Recorder(payload)
    loader = MeteoLoader(client, database, config)

    everything = loader.load(ZONE, START, START + HOUR)
    assert sorted(everything["station_id"].tolist()) == [1, 2]
    assert everything["temperature_2m"].tolist() == [13.5, 14.5]

    calls = len(client.calls)
    narrowed = loader.load(ZONE, START, START + HOUR, station_id=2)
    assert narrowed["station_id"].tolist() == [2]
    assert len(client.calls) == calls, "filtering by station re-fetched the zone"


def test_sonic_frames_join_across_series_and_hours(database, config):
    pytest.importorskip("pyarrow.parquet")
    seed(database)
    widths = {"lfSpectrogram": 801, "vlfSpectrogram": 200, "lfAzimuth": 180,
              "vlfAzimuth": 180, "lfElevation": 45, "vlfElevation": 45}

    def payload(params):
        moment = datetime.fromisoformat(params["from"].replace("Z", "+00:00"))
        frames = {}
        for series, width in widths.items():
            # lfAzimuth is absent for the second hour: the API sends null.
            if series == "lfAzimuth" and moment >= START + HOUR:
                frames[series] = None
            else:
                frames[series] = [{"startTime": int(moment.timestamp() * 1000),
                                   "values": [1] * width}]
        return frames

    loader = SonicLoader(Recorder(payload), database, config)
    frame = loader.load(STATION, START, START + 2 * HOUR)

    assert list(frame.columns) == list(SonicLoader.columns)
    assert len(frame) >= 2
    assert frame["start_time"].is_monotonic_increasing

    complete = frame.iloc[0]
    assert sum(len(complete[series]) for series in SERIES) == 1451
    assert len(complete["lfSpectrogram"]) == 801
    assert len(complete["lfElevation"]) == 45

    # A frame kept despite one absent series, reported as NaN rather than dropped.
    later = frame[frame["start_time"] >= START + HOUR]
    assert not later.empty
    assert later["lfAzimuth"].isna().all()
    assert later["vlfAzimuth"].notna().all()


def test_sonic_manifest_reports_widths_without_opening_files(database, config):
    pytest.importorskip("pyarrow.parquet")
    seed(database)
    payload = {series: [{"startTime": int(START.timestamp() * 1000), "values": [1, 2, 3]}]
               for series in SERIES}
    loader = SonicLoader(Recorder(payload), database, config)
    loader.load(STATION, START, START + HOUR)

    entries = loader.manifest(STATION, START, START + HOUR)
    assert {entry["series"] for entry in entries} == set(SERIES)
    assert all(entry["values_per_frame"] == 3 for entry in entries)
    assert all(entry["n_frames"] >= 1 for entry in entries)


def test_a_sub_hour_range_reads_only_its_own_frames(database, config):
    pytest.importorskip("pyarrow.parquet")
    seed(database)

    def payload(params):
        moment = datetime.fromisoformat(params["from"].replace("Z", "+00:00"))
        return {series: [{"startTime": int(moment.timestamp() * 1000), "values": [1, 2]}]
                for series in SERIES}

    loader = SonicLoader(Recorder(payload), database, config)
    loader.load(STATION, START, START + HOUR)

    # Hourly files are read whole, then filtered back to the requested range.
    early = loader.read(STATION, START, START + timedelta(minutes=1))
    late = loader.read(STATION, START + timedelta(minutes=59), START + HOUR)
    assert len(early) >= 1
    assert late.empty
    assert list(late.columns) == list(SonicLoader.columns)


def test_zones_are_fetched_once_and_then_read(database, config):
    """No refresh argument: a second load must not reach the API."""
    client = Recorder([{"id": ZONE, "name": "Synthetic zone", "active": True,
                        "latMin": 0, "latMax": 2, "lngMin": 0, "lngMax": 2}])
    loader = ZonesLoader(client, database, config)

    assert loader.last_fetched() is None
    # read() alone never fetches, so an unfetched table is simply empty.
    assert loader.read().empty
    assert len(client.calls) == 0

    first = loader.load()
    assert len(client.calls) == 1
    assert list(first.columns) == list(ZonesLoader.columns)
    assert first["name"].tolist() == ["Synthetic zone"]
    assert first["lat_max"].tolist() == [2]

    assert loader.last_fetched() is not None
    second = loader.load()
    assert len(client.calls) == 1, "a static route was re-fetched"
    assert second["name"].tolist() == ["Synthetic zone"]


def test_the_station_registry_stores_every_station_and_resolves_ids(database, config):
    """sample_rate and nb_sensors come from here, not from a constant."""
    client = Recorder([
        {"id": 12, "name": STATION, "latitude": 1, "longitude": 1,
         "altitude": 400, "nbSensors": 8, "sampleRate": 1600},
        {"id": 99, "name": "ACRAS1-8", "latitude": 2, "longitude": 2,
         "altitude": 500, "nbSensors": 8, "sampleRate": 1600},
    ])
    loader = StationsLoader(client, database, config)

    frame = loader.load()
    # The whole registry is stored: any station can be a scope later.
    assert sorted(frame["name"].tolist()) == ["ACRAS1-8", STATION]
    assert frame.loc[frame["name"] == STATION, "sample_rate"].tolist() == [1600]
    assert frame.loc[frame["name"] == STATION, "nb_sensors"].tolist() == [8]

    # The sonic scope is the station name; meteo_data.station_id is a bigint.
    assert loader.station_id(STATION) == 12
    assert loader.station_id("ACRAS1-8") == 99
    assert loader.station_id("ACRAS9-9") is None
    assert len(client.calls) == 1, "station_id() re-fetched the registry"


def test_a_static_loader_refetches_on_request(database, config):
    """New zones added upstream are invisible without refetch=True."""
    zones = [{"id": ZONE, "name": "First zone", "latMin": 0, "latMax": 2,
              "lngMin": 0, "lngMax": 2}]
    client = Recorder(lambda params=None: list(zones))
    loader = ZonesLoader(client, database, config)

    assert loader.load()["name"].tolist() == ["First zone"]
    zones.append({"id": "00000000-0000-0000-0000-000000000002", "name": "Added zone",
                  "latMin": 3, "latMax": 4, "lngMin": 3, "lngMax": 4})

    # Without refetch the new zone is never seen, however often load() is called.
    assert loader.load()["name"].tolist() == ["First zone"]
    assert len(client.calls) == 1

    assert sorted(loader.load(refetch=True)["name"].tolist()) == ["Added zone", "First zone"]
    assert len(client.calls) == 2

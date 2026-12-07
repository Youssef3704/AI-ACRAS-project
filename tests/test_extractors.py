"""Synthetic API fixtures: no restricted flight or weather records."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from acras.api import stamp
from acras.config import Config
from acras.extractors.flight import FlightExtractor
from acras.extractors.meteo import MeteoExtractor
from acras.extractors.reference import StationsExtractor, ZonesExtractor
from acras.extractors.sonic import SERIES, SonicExtractor


STATION = "ACRAS2-8"
ZONE = "00000000-0000-0000-0000-000000000001"
OTHER_ZONE = "00000000-0000-0000-0000-000000000002"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
END = START + timedelta(seconds=10)


def flight(moment=START):
    return {
        "icao24": "abcdef", "dateTime": moment.isoformat(), "callsign": "TEST",
        "source": "synthetic", "icaoTypeCode": "TEST", "sourceId": None,
    }


def test_flight_hash_is_scoped_stable_and_ignores_expiring_photo_urls(config):
    extractor = FlightExtractor(None, None, config)
    first = flight()
    first["photoUrl"] = "https://example.invalid/expired"
    second = {**first, "photoUrl": "https://example.invalid/replacement"}
    left = extractor.to_rows(ZONE, [first], START, END)[0]
    right = extractor.to_rows(ZONE, [second], START, END)[0]
    other = extractor.to_rows(OTHER_ZONE, [first], START, END)[0]
    assert left == right
    assert left[0] != other[0]
    mapped = dict(zip(extractor.columns, left))
    assert mapped["callsign"] == "TEST"
    assert mapped["source_id"] is None
    assert "is_helicopter" not in mapped


def test_flight_keeps_subsecond_observations_and_excludes_shared_end(config):
    extractor = FlightExtractor(None, None, config)
    payload = [flight(START), flight(END - timedelta(microseconds=100)), flight(END)]
    rows = extractor.to_rows(ZONE, payload, START, END)
    assert len(rows) == 2
    assert dict(zip(extractor.columns, rows[-1]))["date_time"] == END - timedelta(microseconds=100)


def test_weather_preserves_grid_points_raw_content_and_units(config):
    extractor = MeteoExtractor(None, None, config)
    content = {"current": {"temperature_2m": 12.5}, "current_units": {"temperature_2m": "C"}}
    payload = [
        {"id": ZONE, "zoneId": ZONE, "dateTime": START.isoformat(), "latitude": 1,
         "longitude": 2, "content": content},
        {"id": OTHER_ZONE, "zoneId": ZONE, "dateTime": START.isoformat(), "latitude": 1,
         "longitude": 3, "content": content},
        {"id": ZONE, "zoneId": ZONE, "dateTime": END.isoformat(), "content": content},
    ]
    rows = extractor.to_rows(ZONE, payload, START, END)
    assert len(rows) == 2
    assert rows[0][0] != rows[1][0]
    assert rows[0][-1].obj == content
    assert rows[0][-1].obj["current_units"] == content["current_units"]
    with pytest.raises(ValueError, match="unexpected zoneId"):
        extractor.to_rows(OTHER_ZONE, payload[:1], START, END)


def test_empty_weather_records_do_not_fail_the_window(config):
    """A content-less reading costs its own record, never the whole window.

    The route returns records with `content: null` -- a reading it was asked
    for and did not get -- mixed in with good ones. Raising on the first of
    them discarded the window, so 32 empty records lost 393 valid ones on
    2026-10-05, and weather ended up absent from 48% of the first build's rows
    and 99% of its validation split. Measured against the live API before the
    fix: 2026-07-10 returned 200 usable records and 225 empty, and wrote none.
    """
    extractor = MeteoExtractor(None, None, config)
    content = {"current": {"temperature_2m": 12.5}}
    payload = [
        {"id": ZONE, "zoneId": ZONE, "dateTime": START.isoformat(), "content": None},
        {"id": ZONE, "zoneId": ZONE, "dateTime": START.isoformat(), "latitude": 1,
         "longitude": 2, "content": content},
        {"id": OTHER_ZONE, "zoneId": ZONE, "dateTime": START.isoformat(),
         "success": False, "httpStatusCode": 502, "content": None},
    ]
    rows = extractor.to_rows(ZONE, payload, START, END)
    assert len(rows) == 1, "the one good record must survive its empty neighbours"
    assert rows[0][-1].obj == content

    # All empty is not an error either: the window is simply covered with no rows,
    # which is what stops it being re-requested forever.
    assert extractor.to_rows(ZONE, [payload[0], payload[2]], START, END) == []

    # A content that is neither absent nor an object means the response shape
    # changed, and that must still fail loudly rather than be skipped.
    for broken in ("nope", 12, [1, 2]):
        with pytest.raises(ValueError, match="must be a JSON object or null"):
            extractor.to_rows(
                ZONE,
                [{"id": ZONE, "zoneId": ZONE, "dateTime": START.isoformat(),
                  "content": broken}],
                START,
                END,
            )


def test_acoustic_series_at_the_same_time_remain_distinct(config):
    extractor = SonicExtractor(None, None, config)
    epoch_ms = int(START.timestamp() * 1000)
    payload = {series: [
        {"startTime": epoch_ms, "values": [1, 2]},
        {"startTime": epoch_ms + 10_000, "values": [3, 4]},
    ] for series in SERIES}
    rows = extractor.to_rows(STATION, payload, START, END)
    assert len(rows) == 6
    assert {row[1] for row in rows} == set(SERIES)
    assert {row[2] for row in rows} == {START}
    invalid = deepcopy(payload)
    invalid[SERIES[0]][0]["values"] = [float("nan")]
    with pytest.raises(ValueError, match="finite numbers"):
        extractor.to_rows(STATION, invalid, START, END)
    invalid = deepcopy(payload)
    invalid[SERIES[0]][0]["startTime"] = "not epoch milliseconds"
    with pytest.raises(ValueError, match="epoch milliseconds"):
        extractor.to_rows(STATION, invalid, START, END)


def test_absent_acoustic_series_do_not_fail_the_window(config):
    """The API sends null for a missing band or array.

    Failing the window would discard the series that did arrive and the retry
    would fail identically forever, so absent series are skipped instead.
    """
    extractor = SonicExtractor(None, None, config)
    epoch_ms = int(START.timestamp() * 1000)
    payload = {series: [{"startTime": epoch_ms, "values": [1, 2]}] for series in SERIES}

    nulled = dict(payload, lfAzimuth=None)
    rows = extractor.to_rows(STATION, nulled, START, END)
    assert {row[1] for row in rows} == set(SERIES) - {"lfAzimuth"}

    absent = {s: v for s, v in payload.items() if s != "vlfElevation"}
    rows = extractor.to_rows(STATION, absent, START, END)
    assert {row[1] for row in rows} == set(SERIES) - {"vlfElevation"}

    # No rows, but no exception: the window is recorded 'ok' and not re-fetched.
    assert extractor.to_rows(STATION, {s: None for s in SERIES}, START, END) == []

    null_values = deepcopy(payload)
    null_values[SERIES[0]] = [
        {"startTime": epoch_ms, "values": None},
        {"startTime": epoch_ms + 1_000, "values": [3, 4]},
    ]
    rows = extractor.to_rows(STATION, null_values, START, END)
    assert [row[3] for row in rows if row[1] == SERIES[0]] == [[3, 4]]

    # A schema change is still an error; an absent measurement is not.
    with pytest.raises(ValueError, match="Unexpected acoustic series"):
        extractor.to_rows(STATION, dict(payload, newSeries=[]), START, END)
    with pytest.raises(ValueError, match="frame array or null"):
        extractor.to_rows(STATION, dict(payload, lfAzimuth="nope"), START, END)


@pytest.mark.parametrize("cls,scope,selector", [
    (FlightExtractor, ZONE, "zoneId"),
    (MeteoExtractor, ZONE, "zoneId"),
    (SonicExtractor, STATION, "stationName"),
])
def test_scope_selectors_and_utc_conversion(config, cls, scope, selector):
    params = cls(None, None, config).params(
        scope, START.astimezone(timezone(timedelta(hours=1))), END
    )
    assert params == {"from": "2025-01-01T00:00:00Z", "to": "2025-01-01T00:00:10Z", selector: scope}


@pytest.mark.parametrize("cls,scope,duration", [
    (FlightExtractor, ZONE, timedelta(hours=1, seconds=1)),
    (MeteoExtractor, ZONE, timedelta(days=1, seconds=1)),
    (SonicExtractor, STATION, timedelta(hours=1, seconds=1)),
])
def test_api_limits_are_enforced(config, cls, scope, duration):
    with pytest.raises(ValueError, match="at most"):
        cls(None, None, config).params(scope, START, START + duration)


def test_reference_mappings_use_nested_account_and_station_registry(config):
    zone = ZonesExtractor(None, None, config)
    rows = zone.to_rows([{
        "id": ZONE, "name": "Synthetic zone", "account": {"id": 1, "name": "Test"},
        "latMin": 1, "latMax": 2, "lngMin": 3, "lngMax": 4,
    }])
    assert dict(zip(zone.columns, rows[0]))["account_id"] == 1
    station = StationsExtractor(None, None, config)
    rows = station.to_rows([{
        "id": 1, "name": "ACRAS1-8", "latitude": 1.5, "longitude": 3.5,
    }, {
        "id": 2, "name": STATION, "latitude": 1.5, "longitude": 3.5,
        "altitude": 100, "nbSensors": 8, "sampleRate": 1600,
    }])
    assert station.path == "/station-registry"
    # The whole registry is stored; which stations get acoustic data is chosen
    # per call, and resolving any station's id needs all of them here.
    assert len(rows) == 2
    stored = {dict(zip(station.columns, row))["name"]: dict(zip(station.columns, row))
              for row in rows}
    assert set(stored) == {"ACRAS1-8", STATION}
    assert stored[STATION]["sample_rate"] == 1600


def test_query_timestamps_require_timezone_and_do_not_truncate_fractional_seconds():
    with pytest.raises(ValueError, match="timezone"):
        stamp(START.replace(tzinfo=None))
    with pytest.raises(ValueError, match="whole seconds"):
        stamp(START.replace(microsecond=1000))


def test_config_repr_does_not_expose_credentials(config):
    assert config.api_key not in repr(config)
    assert config.database_url not in repr(config)


def test_an_empty_registry_is_not_marked_successful(config):
    with pytest.raises(ValueError, match="registry is empty"):
        StationsExtractor(None, None, config).to_rows([])


def test_any_station_can_be_extracted(config):
    """Station is a scope, not a setting: nothing hardcodes one name."""
    extractor = SonicExtractor(None, None, config)
    assert extractor.params("ACRAS1-8", START, END)["stationName"] == "ACRAS1-8"
    assert extractor.to_rows("ACRAS1-8", {}, START, END) == []

    epoch_ms = int(START.timestamp() * 1000)
    payload = {series: [{"startTime": epoch_ms, "values": [1, 2]}] for series in SERIES}
    for name in ("ACRAS1-8", STATION, "ACRAS9-9"):
        rows = extractor.to_rows(name, payload, START, END)
        assert {row[0] for row in rows} == {name}

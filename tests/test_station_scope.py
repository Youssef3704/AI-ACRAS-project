"""Every zone-based run must use a zone covering at least one chosen station."""

from types import SimpleNamespace

import pytest

from scripts.download_data import verify_scopes


class Cursor:
    def __init__(self, stations, zones=()):
        self.stations = list(stations)
        self.zones = iter(zones)
        self.params = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, query, params):
        self.params.append(params)

    def fetchall(self):
        return self.stations

    def fetchone(self):
        return next(self.zones)


def connection(cur):
    return SimpleNamespace(cursor=lambda: cur)


def test_zone_verification_looks_up_exactly_the_selected_stations():
    cur = Cursor(
        stations=[{"name": "ACRAS2-8", "latitude": 1, "longitude": 2}],
        zones=[{"lat_min": 0, "lat_max": 2, "lng_min": 1, "lng_max": 3}],
    )
    verify_scopes(connection(cur), ["synthetic-zone"], ["ACRAS2-8"])
    assert cur.params[0] == (["ACRAS2-8"],)


def test_a_zone_containing_any_selected_station_is_accepted():
    """Several stations: a zone needs to contain one of them, not all."""
    cur = Cursor(
        stations=[
            {"name": "ACRAS2-8", "latitude": 9, "longitude": 9},
            {"name": "ACRAS1-8", "latitude": 1, "longitude": 2},
        ],
        zones=[{"lat_min": 0, "lat_max": 2, "lng_min": 1, "lng_max": 3}],
    )
    verify_scopes(connection(cur), ["synthetic-zone"], ["ACRAS2-8", "ACRAS1-8"])


def test_every_selected_zone_must_contain_a_selected_station():
    cur = Cursor(
        stations=[{"name": "ACRAS2-8", "latitude": 1, "longitude": 2}],
        zones=[
            {"lat_min": 0, "lat_max": 2, "lng_min": 1, "lng_max": 3},
            {"lat_min": 5, "lat_max": 6, "lng_min": 5, "lng_max": 6},
        ],
    )
    with pytest.raises(ValueError, match="contains none of the selected stations"):
        verify_scopes(connection(cur), ["inside-zone", "outside-zone"], ["ACRAS2-8"])


def test_an_unknown_station_name_is_rejected():
    cur = Cursor(stations=[{"name": "ACRAS2-8", "latitude": 1, "longitude": 2}])
    with pytest.raises(ValueError, match="Not in the station registry: ACRAS9-9"):
        verify_scopes(connection(cur), ["synthetic-zone"], ["ACRAS2-8", "ACRAS9-9"])


def test_missing_station_coordinates_prevent_unverified_zone_downloads():
    cur = Cursor(stations=[{"name": "ACRAS2-8", "latitude": None, "longitude": None}])
    with pytest.raises(ValueError, match="coordinates are missing"):
        verify_scopes(connection(cur), ["synthetic-zone"], ["ACRAS2-8"])


def test_one_located_station_does_not_excuse_another_without_coordinates():
    """Every station is verified, not just enough of them to pass the zone test.

    A station with no position cannot be checked against any zone, so letting
    it through on a different station's coordinates would download unverified
    acoustic data for it.
    """
    cur = Cursor(
        stations=[
            {"name": "ACRAS2-8", "latitude": 1, "longitude": 2},
            {"name": "ACRAS1-8", "latitude": None, "longitude": None},
        ],
        zones=[{"lat_min": 0, "lat_max": 2, "lng_min": 1, "lng_max": 3}],
    )
    with pytest.raises(ValueError, match="coordinates are missing from the registry: ACRAS1-8"):
        verify_scopes(connection(cur), ["synthetic-zone"], ["ACRAS2-8", "ACRAS1-8"])


def test_a_zone_only_run_skips_station_verification():
    """Flight and weather alone select no station, so there is nothing to check."""
    cur = Cursor(stations=[])
    verify_scopes(connection(cur), ["synthetic-zone"], [])
    assert cur.params == []

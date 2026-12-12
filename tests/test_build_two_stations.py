"""A whole `build_detection_dataset` run over two stations.

Offline and synthetic. The loaders are stubs: one helicopter passes over each
station, on different days, so each station has one day with positives and one
quiet day. What must hold is that nothing of one station -- label, audio or
quiet-day verdict -- reaches the rows of the other.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from acras.dataset_preparation.dataset import (
    VALUES_PER_FRAME,
    WEATHER_COLUMNS,
    DatasetSpec,
    build_detection_dataset,
)
from acras.dataset_preparation.labelling import LabelSpec
from acras.extractors.sonic import SERIES

T = 20                                   # history_seconds; must exceed o+d=15
WIDTHS = (801, 180, 45, 200, 180, 45)
# 11 km apart, so a helicopter over one is outside the other's 5 km.
STATIONS = {"ACRAS2-8": (46.30, 6.18), "ACRAS1-8": (46.40, 6.18)}
PASSES = {"ACRAS2-8": "2025-08-08 10:00:00", "ACRAS1-8": "2025-08-09 12:00:00"}


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


def stored_value(station: str, second: int) -> int:
    """What every value of a fake frame holds: its second, and whose it is."""
    return second % 10_000 + (10_000 if station == "ACRAS1-8" else 0)


class FakeStations:
    def load(self):
        return pd.DataFrame([{"name": name, "latitude": lat, "longitude": lon}
                             for name, (lat, lon) in STATIONS.items()])


class FakeFlight:
    """One observation per second for a minute, straight above each station."""

    def __init__(self):
        self.observations = pd.concat([
            pd.DataFrame({
                "date_time": pd.date_range(at(PASSES[name]), periods=60, freq="1s"),
                "latitude": lat, "longitude": lon, "geo_altitude_m": 300.0,
                "icao24": f"heli-{name}", "icao_type_code": "EC45",
            })
            for name, (lat, lon) in STATIONS.items()
        ], ignore_index=True)

    def load(self, zone_id, start, end):
        times = self.observations["date_time"]
        return self.observations[(times >= start) & (times <= end)].reset_index(drop=True)


class FakeMeteo:
    def load(self, scope, start, end):
        times = pd.date_range(start, end, freq="15min")
        return pd.DataFrame({"date_time": times, "latitude": 46.35, "longitude": 6.18, "success": True,
                             **{column: 1.0 for column in WEATHER_COLUMNS}})


class FakeSonic:
    def read(self, station, start, end):
        stamps = pd.date_range(start, end, freq="1s", inclusive="left")
        values = [stored_value(station, int(stamp.timestamp())) for stamp in stamps]
        return pd.DataFrame({
            "start_time": stamps,
            **{series: [np.full(width, value, dtype="int64") for value in values]
               for series, width in zip(SERIES, WIDTHS)},
        })

    load = read


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("two-stations")
    manifest = build_detection_dataset(
        out_dir=out, name="two", flight=FakeFlight(), sonic=FakeSonic(), meteo=FakeMeteo(),
        stations=FakeStations(), zone_id="synthetic-zone", station_names=list(STATIONS),
        start=at("2025-08-08 00:00:00"), end=at("2025-08-10 00:00:00"),
        spec=DatasetSpec(label=LabelSpec(history_seconds=T), quiet_day_negatives=60,
                         quiet_day_block_seconds=30),
    )
    root = out / "two"
    rows = pd.read_parquet(root / "rows.parquet")
    segments = pd.read_parquet(root / "segments.parquet")
    frames = np.memmap(root / "frames.bin", dtype="int16", mode="r").reshape(-1, VALUES_PER_FRAME)
    return manifest, rows, segments, frames


def test_both_stations_are_written_once(built):
    manifest, rows, segments, frames = built
    assert manifest["stations"] == list(STATIONS)
    assert set(rows["station"]) == set(STATIONS)
    assert not rows.duplicated(["station", "moment"]).any()
    assert segments["segment_id"].is_unique
    assert segments["n_frames"].sum() == len(frames)


def test_each_row_reads_its_own_stations_audio(built):
    _, rows, segments, frames = built
    owner = segments.set_index("segment_id")["station"]
    assert (rows["segment_id"].map(owner) == rows["station"]).all()
    for row in rows.itertuples():
        second = int(row.moment.timestamp())
        expected = [stored_value(row.station, s) for s in range(second - T + 1, second + 1)]
        window = frames[row.position - T + 1: row.position + 1]
        assert window[:, 0].tolist() == expected
        assert window[:, -1].tolist() == expected


@pytest.mark.parametrize("station", list(STATIONS))
def test_labels_belong_to_the_station(built, station):
    _, rows, _, _ = built
    positive = rows[(rows["station"] == station) & rows["present"]]
    # 60 s of observations, heard for 15 s more
    assert len(positive) == 75
    assert positive["moment"].min() == pd.Timestamp(PASSES[station], tz="UTC")
    assert {tuple(ids) for ids in positive["icao24"]} == {(f"heli-{station}",)}


@pytest.mark.parametrize("station, quiet_day", [("ACRAS2-8", "2025-08-09"),
                                                ("ACRAS1-8", "2025-08-08")])
def test_a_day_is_quiet_for_one_station_only(built, station, quiet_day):
    _, rows, _, _ = built
    of_station = rows[rows["station"] == station]
    quiet = of_station[of_station["source"] == "quiet"]
    assert len(quiet) == 60
    assert set(quiet["group_day"].astype(str)) == {quiet_day}
    # a quiet day gives nothing but quiet-day rows
    assert (of_station[of_station["group_day"].astype(str) == quiet_day]["source"] == "quiet").all()

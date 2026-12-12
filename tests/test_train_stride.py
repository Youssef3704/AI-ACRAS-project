"""Thinning the training rows keeps them a whole stride apart, one station at a time."""

import pandas as pd

from acras.training.train import thin_rows


def rows(station_seconds):
    start = pd.Timestamp("2026-01-01", tz="UTC")
    return pd.DataFrame(
        [{"station": s, "moment": start + pd.Timedelta(seconds=sec), "present": 0} for s, sec in station_seconds]
    )


def seconds_of(frame):
    start = pd.Timestamp("2026-01-01", tz="UTC")
    return sorted(((frame["moment"] - start).dt.total_seconds()).astype(int))


def test_keeps_rows_a_stride_apart():
    out = thin_rows(rows([("a", s) for s in range(0, 200)]), stride=60)
    assert seconds_of(out) == [0, 60, 120, 180]


def test_a_gap_restarts_the_count():
    out = thin_rows(rows([("a", s) for s in (0, 10, 20, 500, 510, 560)]), stride=60)
    assert seconds_of(out) == [0, 500, 560]


def test_stations_are_thinned_separately_and_order_does_not_matter():
    shuffled = rows([("b", 30), ("a", 61), ("a", 0), ("b", 0), ("b", 91), ("a", 30)])
    out = thin_rows(shuffled, stride=60)
    assert sorted(zip(out["station"], seconds_of_series(out))) == [("a", 0), ("a", 61), ("b", 0), ("b", 91)]


def seconds_of_series(frame):
    start = pd.Timestamp("2026-01-01", tz="UTC")
    return list(((frame["moment"] - start).dt.total_seconds()).astype(int))


def test_stride_one_keeps_everything():
    out = thin_rows(rows([("a", s) for s in range(5)]), stride=1)
    assert len(out) == 5

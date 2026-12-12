"""The smoothing averages the last seconds of one station, and only where the window is whole."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from smooth_scores import smooth_scores  # noqa: E402


def test_mean_of_the_last_seconds_with_a_whole_window():
    logits = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    stations = np.array(["a"] * 5)
    seconds = np.arange(100, 105)
    smoothed, whole = smooth_scores(logits, stations, seconds, window=3)
    assert whole.tolist() == [False, False, True, True, True]
    assert smoothed[2:].tolist() == [2.0, 3.0, 4.0]


def test_a_gap_in_time_leaves_no_window():
    logits = np.array([1.0, 2.0, 3.0, 4.0])
    seconds = np.array([100, 101, 103, 104])  # 102 is missing
    smoothed, whole = smooth_scores(logits, np.array(["a"] * 4), seconds, window=2)
    assert whole.tolist() == [False, True, False, True]
    assert smoothed[1] == 1.5 and smoothed[3] == 3.5


def test_stations_are_not_mixed_and_input_order_does_not_matter():
    # Two stations at the same seconds, rows interleaved and out of time order.
    stations = np.array(["a", "b", "a", "b", "a", "b"])
    seconds = np.array([102, 101, 100, 100, 101, 102])
    logits = np.array([30.0, 2.0, 10.0, 1.0, 20.0, 3.0])
    smoothed, whole = smooth_scores(logits, stations, seconds, window=3)
    assert whole.tolist() == [True, False, False, False, False, True]
    assert smoothed[0] == pytest.approx(20.0)  # station a: 10, 20, 30
    assert smoothed[5] == pytest.approx(2.0)  # station b: 1, 2, 3


def test_fraction_counts_the_seconds_above_the_cutoff():
    logits = np.array([-1.0, 1.0, 2.0, -3.0])
    smoothed, _ = smooth_scores(logits, np.array(["a"] * 4), np.arange(4), window=2, how="fraction", cutoff=0.0)
    assert smoothed[1:].tolist() == [0.5, 1.0, 0.5]


def test_window_of_one_changes_nothing():
    logits = np.array([0.3, -1.2, 4.0])
    smoothed, whole = smooth_scores(logits, np.array(["a"] * 3), np.array([5, 9, 20]), window=1)
    assert whole.all() and np.allclose(smoothed, logits)

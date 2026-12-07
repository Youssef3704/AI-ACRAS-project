"""The invariant check over a finished dataset.

Builds tiny datasets on disk -- two segments, a handful of rows -- and breaks
one invariant at a time. The one that matters is a row whose history reaches
back past the start of its own segment: training slices
`frames[position - t + 1 : position + 1]` with no bounds check, so such a row
yields a window spliced from two recordings hours apart, and nothing
downstream would notice.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from acras.dataset_preparation.dataset import VALUES_PER_FRAME
from acras.dataset_preparation.verify import check_dataset, describe_dataset

T = 20
FRAME_BYTES = VALUES_PER_FRAME * 2
DAY = "2025-08-08"

#: Two segments, 50 frames each, four hours apart in time but adjacent in the file.
SEGMENTS = [
    {"segment_id": 7, "station": "ACRAS2-8", "start": f"{DAY} 10:00:00", "n_frames": 50,
     "position": 0},
    {"segment_id": 8, "station": "ACRAS2-8", "start": f"{DAY} 14:00:00", "n_frames": 50,
     "position": 50},
]


def build(root: Path, *, offsets=range(T - 1, 50), n_frames=100, frame_count=None,
          segments=SEGMENTS, position_shift=0, end_time_shift=0) -> Path:
    """Write a dataset whose rows sit at `offsets` seconds into each segment."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "frames.bin").write_bytes(b"\0" * ((frame_count or n_frames) * FRAME_BYTES))

    pd.DataFrame([
        {"segment_id": s["segment_id"], "station": s["station"],
         "start_time": pd.Timestamp(s["start"], tz="UTC"),
         "end_time": pd.Timestamp(s["start"], tz="UTC")
                     + pd.Timedelta(seconds=s["n_frames"] - 1 + end_time_shift),
         "n_frames": s["n_frames"], "position": s["position"]}
        for s in segments
    ]).to_parquet(root / "segments.parquet")

    pd.DataFrame([
        {"moment": pd.Timestamp(s["start"], tz="UTC") + pd.Timedelta(seconds=offset),
         "station": s["station"], "segment_id": s["segment_id"],
         "position": s["position"] + offset + position_shift,
         "present": offset % 3 == 0,
         "source": "positive" if offset % 3 == 0 else "random",
         "group_day": pd.Timestamp(s["start"]).date()}
        for s in segments for offset in offsets
    ]).to_parquet(root / "rows.parquet")

    (root / "manifest.json").write_text(json.dumps({
        "name": root.name, "stations": ["ACRAS2-8"],
        "range": {"start": f"{DAY}T00:00:00+00:00", "end": f"{DAY}T23:59:59+00:00"},
        "spec": {"history_seconds": T, "offset_seconds": 0, "window_seconds": 16,
                 "radius_m": 5000},
        "frames": {"shape": [n_frames, VALUES_PER_FRAME],
                   "bytes": n_frames * FRAME_BYTES},
        "counts": {"segments": len(segments), "group_days": 1},
    }))
    return root


def test_an_honest_build_has_no_problems(tmp_path):
    assert check_dataset(build(tmp_path / "ok")) == []


def test_the_earliest_row_is_at_offset_t_minus_one(tmp_path):
    """t-1 is the boundary: that row's window starts exactly at the segment start."""
    assert check_dataset(build(tmp_path / "edge", offsets=[T - 1])) == []


def test_a_history_reaching_past_its_segment_is_caught(tmp_path):
    problems = check_dataset(build(tmp_path / "crosses", offsets=[T - 2]))
    assert len(problems) == 1
    assert "splices two recordings" in problems[0]
    assert "2 rows" in problems[0]            # one per segment


@pytest.mark.parametrize("offset, caught", [(T - 1, False), (T - 2, True), (0, True)])
def test_the_boundary_is_exactly_t_minus_one(tmp_path, offset, caught):
    problems = check_dataset(build(tmp_path / f"off{offset}", offsets=[offset]))
    assert bool(problems) is caught


def test_a_shorter_history_accepts_more_rows(tmp_path):
    """The same dataset is valid for any t at or below the one it was built for."""
    root = build(tmp_path / "shorter", offsets=[10])
    assert check_dataset(root) != []                              # t=20 from the manifest
    assert check_dataset(root, history_seconds=11) == []           # 10 frames of history


def test_a_truncated_frames_file_is_caught(tmp_path):
    problems = check_dataset(build(tmp_path / "short", frame_count=90))
    assert len(problems) == 1
    assert "Truncated transfer" in problems[0]


def test_a_row_pointing_outside_its_segment_is_caught(tmp_path):
    problems = check_dataset(build(tmp_path / "shifted", position_shift=7))
    assert any("outside the segment they name" in p for p in problems)
    assert any("the index and the clock disagree" in p for p in problems)


def test_segments_that_do_not_tile_the_file_are_caught(tmp_path):
    gapped = [SEGMENTS[0], {**SEGMENTS[1], "position": 60}]       # 10-frame hole
    problems = check_dataset(build(tmp_path / "gapped", segments=gapped))
    assert any("do not start where the previous one ended" in p for p in problems)


def test_a_wrong_end_time_is_caught(tmp_path):
    problems = check_dataset(build(tmp_path / "endtime", end_time_shift=1))
    assert any("end_time is not start_time + n_frames - 1" in p for p in problems)


def test_an_orphan_segment_id_is_caught(tmp_path):
    root = build(tmp_path / "orphan")
    rows = pd.read_parquet(root / "rows.parquet")
    rows.loc[0, "segment_id"] = 999
    rows.to_parquet(root / "rows.parquet")
    problems = check_dataset(root)
    assert any("not in segments.parquet" in p for p in problems)


def test_describe_reports_the_counts(tmp_path):
    text = describe_dataset(build(tmp_path / "described"))
    assert "62 rows" in text and "ACRAS2-8" in text and "t=20s" in text

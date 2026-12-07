"""Check a finished dataset against the invariants training relies on.

Training slices `frames[position - t + 1 : position + 1]` with no bounds check
and no segment lookup. That is only safe if every row's whole window lies
inside the one segment the row was placed in -- otherwise a window silently
splices the end of one recording onto the start of another, minutes or hours
apart, and the model trains on audio that never existed.

Everything here is index arithmetic over `rows.parquet` and
`segments.parquet`. No audio is read, so it costs a second or two on the full
dataset and can run anywhere: after the build, and again on the cluster after
the transfer, where it doubles as proof that 5 GB arrived intact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .dataset import VALUES_PER_FRAME

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

FRAME_BYTES = VALUES_PER_FRAME * 2


def _examples(frame: "pd.DataFrame", columns: list[str], limit: int = 3) -> str:
    rows = frame.loc[:, columns].head(limit).to_dict("records")
    return "; ".join(str(row) for row in rows)


def check_dataset(root: Path | str, *, history_seconds: int | None = None) -> list[str]:
    """Return a list of problems. Empty means the dataset is internally consistent.

    `history_seconds` defaults to what the manifest says the build used, which
    is the value the placement guarantee was made for.
    """
    import numpy as np
    import pandas as pd

    root = Path(root)
    problems: list[str] = []

    manifest = json.loads((root / "manifest.json").read_text())
    n_frames = int(manifest["frames"]["shape"][0])
    if history_seconds is None:
        history_seconds = int(manifest["spec"]["history_seconds"])
    t = int(history_seconds)

    # --- frames.bin is the size the manifest claims -------------------------
    size = (root / "frames.bin").stat().st_size
    if size != n_frames * FRAME_BYTES:
        problems.append(
            f"frames.bin is {size:,} bytes but the manifest says "
            f"{n_frames * FRAME_BYTES:,} ({n_frames:,} frames). "
            f"{'Truncated transfer.' if size < n_frames * FRAME_BYTES else 'Longer than expected.'}"
        )

    segments = pd.read_parquet(root / "segments.parquet")
    rows = pd.read_parquet(
        root / "rows.parquet", columns=["moment", "station", "segment_id", "position", "present"]
    )

    # --- the segments tile the file, in order, with no gap or overlap -------
    ordered = segments.sort_values("position").reset_index(drop=True)
    expected = np.concatenate([[0], ordered["n_frames"].to_numpy("int64").cumsum()[:-1]])
    drift = ordered["position"].to_numpy("int64") != expected
    if drift.any():
        first = int(np.flatnonzero(drift)[0])
        problems.append(
            f"{int(drift.sum()):,} of {len(ordered):,} segments do not start where the "
            f"previous one ended; first at segment_id "
            f"{int(ordered.loc[first, 'segment_id'])}: position "
            f"{int(ordered.loc[first, 'position'])}, expected {int(expected[first])}"
        )
    total = int(segments["n_frames"].sum())
    if total != n_frames:
        problems.append(
            f"segment n_frames sum to {total:,} but frames.bin holds {n_frames:,}"
        )

    # --- end_time is the last frame's own second, so the span is n_frames-1 --
    span = (segments["end_time"] - segments["start_time"]).dt.total_seconds()
    wrong = segments.loc[span != segments["n_frames"] - 1]
    if len(wrong):
        problems.append(
            f"{len(wrong):,} segments whose end_time is not start_time + n_frames - 1: "
            f"{_examples(wrong, ['segment_id', 'start_time', 'end_time', 'n_frames'])}"
        )

    # --- every row names a real segment ------------------------------------
    joined = rows.merge(
        segments[["segment_id", "start_time", "n_frames", "position"]],
        on="segment_id",
        how="left",
        suffixes=("", "_seg"),
    )
    orphan = joined.loc[joined["position_seg"].isna()]
    if len(orphan):
        problems.append(
            f"{len(orphan):,} rows name a segment_id that is not in segments.parquet: "
            f"{_examples(orphan, ['moment', 'segment_id', 'position'])}"
        )
        joined = joined.loc[joined["position_seg"].notna()]

    position = joined["position"].to_numpy("int64")
    base = joined["position_seg"].to_numpy("int64")
    length = joined["n_frames"].to_numpy("int64")

    # --- the row's own frame is inside its segment -------------------------
    outside = (position < base) | (position > base + length - 1)
    if outside.any():
        problems.append(
            f"{int(outside.sum()):,} rows sit outside the segment they name: "
            f"{_examples(joined.loc[outside], ['moment', 'segment_id', 'position'])}"
        )

    # --- the whole window is inside it: THE check training depends on ------
    crosses = position - (t - 1) < base
    if crosses.any():
        worst = joined.loc[crosses].assign(short_by=(base - (position - (t - 1)))[crosses])
        problems.append(
            f"{int(crosses.sum()):,} rows whose {t}-second history reaches back past the "
            f"start of their own segment, so the window splices two recordings: "
            f"{_examples(worst, ['moment', 'segment_id', 'position', 'short_by'])}"
        )

    # --- position agrees with the clock, so nothing drifted ---------------
    into = (joined["moment"] - joined["start_time"]).dt.total_seconds().to_numpy("int64")
    mismatch = position - base != into
    if mismatch.any():
        problems.append(
            f"{int(mismatch.sum()):,} rows where position - segment.position does not equal "
            f"moment - segment.start_time, so the index and the clock disagree: "
            f"{_examples(joined.loc[mismatch], ['moment', 'segment_id', 'position'])}"
        )

    # --- nothing points past the end of the file --------------------------
    if len(position) and int(position.max()) >= n_frames:
        over = joined.loc[position >= n_frames]
        problems.append(
            f"{len(over):,} rows point at a frame beyond frames.bin ({n_frames:,} frames): "
            f"{_examples(over, ['moment', 'segment_id', 'position'])}"
        )

    return problems


def describe_dataset(root: Path | str) -> str:
    """A few lines about what is in the dataset, for a log or the write-up."""
    import pandas as pd

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    rows = pd.read_parquet(root / "rows.parquet", columns=["present", "source", "group_day"])
    counts = manifest["counts"]
    frames = manifest["frames"]
    by_source = rows["source"].value_counts().to_dict()
    positives = int(rows["present"].sum())
    lines = [
        f"{manifest['name']}: {len(rows):,} rows, {positives:,} positive "
        f"({positives / max(len(rows), 1):.1%})",
        f"  range      {manifest['range']['start'][:10]} .. {manifest['range']['end'][:10]}"
        f"   ({counts['group_days']:,} days with rows)",
        f"  stations   {', '.join(manifest['stations'])}",
        f"  frames     {frames['shape'][0]:,} x {frames['shape'][1]} int16"
        f"   ({frames['bytes'] / 1e9:.2f} GB)   {counts['segments']:,} segments",
        f"  history    t={manifest['spec']['history_seconds']}s  "
        f"offset={manifest['spec']['offset_seconds']}s  "
        f"window={manifest['spec']['window_seconds']}s  "
        f"radius={manifest['spec']['radius_m']:,.0f} m",
        f"  negatives  {by_source}",
    ]
    return "\n".join(lines)

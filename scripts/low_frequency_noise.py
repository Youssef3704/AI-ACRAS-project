"""How often are seconds WITHOUT a helicopter loud at low frequencies?

    python scripts/low_frequency_noise.py data/datasets/detection-acras2-8-v3
    python scripts/low_frequency_noise.py data/datasets/detection-acras2-8-v3 --band 20 40

The level of a second is the mean dB over the band, in the one frame of that
row. The default threshold is the median level of the helicopter rows. Direction
is the strongest bin of `lfAzimuth` (clockwise from north), whatever the band.
Negatives flagged in `ring.parquet` are left out, if that file exists.

Shares are of the rows in the dataset, not of all real time: `random` and
`quiet` are the pools closest to ordinary background.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from acras.dataset_preparation.dataset import SERIES_COLUMNS, VALUES_PER_FRAME


def band_columns(low: float, high: float) -> np.ndarray:
    """Columns of a frame between `low` and `high` Hz: vlf below 40, lf from 40."""
    vlf_hz = 0.2 * np.arange(200)
    lf_hz = 40 + 0.95 * np.arange(801)
    vlf = np.arange(VALUES_PER_FRAME)[SERIES_COLUMNS["vlfSpectrogram"]][(vlf_hz >= low) & (vlf_hz < high)]
    lf = np.arange(VALUES_PER_FRAME)[SERIES_COLUMNS["lfSpectrogram"]][(lf_hz >= low) & (lf_hz < high)]
    return np.r_[vlf, lf]


def levels_and_bearings(root: Path, rows: pd.DataFrame, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Band level and bearing of every row, reading one month at a time."""
    frames = np.memmap(root / "frames.bin", dtype="int16", mode="r").reshape(-1, VALUES_PER_FRAME)
    level = np.zeros(len(rows))
    bearing = np.full(len(rows), np.nan)
    for _, index in rows.groupby(rows["group_day"].str[:7]).indices.items():
        month = frames[rows["position"].to_numpy()[index]]
        level[index] = month[:, columns].mean(axis=1)
        azimuth = month[:, SERIES_COLUMNS["lfAzimuth"]]
        bearing[index] = np.where(azimuth.max(axis=1) > 0, azimuth.argmax(axis=1) * 2.0, np.nan)
    return level, bearing


def top_sectors(bearing: np.ndarray, width: int = 20) -> str:
    known = bearing[~np.isnan(bearing)]
    if not len(known):
        return "no direction"
    counts = np.bincount((known // width).astype(int), minlength=360 // width)
    return ", ".join(f"{s * width}-{(s + 1) * width} deg {counts[s] / len(known):.0%}"
                     for s in np.argsort(counts)[::-1][:3])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("--band", type=float, nargs=2, default=(40.0, 300.0), metavar=("LOW", "HIGH"), help="Hz")
    parser.add_argument("--threshold", type=float, default=None, help="dB; default: median of helicopter rows")
    args = parser.parse_args()

    rows = pd.read_parquet(args.root / "rows.parquet",
                           columns=["moment", "present", "source", "position", "group_day"])
    rows["group_day"] = pd.to_datetime(rows["group_day"]).dt.strftime("%Y-%m-%d")
    if (args.root / "ring.parquet").is_file():
        ring = pd.read_parquet(args.root / "ring.parquet")["ring"].to_numpy()
        rows = rows[~ring].reset_index(drop=True)

    level, bearing = levels_and_bearings(args.root, rows, band_columns(*args.band))
    positive = rows["present"].to_numpy(dtype=bool)
    threshold = args.threshold if args.threshold is not None else float(np.median(level[positive]))
    loud = level > threshold

    print(f"band {args.band[0]:g}-{args.band[1]:g} Hz, loud means above {threshold:.1f} dB\n")
    print(f"{'rows':>12} {'count':>8} {'loud':>7}")
    print(f"{'helicopter':>12} {positive.sum():>8} {loud[positive].mean():>7.1%}")
    for source, index in rows[~positive].groupby("source").groups.items():
        print(f"{source:>12} {len(index):>8} {loud[index].mean():>7.1%}")

    # A railway shows up as loud seconds that stop at night and share a direction.
    hour = rows["moment"].dt.tz_convert("Europe/Zurich").dt.hour.to_numpy()
    background = rows["source"].isin(["random", "quiet"]).to_numpy() & ~positive
    print("\nbackground rows (random + quiet) by local hour")
    for start in range(0, 24, 2):
        window = background & (hour >= start) & (hour < start + 2)
        if window.any():
            print(f"  {start:02d}-{start + 2:02d} h  {window.sum():>7} rows  loud {loud[window].mean():>6.1%}")

    print("\nmost frequent directions")
    for name, mask in (("helicopter", positive), ("loud, no helicopter", loud & ~positive),
                       ("quiet, no helicopter", ~loud & ~positive)):
        print(f"  {name:>22}: {top_sectors(bearing[mask])}")


if __name__ == "__main__":
    main()

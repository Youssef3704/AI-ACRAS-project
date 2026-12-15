"""Small, offline readers shared by the exploratory notebooks.

No API clients, model fitting or downloads. Reported aggregates are explicitly
distinguished from saved run metrics. Raw observations stay in local data/.
"""

from __future__ import annotations

import json
import io
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

PALETTE = {
    "model": "#2457A6", "baseline": "#E58A35", "close": "#19866B",
    "difficult": "#C34E55", "background": "#737B86",
}


def notebook_style():
    """Shared, restrained presentation; line styles still identify curves."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.figsize": (9, 3.8), "font.size": 11,
        "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 9,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.16,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42,
    })


def plot_event_spectra(window: np.ndarray):
    """LF/VLF of an actual local window; no synthetic fallback or normalisation."""
    import matplotlib.pyplot as plt
    from acras.dataset_preparation.dataset import SERIES_COLUMNS

    history = len(window)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), constrained_layout=True)
    for ax, series, frequency in zip(axes, ("vlfSpectrogram", "lfSpectrogram"),
                                     (np.arange(200) * .2, 40 + np.arange(801) * .95)):
        matrix = window[:, SERIES_COLUMNS[series]]
        image = ax.imshow(matrix.T, origin="lower", aspect="auto", cmap="viridis",
                          extent=(-history + .5, .5, frequency[0], frequency[-1]))
        ax.set(title=series, xlabel="Seconds relative to labelled second", ylabel="Frequency (Hz)")
        ax.grid(False)
        fig.colorbar(image, ax=ax, label="Stored value (unscaled)")
    return fig



def plot_acoustic_comparison(windows: dict[str, np.ndarray]):
    """Paired real histories: shared scales per series, never across LF/VLF.

    Stored levels have unconfirmed calibration. Their arithmetic mean is a
    descriptive level proxy, not linear acoustic intensity or sound pressure.
    No normalisation, synthetic data, harmonic identification or file writes.
    """
    import matplotlib.pyplot as plt
    from acras.dataset_preparation.dataset import SERIES_COLUMNS

    if len(windows) != 2:
        raise ValueError("Select one tracked positive and one background history")
    spectra, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)
    details, summary_axes = plt.subplots(2, 3, figsize=(13, 6), constrained_layout=True)
    colours = (PALETTE["close"], PALETTE["background"])
    for col, series in enumerate(("vlfSpectrogram", "lfSpectrogram")):
        frequency = np.arange(200) * .2 if col == 0 else 40 + np.arange(801) * .95
        matrices = [np.asarray(w[:, SERIES_COLUMNS[series]], dtype=float) for w in windows.values()]
        vmin, vmax = min(m.min() for m in matrices), max(m.max() for m in matrices)
        for row, ((label, _), matrix, colour) in enumerate(zip(windows.items(), matrices, colours)):
            relative = np.arange(len(matrix)) - len(matrix) + 1
            ax = axes[row, col]
            im = ax.imshow(matrix.T, origin="lower", aspect="auto", cmap="viridis",
                           vmin=vmin, vmax=vmax,
                           extent=(relative[0] - .5, .5, frequency[0], frequency[-1]))
            ax.set(title=f"{label}: {series}", xlabel="Seconds relative to labelled second",
                   ylabel="Frequency (Hz)")
            ax.grid(False)
            spectra.colorbar(im, ax=ax, label="Stored level (unscaled)")
            summary_axes[col, 0].plot(relative, matrix.mean(axis=1), color=colour, label=label)
            summary_axes[col, 1].plot(relative, matrix.max(axis=1) - np.median(matrix, axis=1),
                                      color=colour, label=label)
            summary_axes[col, 2].plot(frequency, matrix.mean(axis=0), color=colour, label=label)
        for ax, title, xlabel, ylabel in zip(summary_axes[col],
                ("Mean level over time", "Maximum minus median over time", "Time-mean spectrum"),
                ("Seconds relative to labelled second", "Seconds relative to labelled second", "Frequency (Hz)"),
                ("Mean stored level", "Difference in stored level", "Mean stored level")):
            ax.set(title=f"{'VLF' if col == 0 else 'LF'}: {title}", xlabel=xlabel, ylabel=ylabel)
            ax.legend(fontsize=8)
    return spectra, details


def reported_results() -> dict:
    return json.loads(Path(__file__).with_name("reported_results.json").read_text())


def saved_validation_scores(project: Path, run: str, ref: str = "a5f9879"):
    """Read existing local Git objects, never fetch or export row-level scores.

    Returns None in a source archive without these local objects. Callers plot
    aggregates only and must not display individual score/label rows.
    """
    try:
        content = subprocess.check_output(
            ["git", "show", f"{ref}:data/runs/{run}/val_scores.npz"],
            cwd=project, stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    with np.load(io.BytesIO(content), allow_pickle=False) as saved:
        return saved["logits"].astype("float64"), saved["labels"].astype("int64")


def baseline_results(project: Path) -> pd.DataFrame:
    """Prefer existing validation metrics, falling back to attributed summaries.

    Do not load test scores or fit models. Each row keeps its own provenance,
    so a partially available set of result files cannot look fully reproduced.
    """
    records = []
    for result in reported_results()["baselines"]:
        result = result.copy()
        suffix = "-no-weather" if result["no_weather"] else ""
        path = project / "data" / "runs" / f"baseline-my-full{suffix}" / "metrics.json"
        result["provenance"] = "teammate summary; metric file unavailable"
        if path.is_file():
            metrics = json.loads(path.read_text())
            if metrics["settings"]["no_weather"] != result["no_weather"]:
                raise ValueError(f"Weather configuration does not match {path.name}")
            val = metrics[result["key"]]["val"]
            result.update(ap=float(val["ap"]), auc=float(val["auc"]))
            result["provenance"] = str(path.relative_to(project))
        records.append(result)
    return pd.DataFrame(records)


def local_dataset(path: Path):
    """Read local indices only; a missing build is a documented skipped analysis."""
    required = [path / name for name in ("manifest.json", "rows.parquet", "segments.parquet")]
    if not all(p.is_file() for p in required):
        return None
    # Reuse the project's loader to normalise group_day consistently.
    from acras.training.dataset import load_rows, read_manifest

    rows = load_rows(path)
    rows["moment"] = pd.to_datetime(rows["moment"], utc=True)
    segments = pd.read_parquet(path / "segments.parquet")
    return read_manifest(path), rows, segments


def aircraft_passes(rows: pd.DataFrame, gap_seconds: int = 60) -> pd.DataFrame:
    """Aircraft-specific positive stretches, not days or statistically independent events.

    Explode identifiers, never pair independently stored type and aircraft lists.
    Nearby detections of one aircraft may merge; tracking gaps may split a pass.
    min_range_m is shared by the row's tracked helicopters, so closest_m is
    the closest labelled range during the stretch, not an individual track's
    closest approach when several helicopters share a label window.
    """
    positive = rows.loc[rows["present"].astype(bool),
                        ["station", "moment", "icao24", "min_range_m"]].copy()
    positive = positive.explode("icao24").dropna(subset=["icao24"])
    positive = positive.drop_duplicates(["station", "icao24", "moment"])
    positive = positive.sort_values(["station", "icao24", "moment"])
    if positive.empty:
        return pd.DataFrame(columns=["station", "icao24", "pass_id", "start", "end", "seconds", "closest_m"])
    group = positive.groupby(["station", "icao24"], sort=False)
    delta = group["moment"].diff().dt.total_seconds()
    positive["pass_id"] = (delta.isna() | delta.gt(gap_seconds)).cumsum()
    return positive.groupby(["station", "icao24", "pass_id"], as_index=False).agg(
        start=("moment", "min"), end=("moment", "max"),
        seconds=("moment", "nunique"), closest_m=("min_range_m", "min"),
    )


def frame_window(path: Path, row, segments: pd.DataFrame, history: int):
    """One exact history slice, checked against the uninterrupted-segment index."""
    from acras.dataset_preparation.dataset import VALUES_PER_FRAME

    segment = segments.set_index("segment_id").loc[row["segment_id"]]
    end = int(row["position"]) + 1
    start = end - history
    if start < int(segment["position"]) or end > int(segment["position"] + segment["n_frames"]):
        raise ValueError("Requested history crosses an acoustic gap")
    width_bytes = VALUES_PER_FRAME * np.dtype("int16").itemsize
    if (path / "frames.bin").stat().st_size % width_bytes:
        raise ValueError("frames.bin is not a whole number of acoustic frames")
    frames = np.memmap(path / "frames.bin", dtype="int16", mode="r").reshape(-1, VALUES_PER_FRAME)
    return np.asarray(frames[start:end], dtype="float32")

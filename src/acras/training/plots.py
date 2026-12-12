"""Figures saved beside a run's results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

LINE, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e4e3df"


def save_roc_curve(logits: np.ndarray, labels: np.ndarray, path: Path, threshold: float) -> None:
    """ROC curve of the validation scores, with the point at `threshold` marked."""
    import matplotlib

    matplotlib.use("Agg")  # no display on a cluster node
    import matplotlib.pyplot as plt

    false_alarms, recall, _ = roc_curve(labels, logits)
    predicted, positive = logits >= threshold, labels == 1
    point = (predicted[~positive].mean(), predicted[positive].mean())

    figure, axes = plt.subplots(figsize=(6, 6), dpi=150)
    figure.patch.set_facecolor("#fcfcfb")
    axes.set_facecolor("#fcfcfb")
    axes.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    axes.text(0.62, 0.58, "guessing", color=MUTED, fontsize=9, rotation=45,
              rotation_mode="anchor", ha="center", va="top")
    axes.plot(false_alarms, recall, color=LINE, linewidth=2)
    axes.plot(*point, "o", color=LINE, markersize=8, markeredgecolor="#fcfcfb", markeredgewidth=2)
    # In the lower right, which a curve above chance never crosses.
    axes.text(0.98, 0.03, f"● best-F1 threshold\n{point[1]:.0%} found, {point[0]:.0%} false alarms",
              ha="right", va="bottom", fontsize=9, color=INK)
    axes.set(xlim=(0, 1), ylim=(0, 1.005), aspect="equal")
    axes.set_xlabel("False-alarm rate (share of negative seconds flagged)", color=MUTED)
    axes.set_ylabel("Recall (share of helicopter seconds found)", color=MUTED)
    axes.set_title(f"ROC curve, validation set: AUC{roc_auc_score(labels, logits):.3f}", color=INK, loc="left")
    axes.grid(color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(colors=MUTED, length=0)
    for spine in axes.spines.values():
        spine.set_visible(False)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)

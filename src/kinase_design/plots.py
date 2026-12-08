"""Figures for the three measured EphB1 libraries."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

LIBRARY_NAMES = ("singles", "combis", "guided")
COLORS = {"singles": "#3569a8", "combis": "#df812e", "guided": "#518c57"}


def _encode(sequences: Sequence[str]) -> np.ndarray:
    if not sequences:
        raise ValueError("At least one sequence is required")
    length = len(sequences[0])
    if any(len(sequence) != length for sequence in sequences):
        raise ValueError("Sequences must have equal lengths")
    return np.frombuffer(
        "".join(sequences).encode("ascii"), dtype=np.uint8
    ).reshape(-1, length)


def mutational_distances(sequences: Sequence[str], wild_type: str) -> np.ndarray:
    """Hamming distance from each sequence to WT."""
    encoded = _encode(sequences)
    if encoded.shape[1] != len(wild_type):
        raise ValueError("WT length does not match the library sequences")
    wt_encoded = _encode([wild_type])[0]
    return np.count_nonzero(encoded != wt_encoded, axis=1)


def pairwise_hamming_distances(sequences: Sequence[str]) -> np.ndarray:
    """Hamming distances for every unordered pair of sequences."""
    if len(sequences) < 2:
        raise ValueError("At least two sequences are required")
    encoded = _encode(sequences)
    return np.concatenate([
        np.count_nonzero(encoded[i + 1:] != encoded[i], axis=1)
        for i in range(len(encoded) - 1)
    ])


def plot_activity_vs_expression(libraries: Mapping[str, pl.DataFrame]) -> Figure:
    """Scatter WT-normalized activity against expression for each library."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True, sharey=True)
    for ax, name in zip(axes, LIBRARY_NAMES):
        frame = libraries[name]
        ax.scatter(
            frame["concentration_wt"].to_numpy(),
            frame["activity_wt"].to_numpy(),
            s=22, alpha=0.7, color=COLORS[name], edgecolors="none",
        )
        ax.axvline(1, color="0.6", linestyle="--", linewidth=1)
        ax.axhline(1, color="0.6", linestyle="--", linewidth=1)
        wt = frame.filter(pl.col("is_wt"))
        ax.scatter(
            wt["concentration_wt"].to_numpy(),
            wt["activity_wt"].to_numpy(),
            marker="*", s=160, color="black", zorder=3,
        )
        ax.set_title(f"{name.title()} (n={len(frame)})")
        ax.set_xlabel("Expression / WT expression")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Activity / WT activity")
    fig.suptitle("Activity versus expression")
    fig.tight_layout()
    return fig


def plot_mutational_distance_vs_activity(
    libraries: Mapping[str, pl.DataFrame], wild_type: str
) -> Figure:
    """Scatter activity against Hamming distance from WT."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, name in zip(axes, LIBRARY_NAMES):
        frame = libraries[name]
        distances = mutational_distances(frame["variant"].to_list(), wild_type)
        ax.scatter(
            distances, frame["activity_wt"].to_numpy(),
            s=22, alpha=0.6, color=COLORS[name], edgecolors="none",
        )
        ax.axhline(1, color="0.6", linestyle="--", linewidth=1)
        ax.set_title(name.title())
        ax.set_xlabel("Mutations from WT (Hamming distance)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Activity / WT activity")
    fig.suptitle("Mutational distance versus activity")
    fig.tight_layout()
    return fig


def plot_within_library_pairwise_hamming(
    libraries: Mapping[str, pl.DataFrame],
) -> Figure:
    """Plot the fraction of unique-sequence pairs at each Hamming distance."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, LIBRARY_NAMES):
        distances = pairwise_hamming_distances(libraries[name]["variant"].to_list())
        bins = np.arange(distances.min() - 0.5, distances.max() + 1.5)
        ax.hist(
            distances, bins=bins,
            weights=np.full(len(distances), 1 / len(distances)),
            color=COLORS[name], edgecolor="white", linewidth=0.3,
        )
        ax.set_title(f"{name.title()} ({len(distances):,} pairs)")
        ax.set_xlabel("Pairwise Hamming distance")
        ax.set_ylabel("Fraction of sequence pairs")
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Within-library pairwise distances")
    fig.tight_layout()
    return fig


def display_figure(figure: Figure, path: Path | None = None):
    """Render a notebook figure and close it, optionally saving a PNG."""
    import marimo as mo

    if path is not None:
        figure.savefig(path, dpi=180)
    output = mo.as_html(figure)
    plt.close(figure)
    return output

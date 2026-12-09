"""Figures for EphB1 library measurements and model evaluations."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from .metrics import average_heldout_predictions, spearman_correlations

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


def plot_heldout_predictions(predictions: pl.DataFrame) -> Figure:
    """One point per sequence, with held-out predictions averaged across repeats."""
    data = average_heldout_predictions(predictions)
    metrics = spearman_correlations(predictions).filter(pl.col("split") == "pooled")
    targets = data["target"].unique(maintain_order=True).to_list()
    fig, axes = plt.subplots(
        1,
        len(targets),
        figsize=(5 * len(targets), 4),
        squeeze=False,
        layout="constrained",
    )
    for ax, target in zip(axes.flat, targets, strict=True):
        part = data.filter(pl.col("target") == target)
        rho = metrics[f"{target}_spearman"].item()
        ax.scatter(part["observed"], part["predicted"], alpha=0.65, s=18)
        bounds = [
            min(part["observed"].min(), part["predicted"].min()),
            max(part["observed"].max(), part["predicted"].max()),
        ]
        ax.plot(bounds, bounds, "--", color="0.6")
        ax.set(
            xlabel=f"Measured {target} / WT",
            ylabel=f"Predicted {target} / WT",
            title=f"{target.capitalize()}: Spearman ρ = {rho:.3f} (n={len(part)})",
        )
    return fig


def plot_thresholds(summary: pl.DataFrame) -> Figure:
    """High/low success probabilities and their signed difference at each threshold."""
    targets = summary["target"].unique().sort().to_list()
    thresholds = summary["threshold"].unique().sort().to_list()
    colors = plt.colormaps["viridis"](np.linspace(0, 1, len(thresholds)))
    fig, axes = plt.subplots(
        len(targets),
        3,
        squeeze=False,
        figsize=(15, 4 * len(targets)),
        sharex=True,
        layout="constrained",
    )
    for row, target in enumerate(targets):
        for threshold, color in zip(thresholds, colors, strict=True):
            part = (
                summary.filter(
                    (pl.col("target") == target) & (pl.col("threshold") == threshold)
                )
                .pivot(on="group", index="time", values="probability")
                .sort("time")
            )
            for ax, values in zip(
                axes[row],
                [part["high"], part["low"], part["high"] - part["low"]],
                strict=True,
            ):
                ax.plot(
                    part["time"],
                    values,
                    marker="o",
                    markersize=3,
                    label=f"{threshold:g}",
                    color=color,
                )
        for ax, title in zip(
            axes[row],
            ["Measured high group", "Measured low group", "High − low"],
            strict=True,
        ):
            ax.set(title=f"{target.capitalize()}: {title}", xlabel="Fraction unmasked")
        for ax in axes[row, :2]:
            ax.set_ylabel("Mean P(property > threshold)")
        axes[row, 2].set_ylabel("Difference in mean probability")
        axes[row, 2].axhline(0, linestyle="--", color="0.5")
        axes[row, 2].legend(title="Threshold", frameon=False)
    return fig


def plot_expression_distribution(predictions: pl.DataFrame) -> Figure:
    """Inspect the expression prediction clusters used to choose its threshold."""
    expression = average_heldout_predictions(predictions).filter(
        pl.col("target") == "expression"
    )
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    bins = np.linspace(expression["predicted"].min(), expression["predicted"].max(), 25)
    ax.hist(expression["predicted"], bins=bins)
    ax.axvline(0.5, color="0.4", linestyle="--", label="0.5 WT")
    ax.set(xlabel="Held-out predicted expression / WT", ylabel="Sequences")
    ax.legend(frameon=False)
    return fig


def plot_marginal_distances(distances: pl.DataFrame) -> Figure:
    """Empirical CDF of per-position TV distance at each masking level."""
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for percentage in distances["mask_percentage"].unique().sort():
        values = (
            distances.filter(pl.col("mask_percentage") == percentage)["tv"]
            .sort()
            .to_numpy()
        )
        ax.step(
            values,
            np.arange(1, len(values) + 1) / len(values),
            where="post",
            label=f"{percentage}%",
        )
    ax.set(
        xlabel="Total variation distance",
        ylabel="Cumulative fraction",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend(title="Positions masked", frameon=False)
    return fig


def plot_approximation_errors(errors: pl.DataFrame) -> Figure:
    """Median absolute GP prediction errors with bootstrap 95% intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, target in zip(axes, ["activity", "expression"], strict=True):
        for source, label in [
            ("pmpnn_soft", "pMPNN marginals"),
            ("empirical_soft", "Empirical marginals"),
        ]:
            part = errors.filter(
                (pl.col("target") == target) & (pl.col("marginals") == source)
            ).sort("mask_percentage")
            median = part["median"].to_numpy()
            interval = np.stack(
                [median - part["lower"].to_numpy(), part["upper"].to_numpy() - median]
            )
            ax.errorbar(
                part["mask_percentage"],
                median,
                yerr=interval,
                marker="o",
                capsize=3,
                label=label,
            )
        ax.set(
            title=target.capitalize(),
            xlabel="Positions masked (%)",
            ylabel="Absolute error / WT",
        )
        ax.legend(frameon=False)
    return fig


def display_figure(figure: Figure, path: Path | None = None):
    """Render a notebook figure and close it, optionally saving a PNG."""
    import marimo as mo

    if path is not None:
        figure.savefig(path, dpi=180)
    output = mo.as_html(figure)
    plt.close(figure)
    return output


def plot_library_comparison(
    comparison: pl.DataFrame, pairwise: Mapping[str, np.ndarray]
) -> Figure:
    """Compare diversity and WT-normalized GP means across four libraries."""
    fig, (wt_ax, pair_ax, gp_ax) = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    colors = {**COLORS, "sampled": "#862d83"}
    for library in (*LIBRARY_NAMES, "sampled"):
        group = comparison.filter(pl.col("library") == library)
        style = {"color": colors[library], "label": library}
        wt_ax.ecdf(group["distance_to_wt"].to_numpy(), **style)
        if pairwise[library].size:
            pair_ax.ecdf(pairwise[library], **style)
        sampled = library == "sampled"
        gp_ax.scatter(
            group["predicted_expression"], group["predicted_activity"],
            s=40 if sampled else 16, marker="D" if sampled else "o",
            alpha=0.85 if sampled else 0.5, **style,
        )
    wt_ax.set(xlabel="Hamming distance from WT", ylabel="Cumulative fraction of sequences")
    pair_ax.set(xlabel="Within-library Hamming distance", ylabel="Cumulative fraction of pairs")
    gp_ax.set(xlabel="GP-predicted expression / WT", ylabel="GP-predicted activity / WT")
    gp_ax.legend()
    for axis in (wt_ax, pair_ax, gp_ax):
        axis.grid(alpha=0.2)
    return fig

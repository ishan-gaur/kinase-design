"""Plotting for held-out GP and likelihood-regression evaluations."""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from .evaluation import average_heldout_predictions, spearman_correlations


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

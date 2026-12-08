"""Metrics for held-out predictions and the product-of-marginals approximation."""

import numpy as np
import polars as pl
from scipy.stats import spearmanr


def marginal_distances(
    samples: dict[str, np.ndarray], n_completions: int
) -> pl.DataFrame:
    """Total variation at masked positions, using the first n sampled completions."""
    if not 1 <= n_completions <= samples["completions"].shape[2]:
        raise ValueError(
            "Requested more completions than the cache contains, or fewer than one."
        )
    rows = []
    alphabet_size = len(samples["alphabet"])
    for level, percentage in enumerate(samples["percentages"]):
        empirical = np.eye(alphabet_size)[
            samples["completions"][level, :, :n_completions]
        ].mean(1)
        probabilities = samples["probabilities"][level].astype(float)
        probabilities /= probabilities.sum(-1, keepdims=True)
        distance = 0.5 * np.abs(empirical - probabilities).sum(-1)
        parents, positions = np.nonzero(samples["masks"][level])
        rows.append(
            pl.DataFrame(
                {
                    "mask_percentage": int(percentage),
                    "parent_id": parents,
                    "position": samples["positions"][positions],
                    "tv": distance[parents, positions],
                }
            )
        )
    return pl.concat(rows)


def approximation_errors(
    expectations: pl.DataFrame, *, n_bootstrap: int, seed: int | None = None
) -> pl.DataFrame:
    """Median absolute error and percentile bootstrap intervals over parent sequences.

    Errors are in WT-normalized property units, not divided by each prediction.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for target in ["activity", "expression"]:
        for column in ["pmpnn_soft", "empirical_soft"]:
            for percentage in expectations["mask_percentage"].unique().sort():
                group = expectations.filter(
                    (pl.col("target") == target)
                    & (pl.col("mask_percentage") == percentage)
                )
                errors = (group[column] - group["completion_mean"]).abs().to_numpy()
                bootstrap = np.median(
                    rng.choice(errors, size=(n_bootstrap, len(errors))), axis=1
                )
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                rows.append(
                    {
                        "target": target,
                        "marginals": column,
                        "mask_percentage": percentage,
                        "n": len(errors),
                        "median": float(np.median(errors)),
                        "lower": low,
                        "upper": high,
                    }
                )
    return pl.DataFrame(rows)


def average_heldout_predictions(predictions: pl.DataFrame) -> pl.DataFrame:
    """Give each sequence one vote, averaging only its held-out predictions."""
    return predictions.group_by("variant", "target", maintain_order=True).agg(
        pl.col("observed").first(),
        pl.col("predicted").mean(),
        pl.len().alias("n_heldout"),
    )


def spearman_correlations(predictions: pl.DataFrame) -> pl.DataFrame:
    """One row per split (plus pooled), with a Spearman column for each target."""
    rows = []
    for split in predictions["split"].unique(maintain_order=True).to_list() + [
        "pooled"
    ]:
        frame = (
            average_heldout_predictions(predictions)
            if split == "pooled"
            else predictions.filter(pl.col("split") == split)
        )
        for target in frame["target"].unique(maintain_order=True):
            part = frame.filter(pl.col("target") == target)
            rho = spearmanr(
                part["observed"].to_numpy(), part["predicted"].to_numpy()
            ).statistic
            rows.append(
                {
                    "split": split,
                    "target": target,
                    "n": len(part),
                    "spearman": float(rho),
                }
            )
    return (
        pl.DataFrame(rows)
        .pivot(on="target", index=["split", "n"], values="spearman")
        .rename(
            {target: f"{target}_spearman" for target in predictions["target"].unique()}
        )
    )

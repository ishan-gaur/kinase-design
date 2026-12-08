"""Evaluate soft GP inputs against sampled completions and empirical marginals."""

from pathlib import Path

import numpy as np
import polars as pl
import torch
from proteingen.modeling import LOCKGP


def load_samples(path: Path) -> dict[str, np.ndarray]:
    """Load the documented, compressed sequence/marginal arrays without pickle."""
    with np.load(path, allow_pickle=False) as cache:
        return dict(cache)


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


@torch.no_grad()
def evaluate_samples(
    samples: dict[str, np.ndarray],
    models: dict[str, dict[str, LOCKGP]],
    *,
    batch_size: int,
) -> pl.DataFrame:
    """Compare r(E[x]) with the mean r(x) over cached completions, per GP ensemble.

    Also evaluate r(empirical marginals), separating marginal estimation error
    from nonlinearity. Use the GP notebook's saved models to rerun this comparison.
    """
    reference = next(iter(models.values()))
    targets = list(reference)
    tokenizer = reference[targets[0]].tokenizer
    alphabet_ids = [tokenizer.vocab[str(aa)] for aa in samples["alphabet"]]
    tokens = tokenizer(samples["sequences"].tolist(), return_tensors="pt")["input_ids"]
    base = reference[targets[0]].tokens_to_ohe(tokens).double()
    positions = samples["positions"].tolist()
    rows = []
    for level, percentage in enumerate(samples["percentages"]):
        for parent in range(len(tokens)):
            completions = samples["completions"][level, parent]
            observed = np.eye(len(alphabet_ids))[completions].mean(0)
            probabilities = samples["probabilities"][level, parent].astype(float)
            probabilities /= probabilities.sum(-1, keepdims=True)
            hard = base[parent].repeat(len(completions), 1, 1)
            hard_ids = torch.tensor(alphabet_ids)[torch.tensor(completions).long()]
            hard[:, positions] = torch.nn.functional.one_hot(
                hard_ids, tokenizer.vocab_size
            ).double()
            soft = base[parent].repeat(2, 1, 1)
            for index, values in enumerate((probabilities, observed)):
                padded = torch.zeros(
                    len(positions), tokenizer.vocab_size, dtype=torch.float64
                )
                padded[:, alphabet_ids] = torch.from_numpy(values)
                soft[index, positions] = padded
            estimates = {target: [] for target in targets}
            for predictors in models.values():
                for target, model in predictors.items():
                    completed = torch.cat(
                        [model(chunk)[0] for chunk in hard.split(batch_size)]
                    )
                    soft_means = model(soft)[0]
                    estimates[target].append(
                        [completed.mean().item(), *soft_means.tolist()]
                    )
            for target in targets:
                mean, pmpnn, empirical = np.mean(estimates[target], axis=0)
                rows.append(
                    {
                        "parent_id": parent,
                        "mask_percentage": int(percentage),
                        "target": target,
                        "completion_mean": mean,
                        "pmpnn_soft": pmpnn,
                        "empirical_soft": empirical,
                    }
                )
    return pl.DataFrame(rows)


def approximation_errors(
    expectations: pl.DataFrame, *, n_bootstrap: int, seed: int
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

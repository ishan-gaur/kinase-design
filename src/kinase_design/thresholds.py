"""Held-out threshold sweeps using pMPNN probabilities at masked positions."""

from pathlib import Path

import numpy as np
import polars as pl
import torch
from proteingen.data import load_pdb
from proteingen.modeling import LOCKGP, ProteinMPNN
from scipy.special import ndtr

from .data import DatasetSplit


@torch.no_grad()
def masked_predictions(
    models: dict[str, dict[str, LOCKGP]],
    splits: list[DatasetSplit],
    targets: list[str],
    structure_path: Path,
    positions: list[int],
    *,
    times: list[float],
    temperature: float,
    seed: int | None = None,
    batch_size: int,
    device: str,
    include_observation_noise: bool,
) -> pl.DataFrame:
    """Replace masks with pMPNN marginals and evaluate only held-out GP components.

    Each sequence keeps the same random masking order across times and splits. t=0 masks
    all selected positions; t=1 masks none. The original threshold analysis used
    latent GP variance (include_observation_noise=False).
    """
    reference = next(iter(models.values()))[targets[0]]
    generator = ProteinMPNN("proteinmpnn").to(device).eval()
    amino_ids = [
        generator.tokenizer.vocab[aa] for aa in reference.tokenizer.alphabet[:-1]
    ]
    rng = np.random.default_rng(seed)
    sequences = dict.fromkeys(
        sequence for _, _, test in splits for sequence in test.sequences
    )
    orders = {sequence: rng.permutation(positions) for sequence in sequences}
    results = []
    with (
        generator.conditioned_on({"structure": load_pdb(structure_path)}),
        generator.with_temp(temperature),
    ):
        for i, (_, _, test) in enumerate(splits):
            split = f"split_{i}"
            tokens = generator.tokenizer(test.sequences, return_tensors="pt")[
                "input_ids"
            ]
            gp_tokens = reference.tokenizer(test.sequences, return_tensors="pt")[
                "input_ids"
            ]
            clean_ohe = reference.tokens_to_ohe(gp_tokens)
            test_orders = np.array([orders[sequence] for sequence in test.sequences])
            for time in times:
                n_masked = int(np.ceil((1 - time) * len(positions)))
                print(
                    f"Threshold inputs: {split}, t={time:g}, {n_masked} masked positions",
                    flush=True,
                )
                for start in range(0, len(test), batch_size):
                    end = min(start + batch_size, len(test))
                    partial = tokens[start:end].clone().to(device)
                    masked = torch.zeros_like(partial, dtype=torch.bool)
                    if n_masked:
                        mask_positions = torch.tensor(
                            test_orders[start:end, -n_masked:], device=device
                        )
                        masked.scatter_(1, mask_positions, True)
                    partial[masked] = generator.tokenizer.mask_token_id
                    soft_ohe = clean_ohe[start:end].clone()
                    if n_masked:
                        probabilities = generator.get_log_probs(partial)[
                            ..., amino_ids
                        ].exp()
                        probabilities /= probabilities.sum(-1, keepdim=True)
                        probabilities = torch.nn.functional.pad(probabilities, (0, 1))
                        soft_ohe[masked.cpu()] = probabilities[masked].cpu()
                    for column, target in enumerate(targets):
                        model = models[split][target]
                        mean, log_variance = model(soft_ohe)
                        variance = log_variance.exp()
                        if not include_observation_noise:
                            variance -= (
                                model.gp.likelihood.noise * model.target_std.square()
                            )
                        results.append(
                            pl.DataFrame(
                                {
                                    "split": split,
                                    "variant": test.sequences[start:end],
                                    "target": target,
                                    "time": time,
                                    "observed": (
                                        test.labels[start:end]
                                        if test.labels.ndim == 1
                                        else test.labels[start:end, column]
                                    )
                                    .detach()
                                    .cpu()
                                    .numpy(),
                                    "predicted": mean.cpu().numpy(),
                                    "variance": variance.clamp_min(1e-12).cpu().numpy(),
                                }
                            )
                        )
    return pl.concat(results)


def threshold_probabilities(
    predictions: pl.DataFrame, thresholds: list[float]
) -> pl.DataFrame:
    """Average component success probabilities, giving each held-out sequence one vote."""
    rows = []
    for threshold in thresholds:
        probability = ndtr(
            (predictions["predicted"].to_numpy() - threshold)
            / np.sqrt(predictions["variance"].to_numpy())
        )
        rows.append(
            predictions.with_columns(
                pl.lit(threshold).alias("threshold"),
                pl.Series("probability", probability),
            )
        )
    return (
        pl.concat(rows)
        .group_by("variant", "target", "time", "threshold")
        .agg(pl.col("observed").first(), pl.col("probability").mean())
    )


def summarize_thresholds(
    probabilities: pl.DataFrame, *, activity_cutoff: float, expression_cutoff: float
) -> pl.DataFrame:
    """Mean success probability in observed high/low groups at each masking time."""
    cutoff = (
        pl.when(pl.col("target") == "activity")
        .then(activity_cutoff)
        .otherwise(expression_cutoff)
    )
    return (
        probabilities.with_columns(
            pl.when(pl.col("observed") >= cutoff)
            .then(pl.lit("high"))
            .otherwise(pl.lit("low"))
            .alias("group")
        )
        .group_by("target", "threshold", "time", "group")
        .agg(pl.col("probability").mean(), pl.len().alias("n"))
        .sort("target", "threshold", "time", "group")
    )


def select_activity_threshold(summary: pl.DataFrame) -> float | None:
    """Largest threshold with higher mean success probability in the high group at every time."""
    activity = (
        summary.filter(pl.col("target") == "activity")
        .pivot(on="group", index=["threshold", "time"], values="probability")
        .with_columns((pl.col("high") - pl.col("low")).alias("difference"))
    )
    return (
        activity.group_by("threshold")
        .agg(pl.col("difference").min())
        .filter(pl.col("difference") > 0)["threshold"]
        .max()
    )

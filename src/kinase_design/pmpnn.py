"""ProteinGen likelihood scoring and the paper's expression regression."""

from pathlib import Path

import numpy as np
import polars as pl
import torch
from proteingen.data import ProteinDataset, load_pdb
from proteingen.eval import compute_decoding_log_prob_trajectory
from proteingen.modeling import ProteinMPNN

from .evaluation import align_dataset


@torch.no_grad()
def score_sequences(
    sequences: list[str],
    structure_path: Path,
    positions: list[int],
    *,
    n_orders: int,
    seed: int,
    batch_size: int,
    device: str,
) -> pl.DataFrame:
    """Mean log likelihood per designed residue over random teacher-forced orders.

    Temperature is 1.0, matching the original likelihood feature (not sampling).
    Other residues remain visible. This is not a one-pass pseudo-likelihood.
    """
    model = ProteinMPNN("proteinmpnn").to(device).eval()
    positions = torch.tensor(positions)
    scores = []
    with (
        model.conditioned_on({"structure": load_pdb(structure_path)}),
        model.with_temp(1.0),
    ):
        for order_index in range(n_orders):
            rng = torch.Generator().manual_seed(seed + order_index)
            orders = [
                positions[torch.randperm(len(positions), generator=rng)]
                for _ in sequences
            ]
            trajectory = compute_decoding_log_prob_trajectory(
                sequences, model, orders, batch_size
            )
            scores.append(
                torch.stack(
                    [
                        values.mean()
                        for values in trajectory["decoded_position_log_probs"]
                    ]
                )
            )
    return pl.DataFrame(
        {"variant": sequences, "log_likelihood": torch.stack(scores).mean(0).numpy()}
    )


def evaluate_expression(
    dataset: ProteinDataset,
    splits: pl.DataFrame,
    scores: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fit OLS expression versus likelihood on training rows; predict held-out rows.

    Pass a dataset with expression as its sole label. The Gaussian observation
    variance is the training residual second moment, as in the original script.
    """
    data = align_dataset(dataset, splits["variant"].to_list())
    scores = splits.select("variant").join(
        scores, on="variant", how="left", validate="1:1"
    )
    if scores["log_likelihood"].null_count():
        raise ValueError(
            "Missing pMPNN likelihoods; recompute scores for these sequences."
        )
    design = np.column_stack([np.ones(len(data)), scores["log_likelihood"].to_numpy()])
    observed = data.labels.numpy()
    predictions, fits = [], []
    for split in splits.columns[1:]:
        test = splits[split].to_numpy()
        coefficients = np.linalg.lstsq(design[~test], observed[~test], rcond=None)[0]
        variance = np.mean((observed[~test] - design[~test] @ coefficients) ** 2)
        predictions.append(
            pl.DataFrame(
                {
                    "split": split,
                    "variant": splits.filter(pl.col(split))["variant"],
                    "target": "expression",
                    "observed": observed[test],
                    "predicted": design[test] @ coefficients,
                    "variance": float(variance),
                }
            )
        )
        fits.append(
            {
                "split": split,
                "intercept": coefficients[0],
                "slope": coefficients[1],
                "variance": float(variance),
                "n_train": int((~test).sum()),
            }
        )
    return pl.concat(predictions), pl.DataFrame(fits)

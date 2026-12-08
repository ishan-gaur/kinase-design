"""Saved paper splits, GP fitting, and held-out Spearman correlations."""

import json
from pathlib import Path

import polars as pl
import torch
from proteingen.data import ProteinDataset, fully_unmasked, no_noise
from proteingen.modeling import LOCKGP
from scipy.stats import spearmanr

from .constants import DATA_DIR


def load_splits(scheme: str) -> pl.DataFrame:
    """Return sequence-keyed test flags; False means training, True means test.

    balanced: original 15 activity-balanced GP holdouts.
    tenfold: original exhaustive 10-fold assignments.
    pmpnn: original 15 random pMPNN holdouts.
    """
    saved = pl.read_csv(DATA_DIR / "evaluation_splits.csv")
    if scheme == "tenfold":
        return saved.select(
            "variant", *[(pl.col("fold") == i).alias(f"split_{i}") for i in range(10)]
        )
    return saved.select(
        "variant", *[pl.col(f"{scheme}_{i}").alias(f"split_{i}") for i in range(15)]
    )


def align_dataset(dataset: ProteinDataset, sequences: list[str]) -> ProteinDataset:
    """Select measurements by sequence, preserving the saved assignment order."""
    if len(set(dataset.sequences)) != len(dataset):
        raise ValueError(
            "Evaluation needs one measurement per sequence; select one library."
        )
    index = {sequence: i for i, sequence in enumerate(dataset.sequences)}
    rows = [index[sequence] for sequence in sequences]
    return ProteinDataset(sequences=sequences, labels=dataset.labels[rows])


def fit_gp(
    dataset: ProteinDataset, positions: list[int], *, target: int, maxiter: int
) -> LOCKGP:
    """Fit one target using ProteinGen's clean-data collator."""
    model = LOCKGP(len(dataset.sequences[0]), positions=positions)
    collate = dataset.collator(model, no_noise, fully_unmasked)
    batch = collate(list(dataset))
    labels = batch.labels if batch.labels.ndim == 1 else batch.labels[:, target]
    return model.fit(batch.input_ids, labels, maxiter=maxiter)


def fit_gp_splits(
    dataset: ProteinDataset,
    splits: pl.DataFrame,
    positions: list[int],
    targets: list[str],
    *,
    maxiter: int,
    seed: int,
    output_dir: Path,
) -> dict[str, dict[str, LOCKGP]]:
    """Fit each target on each saved training set and save ProteinGen checkpoints."""
    output_dir.mkdir(parents=True, exist_ok=True)
    splits.write_csv(output_dir / "splits.csv")
    (output_dir / "fit_settings.json").write_text(
        json.dumps(
            {
                "targets": targets,
                "positions": positions,
                "maxiter": maxiter,
                "seed": seed,
            },
            indent=2,
        )
        + "\n"
    )
    models = {}
    for split in splits.columns[1:]:
        training = align_dataset(
            dataset, splits.filter(~pl.col(split))["variant"].to_list()
        )
        models[split] = {}
        for column, target in enumerate(targets):
            torch.manual_seed(seed + 2 * int(split.removeprefix("split_")) + column)
            print(
                f"Fitting {split}: {target}, {len(training)} training sequences",
                flush=True,
            )
            model = fit_gp(training, positions, target=column, maxiter=maxiter)
            model.save(output_dir / split / target)
            models[split][target] = model
    return models


def load_gp_splits(
    output_dir: Path, splits: pl.DataFrame, targets: list[str]
) -> dict[str, dict[str, LOCKGP]]:
    """Load models only when their saved split assignments match the notebook."""
    if not pl.read_csv(output_dir / "splits.csv").equals(splits):
        raise ValueError(
            "Saved split assignments differ; fit into a new output directory."
        )
    return {
        split: {
            target: LOCKGP.from_checkpoint(output_dir / split / target)
            for target in targets
        }
        for split in splits.columns[1:]
    }


@torch.no_grad()
def predict_gp_splits(
    models: dict[str, dict[str, LOCKGP]],
    dataset: ProteinDataset,
    splits: pl.DataFrame,
    targets: list[str],
) -> pl.DataFrame:
    """Predict each sequence using only models whose training set excluded it."""
    results = []
    for split, predictors in models.items():
        test = align_dataset(dataset, splits.filter(pl.col(split))["variant"].to_list())
        for column, target in enumerate(targets):
            model = predictors[target]
            tokens = model.tokenizer(test.sequences, return_tensors="pt")["input_ids"]
            mean, log_variance = model.predict(tokens)
            results.append(
                pl.DataFrame(
                    {
                        "split": split,
                        "variant": test.sequences,
                        "target": target,
                        "observed": (
                            test.labels
                            if test.labels.ndim == 1
                            else test.labels[:, column]
                        ).numpy(),
                        "predicted": mean.numpy(),
                        "variance": log_variance.exp().numpy(),
                    }
                )
            )
    return pl.concat(results)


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
        .rename({target: f"{target}_spearman" for target in predictions["target"].unique()})
    )

"""GP fitting and held-out predictions."""

import json
from pathlib import Path

import polars as pl
import torch
from proteingen.data import ProteinDataset, fully_unmasked, no_noise
from proteingen.modeling import LOCKGP

from .data import DatasetSplit, save_splits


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
    splits: list[DatasetSplit],
    positions: list[int],
    targets: list[str],
    *,
    maxiter: int,
    seed: int | None = None,
    output_dir: Path,
) -> dict[str, dict[str, LOCKGP]]:
    """Fit each target on each saved training set and save ProteinGen checkpoints."""
    output_dir.mkdir(parents=True, exist_ok=True)
    save_splits(splits, output_dir / "splits.json")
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
    for i, (training, _, _) in enumerate(splits):
        split = f"split_{i}"
        models[split] = {}
        for column, target in enumerate(targets):
            if seed is not None:
                torch.manual_seed(seed + len(targets) * i + column)
            print(
                f"Fitting {split}: {target}, {len(training)} training sequences",
                flush=True,
            )
            model = fit_gp(training, positions, target=column, maxiter=maxiter)
            model.save(output_dir / split / target)
            models[split][target] = model
    return models


def load_gp_splits(
    output_dir: Path, targets: list[str]
) -> dict[str, dict[str, LOCKGP]]:
    """Load the ensemble described by its own saved assignments, without resplitting."""
    manifest = output_dir / "splits.json"
    if manifest.exists():
        names = json.loads(manifest.read_text())
    else:
        # Checkpoints saved before dataset splits used a wide CSV manifest.
        names = pl.read_csv(output_dir / "splits.csv", n_rows=0).columns[1:]
    return {
        split: {
            target: LOCKGP.from_checkpoint(output_dir / split / target)
            for target in targets
        }
        for split in names
    }


@torch.no_grad()
def predict_gp_splits(
    models: dict[str, dict[str, LOCKGP]],
    splits: list[DatasetSplit],
    targets: list[str],
) -> pl.DataFrame:
    """Predict each sequence using only models whose training set excluded it."""
    results = []
    for i, (_, _, test) in enumerate(splits):
        split = f"split_{i}"
        predictors = models[split]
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

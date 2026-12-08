"""ProteinMPNN sampling, product-of-marginals evaluation, and likelihood scoring."""

import hashlib
import json
import secrets
from pathlib import Path

import numpy as np
import polars as pl
import torch
from proteingen.data import load_pdb
from proteingen.eval import compute_decoding_log_prob_trajectory
from proteingen.modeling import LOCKGP, ProteinMPNN
from proteingen.sampling import sample

from .constants import DATA_DIR
from .data import DatasetSplit


def encode_positions(
    sequences: list[str], positions: list[int], alphabet: str
) -> np.ndarray:
    """Store only variable residues; full sequences are recoverable from the parent."""
    index = {aa: i for i, aa in enumerate(alphabet)}
    return np.array(
        [
            [index[sequence[position]] for position in positions]
            for sequence in sequences
        ],
        dtype=np.uint8,
    )


@torch.no_grad()
def compute_marginals_and_sample_joint_completions(
    wild_type: str,
    structure_path: Path,
    positions: list[int],
    *,
    n_parents: int,
    n_completions: int,
    percentages: list[int],
    temperature: float,
    seed: int | None = None,
    batch_size: int,
    device: str,
    output_path: Path,
) -> dict[str, np.ndarray]:
    """Generate and cache the pMPNN dataset for the product-of-marginals approximation experiment.

    Draw one independent order per parent; its completions reuse that order's
    masked suffix. By default, generate a fresh seed and save it with the cache.
    Four shards and the seed offsets follow the original sampling script.
    The default experiment is 50 parents × 5 mask levels × 100 completions.
    """
    if seed is None:
        seed = secrets.randbits(32)
    alphabet = "ARNDCQEGHILKMFPSTWYV"
    model = ProteinMPNN("proteinmpnn").to(device).eval()
    amino_ids = [model.tokenizer.vocab[aa] for aa in alphabet]
    parents, all_orders = [], []
    probabilities = [[] for _ in percentages]
    completions = [[] for _ in percentages]
    masks = [[] for _ in percentages]
    with (
        model.conditioned_on({"structure": load_pdb(structure_path)}),
        model.with_temp(temperature),
    ):
        for shard, parent_ids in enumerate(
            np.array_split(np.arange(n_parents), min(4, n_parents))
        ):
            # Sample parents with all design positions masked. Save each parent's
            # decoding order so every mask level can revisit the same trajectory.
            initial = model.tokenizer(
                [wild_type] * len(parent_ids), return_tensors="pt"
            )["input_ids"]
            initial[:, positions] = model.tokenizer.mask_token_id
            torch.manual_seed(seed + 1000 + shard)
            trajectory = sample(model, initial, live_preview=False)
            sequences = trajectory["sequences"]
            orders = trajectory["step_positions"]
            parents.extend(sequences)
            all_orders.extend(orders.numpy())
            parent_tokens = model.tokenizer(sequences, return_tensors="pt")["input_ids"]
            parent_encoded = encode_positions(sequences, positions, alphabet)

            # Recreate a partially decoded parent by masking the positions
            # that ProteinGen filled last.
            for level, percentage in enumerate(percentages):
                count = round(len(positions) * percentage / 100)
                if count == 0:
                    raise ValueError(
                        "Each mask level must mask at least one selected position."
                    )
                partial = parent_tokens.clone()
                selected = orders[:, -count:]
                partial.scatter_(1, selected, model.tokenizer.mask_token_id)

                # Record the soft GP input before sampling any completions.
                # Masked positions use pMPNN marginals; visible residues stay one-hot.
                predicted = model.get_log_probs(partial.to(device))[:, positions][
                    :, :, amino_ids
                ].exp()
                predicted /= predicted.sum(-1, keepdim=True)
                masked = (partial[:, positions] == model.tokenizer.mask_token_id).numpy()
                soft = np.eye(len(alphabet), dtype=np.float32)[parent_encoded]
                soft[masked] = predicted.cpu().numpy()[masked]

                # Draw joint completions from that same partial sequence,
                # following the parent's remaining decoding order in every replicate.
                parent_rows = torch.arange(len(sequences)).repeat_interleave(n_completions)
                completed = []
                for start in range(0, len(parent_rows), batch_size):
                    rows = parent_rows[start : start + batch_size]
                    torch.manual_seed(
                        seed + 100000 + shard * 10000 + percentage * 100 + start
                    )
                    completed.extend(
                        sample(
                            model,
                            partial[rows],
                            in_order=list(selected[rows]),
                            live_preview=False,
                        )["sequences"]
                    )
                probabilities[level].append(soft)
                masks[level].append(masked)
                completions[level].append(
                    encode_positions(completed, positions, alphabet).reshape(
                        len(parent_ids), n_completions, len(positions)
                    )
                )
    # Join parent shards within each mask level so probabilities, masks, and
    # completions all use the same (level, parent) indices in the cache.
    result = {
        "sequences": np.array(parents),
        "orders": np.array(all_orders),
        "positions": np.array(positions),
        "percentages": np.array(percentages),
        "alphabet": np.array(list(alphabet)),
        "probabilities": np.stack([np.concatenate(level) for level in probabilities]),
        "completions": np.stack([np.concatenate(level) for level in completions]),
        "masks": np.stack([np.concatenate(level) for level in masks]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **result)
    output_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "model": "proteinmpnn",
                "temperature": temperature,
                "seed": seed,
                "batch_size": batch_size,
                "n_parents": n_parents,
                "n_completions": n_completions,
                "percentages": percentages,
                "positions": positions,
                "structure_sha256": hashlib.sha256(
                    structure_path.read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    return result


def load_samples(path: Path) -> dict[str, np.ndarray]:
    """Load the documented, compressed sequence/marginal arrays without pickle."""
    with np.load(path, allow_pickle=False) as cache:
        return dict(cache)


@torch.no_grad()
def evaluate_samples(
    samples: dict[str, np.ndarray],
    models: dict[str, LOCKGP] | dict[str, dict[str, LOCKGP]],
    *,
    batch_size: int,
) -> pl.DataFrame:
    """Compare soft and sampled predictions for target models or a saved ensemble."""
    first = next(iter(models.values()))
    predictors_by_fit = list(models.values()) if isinstance(first, dict) else [models]
    reference = predictors_by_fit[0]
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
            for predictors in predictors_by_fit:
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


def load_scores(
    sequences: list[str],
    structure_path: Path,
    positions: list[int],
    *,
    n_orders: int,
    seed: int,
    batch_size: int,
    device: str,
    cache_dir: Path,
    recompute: bool = False,
) -> pl.DataFrame:
    """Reuse sequence likelihoods, scoring missing rows on demand.

    Cache identity includes structure contents, positions, order count, and seed;
    changed scoring settings cannot reuse incompatible values. The shipped 505-row
    cache seeds only the original settings. Train/test assignments are irrelevant.
    """
    settings = {
        "model": "proteinmpnn",
        "temperature": 1.0,
        "structure_sha256": hashlib.sha256(structure_path.read_bytes()).hexdigest(),
        "positions": positions,
        "n_orders": n_orders,
        "seed": seed,
    }
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    cache_path = cache_dir / f"{key}.csv"
    original = json.loads((DATA_DIR / "evaluation_config.json").read_text())
    matches_original = (
        positions == original["pmpnn_positions"]
        and n_orders == original["pmpnn_score_orders"]
        and seed == original["pmpnn_score_seed"]
        and settings["structure_sha256"]
        == original["sources"]["data/af3_outputs/ephb1_wt_only_7kpm_template.cif"]
    )
    if not recompute and cache_path.exists():
        scores = pl.read_csv(cache_path)
    elif not recompute and matches_original:
        scores = pl.read_csv(DATA_DIR / "pmpnn_log_likelihoods.csv")
    else:
        scores = pl.DataFrame(
            schema={"variant": pl.String, "log_likelihood": pl.Float64}
        )
    requested = pl.DataFrame({"variant": sequences})
    missing = (
        requested.unique(maintain_order=True)
        .join(scores, on="variant", how="anti")["variant"]
        .to_list()
    )
    if missing:
        print(
            f"Scoring {len(missing)} missing pMPNN sequences ({n_orders} orders each)",
            flush=True,
        )
        new = score_sequences(
            missing,
            structure_path,
            positions,
            n_orders=n_orders,
            seed=seed,
            batch_size=batch_size,
            device=device,
        )
        scores = pl.concat([scores, new], how="vertical_relaxed")
    cache_dir.mkdir(parents=True, exist_ok=True)
    scores.write_csv(cache_path)
    cache_path.with_suffix(".json").write_text(json.dumps(settings, indent=2) + "\n")
    return requested.join(
        scores, on="variant", how="left", validate="m:1", maintain_order="left"
    )


def evaluate_expression(
    splits: list[DatasetSplit],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fit on train datasets and predict test datasets, leaving validation aside.

    Each dataset has expression labels and a ``log_likelihood`` observation.
    Residual variance is the training mean squared residual, as in the paper.
    """
    predictions, fits = [], []
    for i, (train, _, test) in enumerate(splits):
        split = f"split_{i}"
        x_train = np.column_stack(
            [np.ones(len(train)), train.observations["log_likelihood"]]
        )
        x_test = np.column_stack(
            [np.ones(len(test)), test.observations["log_likelihood"]]
        )
        y_train = train.labels.detach().cpu().numpy()
        coefficients = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
        variance = np.mean((y_train - x_train @ coefficients) ** 2)
        predictions.append(
            pl.DataFrame(
                {
                    "split": split,
                    "variant": test.sequences,
                    "target": "expression",
                    "observed": test.labels.detach().cpu().numpy(),
                    "predicted": x_test @ coefficients,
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
                "n_train": len(train),
            }
        )
    return pl.concat(predictions), pl.DataFrame(fits)

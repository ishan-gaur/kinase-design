"""Generate the mask-free approximation experiment with ProteinGen sampling."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from proteingen.data import load_pdb
from proteingen.modeling import ProteinMPNN
from proteingen.sampling import sample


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
def sample_completions(
    wild_type: str,
    structure_path: Path,
    positions: list[int],
    *,
    n_parents: int,
    n_completions: int,
    percentages: list[int],
    temperature: float,
    seed: int,
    batch_size: int,
    device: str,
    output_path: Path,
) -> dict[str, np.ndarray]:
    """Sample parents, remask ordered suffixes, then sample independent completions.

    Four shards and the seed offsets follow the original sampling script.
    The default experiment is 50 parents × 5 mask levels × 100 completions.
    """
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
            orders = []
            for parent_id in parent_ids:
                rng = torch.Generator().manual_seed(seed + int(parent_id))
                orders.append(
                    torch.tensor(positions)[
                        torch.randperm(len(positions), generator=rng)
                    ]
                )
            initial = model.tokenizer(
                [wild_type] * len(parent_ids), return_tensors="pt"
            )["input_ids"]
            initial[:, positions] = model.tokenizer.mask_token_id
            torch.manual_seed(seed + 1000 + shard)
            sequences = sample(model, initial, in_order=orders, live_preview=False)[
                "sequences"
            ]
            parents.extend(sequences)
            all_orders.extend([order.numpy() for order in orders])
            parent_encoded = encode_positions(sequences, positions, alphabet)
            for level, percentage in enumerate(percentages):
                count = round(len(positions) * percentage / 100)
                if count == 0:
                    raise ValueError(
                        "Each mask level must mask at least one selected position."
                    )
                partial = model.tokenizer(sequences, return_tensors="pt")["input_ids"]
                selected = torch.stack([order[-count:] for order in orders])
                partial.scatter_(1, selected, model.tokenizer.mask_token_id)
                predicted = model.get_log_probs(partial.to(device))[:, positions][
                    :, :, amino_ids
                ].exp()
                predicted /= predicted.sum(-1, keepdim=True)
                masked = np.stack(
                    [np.isin(positions, order.numpy()) for order in selected]
                )
                soft = np.eye(len(alphabet), dtype=np.float32)[parent_encoded]
                soft[masked] = predicted.cpu().numpy()[masked]
                repeated = partial.repeat_interleave(n_completions, dim=0)
                completion_orders = [
                    order for order in selected for _ in range(n_completions)
                ]
                completed = []
                for start in range(0, len(repeated), batch_size):
                    torch.manual_seed(
                        seed + 100000 + shard * 10000 + percentage * 100 + start
                    )
                    completed.extend(
                        sample(
                            model,
                            repeated[start : start + batch_size],
                            in_order=completion_orders[start : start + batch_size],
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

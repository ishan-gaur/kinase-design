"""Compare selected designs and measured libraries on the same GP prediction scale."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from proteingen.modeling import LOCKGP

from .constants import OUTPUTS_DIR
from .plots import mutational_distances, pairwise_hamming_distances


def sampling_runs() -> dict[str, Path]:
    """List completed runs under outputs, newest first."""
    paths = sorted(
        OUTPUTS_DIR.rglob("sequences.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return {
        str(path.parent.relative_to(OUTPUTS_DIR)): path.parent
        for path in paths
        if path.with_name("settings.json").is_file()
    }


def run_gp_checkpoints(run_dir: Path) -> dict[str, Path]:
    """Resolve the recorded checkpoints, including runs downloaded from Modal."""
    settings = json.loads((run_dir / "settings.json").read_text())
    paths = {}
    for target, relative_path in settings["gp_checkpoints"].items():
        bundled_path = run_dir.parent / relative_path
        paths[target] = (
            bundled_path if bundled_path.is_dir() else OUTPUTS_DIR / relative_path
        )
    return paths


@torch.inference_mode()
def compare_library_sequences(
    libraries: dict[str, list[str]],
    wild_type: str,
    checkpoints: dict[str, Path],
    batch_size: int,
) -> pl.DataFrame:
    """Score each distinct sequence once and retain its count in each library."""
    rows = [
        (name, sequence)
        for name, sequences in libraries.items()
        for sequence in sequences
    ]
    membership = (
        pl.DataFrame(rows, schema=["library", "sequence"], orient="row")
        .group_by("library", "sequence", maintain_order=True)
        .len(name="count")
    )
    sequences = membership["sequence"].unique(maintain_order=True).to_list()
    scores = pl.DataFrame(
        {
            "sequence": sequences,
            "distance_to_wt": mutational_distances(sequences, wild_type),
        }
    )
    for target in ("expression", "activity"):
        model = LOCKGP.from_checkpoint(checkpoints[target]).eval()
        means = []
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            ids = model.tokenizer(batch, return_tensors="pt")["input_ids"]
            mean, _ = model.predict(ids)
            means.extend(mean.tolist())
        scores = scores.with_columns(pl.Series(f"predicted_{target}", means))
    return membership.join(scores, on="sequence", how="left")


def summarize_libraries(
    comparison: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Compute distances over distinct unordered pairs within each library."""
    rows = []
    distances = {}
    for (library,), group in comparison.group_by("library", maintain_order=True):
        sequences = group["sequence"].to_list()
        pairwise = (
            pairwise_hamming_distances(sequences)
            if len(sequences) > 1
            else np.array([])
        )
        distances[library] = pairwise
        rows.append(
            {
                "library": library,
                "entries": group["count"].sum(),
                "unique_sequences": len(sequences),
                "median_distance_to_wt": group["distance_to_wt"].median(),
                "median_pairwise_distance": float(np.median(pairwise))
                if pairwise.size
                else None,
                "median_predicted_expression": group["predicted_expression"].median(),
                "median_predicted_activity": group["predicted_activity"].median(),
            }
        )
    return pl.DataFrame(rows), distances

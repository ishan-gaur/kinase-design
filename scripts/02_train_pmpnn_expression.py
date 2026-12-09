"""Fit the expression regression and save the decoding orders used at inference."""

import argparse
import json
import time

import torch

from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
from kinase_design.data import load_data
from kinase_design.deg_particle_sampling import fit_expression_regression
from kinase_design.pmpnn_sampling import load_scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Defaults to the current time in nanoseconds")
    args = parser.parse_args()
    seed = time.time_ns() if args.seed is None else args.seed
    torch.manual_seed(seed)
    scoring_positions = json.loads((DATA_DIR / "evaluation_config.json").read_text())["pmpnn_positions"]
    calibration_data = load_data(singles=False, combis=True, guided=False, targets=["expression"])
    n_orders = 10
    scores = load_scores(
        calibration_data.sequences,
        DATA_DIR / "ephb1_structure.cif",
        scoring_positions,
        n_orders=n_orders,
        batch_size=32,
        device="cuda" if torch.cuda.is_available() else "cpu",
        cache_dir=OUTPUTS_DIR / "pmpnn_likelihoods",
    )
    coefficients, variance = fit_expression_regression(
        scores["log_likelihood"].to_list(), calibration_data.labels
    )
    positions = torch.tensor(scoring_positions)
    order_rng = torch.Generator().manual_seed(seed)
    checkpoint = {
        "coefficients": coefficients,
        "variance": variance,
        "decoding_orders": [
            positions[torch.randperm(len(positions), generator=order_rng)].tolist()
            for _ in range(n_orders)
        ],
        "scoring_positions": scoring_positions,
        "n_calibration_sequences": len(calibration_data),
        "seed": seed,
    }
    checkpoint_path = OUTPUTS_DIR / "pmpnn_expression" / "model.json"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(json.dumps(checkpoint, indent=2) + "\n")


if __name__ == "__main__":
    main()

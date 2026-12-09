"""Sample kinase designs with DEG prefixes and Bayesian particle selection."""

import argparse
import json
import time
from pathlib import Path

import polars as pl
import torch
from proteingen.data import load_pdb
from proteingen.modeling import LOCKGP, IndependentTargets, MeanFieldEstimator, ProteinMPNN

from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
from kinase_design.deg_particle_sampling import (
    PMPNNExpression,
    sample_deg_then_particles,
)

# Fit both predictors first (see Guided sampling in README.md).
argument_parser = argparse.ArgumentParser(description=__doc__)
argument_parser.add_argument(
    "--seed", type=int, help="Torch seed (defaults to the current time in nanoseconds)"
)
argument_parser.add_argument("--n-sequences", type=int, default=100)
argument_parser.add_argument("--n-particles", type=int, default=10)
argument_parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "guided_sampling")
arguments = argument_parser.parse_args()
sampling_seed = time.time_ns() if arguments.seed is None else arguments.seed
sampling_settings = {
    "seed": sampling_seed,
    "n_sequences": arguments.n_sequences,
    "n_particles": arguments.n_particles,
    "remaining_positions": 7,  # Other design positions use DEG.
    "batch_size": 1,
    "activity_threshold": 0.5,  # Paper value; adjust using your threshold sweep.
    "expression_threshold": 0.5,
    "temperature": 0.3,
    "marginal_temperature": 1.0,
    "scoring_batch_size": 32,
}

device = "cuda" if torch.cuda.is_available() else "cpu"
expression_checkpoint_path = OUTPUTS_DIR / "pmpnn_expression" / "model.json"
gp_checkpoint_dir = OUTPUTS_DIR / "lock_gp"
gp_models = {
    target_name: LOCKGP.from_checkpoint(
        gp_checkpoint_dir / target_name, include_observation_noise=False
    )
    for target_name in ("activity", "expression")
}
design_positions = gp_models["activity"].positions
kinase_structure_path = DATA_DIR / "ephb1_structure.cif"
if_model = ProteinMPNN("proteinmpnn").to(device).eval()
activity_expression_scorer = (
    MeanFieldEstimator(
        if_model,
        IndependentTargets(gp_models),
        marginal_temperature=sampling_settings["marginal_temperature"],
    )
    .to(device)
    .eval()
)

pmpnn_exp_predictor = PMPNNExpression.from_checkpoint(
    expression_checkpoint_path, if_model, batch_size=sampling_settings["scoring_batch_size"]
).to(device).eval()
torch.manual_seed(sampling_seed)
wild_type_sequence = "".join((DATA_DIR / "wt.fasta").read_text().splitlines()[1:])
with (
    if_model.conditioned_on({"structure": load_pdb(kinase_structure_path)}),
    if_model.with_temp(sampling_settings["temperature"]),
    activity_expression_scorer.with_target(
        {
            "activity": sampling_settings["activity_threshold"],
            "expression": sampling_settings["expression_threshold"],
        }
    ),
    pmpnn_exp_predictor.with_target(sampling_settings["expression_threshold"]),
):
    sampled_particles = sample_deg_then_particles(
        if_model,
        activity_expression_scorer,
        pmpnn_exp_predictor,
        wild_type_sequence,
        design_positions,
        n_sequences=sampling_settings["n_sequences"],
        n_particles=sampling_settings["n_particles"],
        remaining_positions=sampling_settings["remaining_positions"],
        batch_size=sampling_settings["batch_size"],
    )
sampling_output_dir = arguments.output_dir
sampling_output_dir.mkdir(parents=True, exist_ok=True)
sampled_particles.write_csv(sampling_output_dir / "particles.csv")
sampled_particles.filter(pl.col("selected")).write_csv(sampling_output_dir / "sequences.csv")
run_settings = {
    **sampling_settings,
    "positions": design_positions,
    "n_guided_positions": len(design_positions) - sampling_settings["remaining_positions"],
    "expression_checkpoint": str(expression_checkpoint_path.relative_to(OUTPUTS_DIR)),
    "gp_checkpoints": {
        target: str((gp_checkpoint_dir / target).relative_to(OUTPUTS_DIR))
        for target in gp_models
    },
}
(sampling_output_dir / "settings.json").write_text(json.dumps(run_settings, indent=2) + "\n")

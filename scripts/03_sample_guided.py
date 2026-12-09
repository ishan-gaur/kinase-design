"""Sample kinase designs with DEG prefixes and weighted particle selection."""

import argparse
import json
import time
from pathlib import Path

import polars as pl
import torch
from proteingen.data import load_pdb
from proteingen.modeling import (
    DEG,
    LOCKGP,
    IndependentTargets,
    MarginalImputationPredictor,
    ProteinMPNN,
)

from proteingen.sampling import (
    any_order_ancestral_step,
    sample_particles,
    sample_reweighted_particles,
)
from proteingen.sampling.sampling import tensor_to_string

from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
from kinase_design.pmpnn_expression import PMPNNExpression

# Fit both predictors first (see Guided sampling in README.md).
argument_parser = argparse.ArgumentParser(description=__doc__)
argument_parser.add_argument(
    "--seed", type=int, help="Torch seed (defaults to the current time in nanoseconds)"
)
argument_parser.add_argument("--n-sequences", type=int, default=100)
argument_parser.add_argument("--n-particles", type=int, default=10)
argument_parser.add_argument(
    "--output-dir", type=Path, default=OUTPUTS_DIR / "guided_sampling"
)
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

# DEG scores partial sequences with both GPs using imputed residue marginals.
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
tokenizer = if_model.tokenizer
mask_token_id = tokenizer.mask_token_id
joint_gp = IndependentTargets(gp_models)
prefix_predictor = MarginalImputationPredictor(
    if_model,
    joint_gp,
    marginal_temperature=sampling_settings["marginal_temperature"],
).to(device).eval()

# Completed particles use the expression regression and the activity GP.
expression_checkpoint_path = OUTPUTS_DIR / "pmpnn_expression" / "model.json"
pmpnn_exp_predictor = PMPNNExpression.from_checkpoint(
    expression_checkpoint_path,
    if_model,
    batch_size=sampling_settings["scoring_batch_size"],
).to(device).eval()
# Completions arrive as pMPNN token IDs, so its predictor supplies the joint tokenizer.
unmasked_predictor = IndependentTargets(
    {"expression": pmpnn_exp_predictor, "activity": gp_models["activity"]}
).to(device).eval()

torch.manual_seed(sampling_seed)
fasta_lines = (DATA_DIR / "wt.fasta").read_text().splitlines()
wild_type_sequence = "".join(fasta_lines[1:])
n_sequences = sampling_settings["n_sequences"]
n_particles = sampling_settings["n_particles"]
batch_size = sampling_settings["batch_size"]
remaining_positions = sampling_settings["remaining_positions"]
if not 0 < remaining_positions <= len(design_positions):
    raise ValueError("remaining_positions must be between 1 and the design length")
if min(n_sequences, n_particles, batch_size) < 1:
    raise ValueError("Sequence count, particle count and batch size must be positive")
n_guided_positions = len(design_positions) - remaining_positions
thresholds = {
    "activity": sampling_settings["activity_threshold"],
    "expression": sampling_settings["expression_threshold"],
}

def particle_rows(result, first_prefix, tokenizer):
    """Flatten [prefix, particle] results in the order used for the sequences."""
    particles = result["particles"]
    prefix_count, particle_count = particles.shape[:2]
    particle_ids = torch.arange(particle_count)
    prefix_ids = torch.arange(first_prefix, first_prefix + prefix_count)
    selected_ids = result["indices"].cpu().reshape(prefix_count, 1)
    selected = particle_ids == selected_ids
    return pl.DataFrame({
        "prefix": prefix_ids.repeat_interleave(particle_count).tolist(),
        "particle": particle_ids.repeat(prefix_count).tolist(),
        "sequence": tensor_to_string(particles.flatten(0, 1), tokenizer),
        "log_weight": result["log_weights"].flatten().cpu().tolist(),
        "selected": selected.flatten().tolist(),
    })


deg_model = DEG(if_model, prefix_predictor)
particle_batches = []
with (
    torch.no_grad(),
    if_model.conditioned_on({"structure": load_pdb(kinase_structure_path)}),
    if_model.with_temp(sampling_settings["temperature"]),
    prefix_predictor.with_target(thresholds),
    unmasked_predictor.with_target(thresholds),
):
    for start in range(0, n_sequences, batch_size):
        count = min(batch_size, n_sequences - start)
        batch_end = start + count
        prefix_range = f"Prefixes {start + 1}–{batch_end}"
        wild_type_batch = tokenizer([wild_type_sequence] * count, return_tensors="pt")
        tokens = wild_type_batch["input_ids"].to(if_model.device)
        tokens[:, design_positions] = mask_token_id
        for step in range(n_guided_positions):
            any_order_ancestral_step(
                deg_model,
                tokens,
                n_parallel=1,
                mask_token_id=mask_token_id,
            )
            print(
                f"{prefix_range}: DEG {step + 1}/{n_guided_positions}",
                flush=True,
            )

        particles = sample_particles(if_model, tokens, n_particles=n_particles)
        result = sample_reweighted_particles(
            unmasked_predictor, particles, source_vocabulary=tokenizer.vocab
        )
        particle_batches.append(particle_rows(result, start, tokenizer))
        print(f"Selected {batch_end}/{n_sequences} sequences", flush=True)

# Save results
sampled_particles = pl.concat(particle_batches)
sampling_output_dir = arguments.output_dir
sampling_output_dir.mkdir(parents=True, exist_ok=True)
sampled_particles.write_csv(sampling_output_dir / "particles.csv")
selected_sequences = sampled_particles.filter(pl.col("selected"))
selected_sequences.write_csv(sampling_output_dir / "sequences.csv")
run_settings = {
    **sampling_settings,
    "positions": design_positions,
    "n_guided_positions": n_guided_positions,
    "expression_checkpoint": str(expression_checkpoint_path.relative_to(OUTPUTS_DIR)),
    "gp_checkpoints": {
        target: str((gp_checkpoint_dir / target).relative_to(OUTPUTS_DIR))
        for target in gp_models
    },
}
settings_path = sampling_output_dir / "settings.json"
settings_path.write_text(json.dumps(run_settings, indent=2) + "\n")

"""Fit activity and expression LOCK-GPs to the redesigned library, including WT."""

import torch

from proteingen.data import fully_unmasked, no_noise
from proteingen.modeling import LOCKGP

from kinase_design.constants import OUTPUTS_DIR
from kinase_design.data import load_data

dataset = load_data(singles=False, combis=True, guided=False)
sequences = dataset.sequences
# Keep positions with more than one observed amino acid across the library.
variable_positions = []
for position in range(len(sequences[0])):
    observed_amino_acids = {sequence[position] for sequence in sequences}
    if len(observed_amino_acids) > 1:
        variable_positions.append(position)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for column, name in enumerate(("activity", "expression")):
    model = LOCKGP(len(sequences[0]), positions=variable_positions).to(device)
    collate = dataset.collator(model, no_noise, fully_unmasked)
    function_dataset = collate(list(dataset))
    model.fit(function_dataset.input_ids.to(device), function_dataset.labels[:, column])
    model.cpu().save(OUTPUTS_DIR / "lock_gp" / name)

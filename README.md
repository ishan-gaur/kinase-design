# Tyrosine Kinase Guided Design

## Environment

#TODO add the command for uv installation
Run `uv sync` from this directory. The Python 3.12 environment is in `.venv/`.

## Layout

- `data/`: input measurements for singles, combis (redesigned), and guided
  variants, plus the WT sequence.
- `src/kinase_design/constants.py`: project paths derived from the source file's location.
- `src/kinase_design/data.py`: normalized ProteinDataset and table loaders.
- `src/kinase_design/plots.py`: reusable figures and Hamming distance calculations.
- `outputs/`: generated results.

The input CSVs have measured `rate` and `concentration` values, not WT-normalized
values. The guided measurements are the collaborator's version and include a WT
row. `data/data_manifest.json` records input file hashes.

## Loading data

From this directory:

```python
from kinase_design.data import load_data, load_tables

# All three library flags are required; combis contains the redesigned variants.
dataset = load_data(singles=False, combis=True, guided=False)
# Default labels: columns [activity, expression], shape (N, 2).
activity = load_data(singles=True, combis=True, guided=False, targets=["activity"])
# One selected target gives labels of shape (N,).
libraries = load_tables()  # Named Polars tables for plotting.
```

The dataset contains full sequences and WT-normalized labels. Shared sequences
across selected libraries remain separate observations; keep them in the same
split when evaluating a model to avoid leakage.

Each frame has one row per full-length sequence in `variant`. It includes
`rate_wt`, `concentration_wt`, `activity_wt`, `n_replicates`, and `is_wt`.
The combis frame also retains `model`. The loader clips negative rates to zero,
normalizes each measurement using WT rows from its own library, then averages
replicates for each sequence. `activity_wt` uses the mean WT specific activity
(`rate / concentration`) as its reference, so every library's WT row has a mean
of 1 for all three normalized measurements.

## Exploring the libraries

Run `uv run marimo edit notebooks/libraries_overview.py` from this directory.
The notebook displays figures from `kinase_design.plots`: activity versus
expression, mutations from WT versus activity, and within-library pairwise
Hamming distance distributions for all three libraries.

## Train the guidance GPs

ProteinGen is temporarily an editable local dependency in `pyproject.toml`.

```bash
uv sync
uv run python scripts/train_lock_gp.py
```

`train_lock_gp.py` loads the redesigned library through `kinase_design.data`,
receives a ProteinGen `ProteinDataset`, and fits separate LOCK-GP models for
WT-normalized specific activity and expression. Training does not require a
threshold; set a guidance threshold later with `model.with_target(value)`.
Model checkpoints are saved under `outputs/lock_gp/activity/` and
`outputs/lock_gp/expression/`.
The default 2,000-iteration fit is a full CPU exact-GP optimization.

The script fits every unique sequence in the loaded redesigned library,
including WT. Kernel positions are the positions that vary across those
sequences. The current data have 538 sequences and 76 variable positions.

## Paper evaluations

```bash
uv run marimo edit notebooks/gp_training.py
uv run marimo edit notebooks/pmpnn_expression.py
uv run marimo edit notebooks/mask_free_approximation.py
```

- **GP notebook:** fit models, held-out Spearman correlations, and guidance
  threshold sweeps. Choose either the original 15 balanced holdouts or 10-fold CV.
  The cells fit the models, evaluate held-out predictions, then compute masked
  predictions and select the activity guidance threshold.
- **pMPNN notebook:** fit expression versus log likelihood on training rows and
  report held-out Spearman correlations. Cached likelihoods are the default;
  recomputation uses ProteinGen teacher-forced decoding (10 orders, temperature 1).
  Choose the original 15 random pMPNN holdouts or either GP split scheme.
- **Mask-free notebook:** compare pMPNN marginals with empirical completion
  frequencies and soft GP predictions with average completion predictions.
  Defaults to cached paper samples and predictions. Set `recompute_predictions`
  to reevaluate with newly fitted GPs, or `regenerate_samples` to sample new
  sequences using ProteinGen and evaluate them.

Notebook settings are editable configuration cells; helpers and plots live in
`src/kinase_design/`. Results go under `outputs/`.

### GP evaluation details

Results are saved under `outputs/gp_evaluation/<scheme>/`. The Spearman CSV has
one row per split, plus a pooled row, with separate activity and expression
columns. Pooled scores average held-out predictions per sequence before ranking.

The threshold sweep uses ProteinMPNN marginals at masked positions and latent
GP variance. It plots high- and low-activity group probabilities and their signed
difference. Select the largest tested threshold with positive high-minus-low
separation at every masking time. This group comparison supersedes the current
manuscript wording about a success probability above 0.5. The newly fitted LOCKGP
and default pMPNN temperature 0.3 can produce different thresholds from older
clipped-BLOSUM diagnostic figures. Checkpoints and generated outputs are ignored
by Git. The notebook's analysis and plotting helpers live in `src/kinase_design/`.

### Historical splits and cached results

`data/evaluation_splits.csv` stores assignments by sequence, independent of CSV
row order. The original evaluations use 505 redesigned sequences and 74 GP
positions; the full training script above still includes WT and all 538 current
sequences. pMPNN likelihood scoring uses the original 76 design positions.
Current evaluations use the normalized labels from `load_data`, so results can
change from the archived analyses when measurement aggregation differs.
`data/evaluation_config.json` records seeds, positions, and source hashes.

The compressed mask-free cache is about 0.9 MB: 50 parent sequences, five masking
levels, and 100 completions per parent per level. The NPZ contains parents,
position/order arrays, masks, pMPNN marginals, and amino-acid indices for generated
completions. Reconstruct full completions by replacing the parent's residues at
`positions` using `alphabet[completions]`. Cached prediction CSVs are from the
**original fitted ensemble**; they are not predictions from newly trained GPs.
`data/cache/mask_free_metadata.json` records provenance and array shapes.
Prediction errors are absolute differences in WT-normalized units; intervals
bootstrap parents. TV distances use all 100 completions, matching the original
analysis code (the attached manuscript caption says 50).

## Before submission

The `ProteinGen source` CI check intentionally fails while ProteinGen points to
a local checkout. After the changes land in ProteinGen, switch to the merged
commit and update the lockfile:

```bash
uv add "proteingen[gp] @ git+https://github.com/ishan-gaur/proteingen.git" --rev FULL_COMMIT_SHA
uv sync --locked
```

The check requires the GitHub URL, a full commit SHA, and a matching Git source
in `uv.lock`. Make `pinned-source` a required check when this repository is hosted
on GitHub so a local dependency cannot pass the merge gate.

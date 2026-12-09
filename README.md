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

Run `uv run marimo edit notebooks/01_libraries_overview.py` from this directory.
The notebook displays figures from `kinase_design.plots`: activity versus
expression, mutations from WT versus activity, and within-library pairwise
Hamming distance distributions for all three libraries.

## Train the guidance GPs

ProteinGen is temporarily an editable local dependency in `pyproject.toml`.

```bash
uv sync
uv run python scripts/01_train_lock_gp.py
```

`01_train_lock_gp.py` loads the redesigned library through `kinase_design.data`,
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
uv run marimo edit notebooks/02_gp_training.py
uv run marimo edit notebooks/03_product_of_marginals_approximation.py
uv run marimo edit notebooks/04_pmpnn_expression.py
uv run marimo edit notebooks/05_sampled_library_comparison.py
```

- **Sampled library comparison:** choose a sampling run to compare selected sequences with singles, combis, and guided by WT distance, within-library pairwise distance, and GP-predicted activity and expression. The notebook saves predictions, a summary, and the comparison figure under the selected run.
- **GP notebook:** fit models, held-out Spearman correlations, and guidance
  threshold sweeps. Draw fresh 15 activity-balanced holdouts or shuffled 10-fold CV
  from all 538 loaded redesigned sequences.
  The cells fit the models, evaluate held-out predictions, then compute masked
  predictions and select the activity guidance threshold.
- **pMPNN notebook:** fit expression versus log likelihood on training rows and
  report held-out Spearman correlations. Draw fresh 15 random holdouts or
  balanced holdouts. Reuse cached ProteinGen teacher-forced likelihoods
  (10 orders per sequence, temperature 1), scoring missing rows with fresh orders.
  Set `recompute_likelihoods = True` to rescore all 538 sequences. Scores are stored
  under `outputs/pmpnn_likelihoods/`, keyed by structure and scoring settings.
- **Product-of-marginals notebook:** compare pMPNN marginals with empirical completion
  frequencies and soft GP predictions with average completion predictions.
  Defaults to cached paper samples and evaluates them with the activity and
  expression GPs trained on the whole redesigned library. Missing checkpoints
  trigger `scripts/01_train_lock_gp.py`. Set `regenerate_samples` to sample new
  sequences using ProteinGen and evaluate them. Each regeneration uses a fresh
  seed, recorded with its output, and an independent decoding order per parent.
  The 100 completions of a parent reuse its remaining decoding order.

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

Random splitting is provided by `ProteinDataset`:

```python
dataset.split(n_splits=10)  # shuffled tenfold; every row tested once
dataset.split(test_size=0.2)  # five disjoint folds
dataset.split(n_splits=15, test_size=20, disjoint=False)  # repeated holdouts
```

Each returns `(train, val, test)` tuples; `val` is `None` by default. ProteinGen
also supports `val_size`, implemented by splitting each non-test dataset again
with `n_splits=1`. Fractions refer to the full dataset. The paper evaluations use
no validation set: training uses the test complement. Sizes can be counts or
fractions; `-1` means the rest. By default, test
sets are disjoint. `activity_balanced_splits(dataset, activity=..., seed=...)`
retains the paper's 15 holdouts with 6 activity > 0.6 and 14 activity <= 0.6 rows.
The notebooks pass these dataset tuples directly to GP fitting, held-out
prediction, and threshold evaluation. pMPNN expression datasets carry
`log_likelihood` observations before splitting, so regression also consumes the
train/test datasets directly. Validation rows are excluded from training and
test metrics. `save_splits(splits, path)` only serializes membership to JSON.

All notebook split schemes draw fresh assignments. GP fitting does not reset
the random seed, and threshold masking orders and bootstrap resamples are fresh
on each execution. The helpers retain optional seeds for deterministic tests.
For paired GP/pMPNN comparisons, reuse saved assignments.
Each training run saves its train/validation/test membership in `splits.json`;
checkpoint consumers load its model names rather than creating another random
split. Existing checkpoints with the old CSV manifest remain loadable.

Both notebooks now evaluate all 538 redesigned sequences. The GP notebook derives
76 variable positions from those sequences. The original loader removed
nonpositive-rate replicates before averaging, entirely excluding 33 sequences
whose rates were all negative (13 ProteinMPNN, 20 F2S). The current loader clips
those rates to zero and retains the sequences. WT was already in the historical
505. This preprocessing change also changes means for sequences with mixed-sign
replicates, so fresh results need not match archived evaluations.

`data/evaluation_splits.csv` remains an archival record of the original
505-sequence assignments. `data/evaluation_config.json` records original seeds,
74 GP positions, 76 pMPNN scoring positions, and source hashes. Cached mask-free
experiments retain their original position set and provenance.

ProteinGen's `dataset.select(indices)` returns another `ProteinDataset`, preserving
sequences, labels, and all observations together. Row indices or boolean masks
can come from any splitter; kinase-specific balancing stays in kinase-design.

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

## Guided sampling

Fit the two GPs and the pMPNN expression regression once before sampling. The
two training scripts are independent. Sampling loads both sets of fitted parameters.

```bash
uv run python scripts/01_train_lock_gp.py
uv run python scripts/02_train_pmpnn_expression.py
uv run python scripts/03_sample_guided.py
```

The sampling settings and both guidance stages live in `scripts/03_sample_guided.py`.

- The sampling script composes two layers from `proteingen.modeling`.
  `IndependentTargets` multiplies the threshold probabilities from the activity
  and expression GPs. `MarginalImputationPredictor` evaluates that joint predictor at
  the expected one-hot features under pMPNN's masked-residue marginals.
  Both the sampler and threshold sweep use `LOCKGP` with observation noise excluded.
- `PMPNNExpression`: Gaussian expression regression calibrated on the full loaded
  redesigned library, including WT. The pMPNN cache loader computes missing
  scores rather than dropping measurements. Held-out evaluation remains in the
  expression notebook.
  The training script saves the regression coefficients, residual variance and
  10 decoding orders in `outputs/pmpnn_expression/model.json`. Sampling reuses
  these orders to score new sequences at temperature 1.
- The script generates DEG prefixes and draws 10 independent completions per prefix.
  A second `IndependentTargets` combines the activity GP and `PMPNNExpression`
  to weight the draw of one completed sequence.

ProteinGen's `sample_particles` completes independent copies of each prefix.
`sample_reweighted_particles` scores the completions with the particle predictor and
makes one weighted draw per prefix. Selection is conditional
on each fixed prefix; it does not correct the distribution of DEG prefixes.

Design positions come from the loaded GP checkpoint. Newly fitted full-library
models use 76 positions, giving **69 DEG + 7 completion** by default. Historical
74-position checkpoints give **67 + 7**; the methods describe **67 + 8**. The
remaining-position count stays editable and the actual counts are saved.
Prefix guidance uses both GPs, and final selection uses both activity and pMPNN expression, as
specified in the methods; the old scripts also offered activity-only prefixes
and expression-only post-selection. This is a native reimplementation, not a
claim of identical historical random draws.

Defaults retain the paper's activity threshold 0.5, expression threshold 0.5,
sampling temperature 0.3, and marginal temperature 1. Change these settings to
match the threshold sweep for your fitted models. The notebook uses marginal
temperature 0.3; set it here too when adopting that sweep's threshold. Expression
scoring uses shared random orders for all candidates so identical sequences get identical scores, independent of
batch composition. The cached calibration features averaged independently
randomized orders; both estimate the same order-averaged log-likelihood feature.

`outputs/guided_sampling/` receives all particles with normalized log weights
and selection flags, the selected sequences, and sampling settings with paths to the fitted checkpoints.
Duplicate sequences are retained, as expected for sampling with replacement.
Full sampling is expensive; lower sequence/particle counts for a trial run.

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

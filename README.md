<h1 align="center">Guided sampling code for: Computational design and multi-property optimization of sequence-divergent, functional tyrosine kinases</h1>

<p align="center">
  Kosuke Seki<sup>+,*</sup> · Ishan Gaur<sup>+</sup> · Amy B. Guo<br>
  Deniz Akpinaroglu · Jennifer Listgarten<sup>*</sup> · Tanja Kortemme<sup>*</sup><br>
  <small>+ Equal contribution · * Corresponding authors</small>
</p>

This repository contains the code for generating the guided kinase library and notebooks for analyzing the designs. The [previous version of the preprint](https://www.biorxiv.org/content/10.1101/2025.08.03.668353v1) describes the earlier study.

<p align="center">
  <img src="assets/library-divergence-activity.png" width="760" alt="Scatter plots of measured specific activity versus the number of amino acid differences from wild type for single mutants, redesigned variants, and guided variants. Histograms above each panel show divergence and those on the right show activity. The dashed line marks wild-type activity.">
</p>

## Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and clone [ProteinGen](https://github.com/ishan-gaur/proteingen). Set the `proteingen` path in `[tool.uv.sources]` in `pyproject.toml` to that checkout, then run from this repository's root:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh  # if uv is not installed
uv sync
```

`uv` creates a Python 3.12 environment in `.venv/`. The committed ProteinGen path points to the original development machine.

## Notebooks

Open a notebook with `uv run marimo edit notebooks/01_libraries_overview.py`. Substitute any of the numbered files below to explore the other analyses. Run commands from the repository root.

| Notebook | Analysis |
| --- | --- |
| `01_libraries_overview.py` | Measured libraries and sequence diversity |
| `02_gp_training.py` | GP training, evaluation, and guidance thresholds |
| `03_product_of_marginals_approximation.py` | Masked sequence approximation |
| `04_pmpnn_expression.py` | ProteinMPNN expression model evaluation |
| `05_sampled_library_comparison.py` | Sampled designs versus measured libraries |
| `06_activity_mutation_tree.py` | Activity-associated mutations and the guided-library tree |

The notebooks read `data/` and write generated results to `outputs/`. The comparison notebook lists completed runs and selects `modal_gpu_dec09/guided_50` by default when that run is available.

## Guided sampling

Train both predictors, then sample sequences:

```bash
uv run python scripts/01_train_lock_gp.py
uv run python scripts/02_train_pmpnn_expression.py
uv run python scripts/03_sample_guided.py
```

The first two scripts save checkpoints in `outputs/lock_gp/` and `outputs/pmpnn_expression/`. The sampling script saves selected sequences, particles, and settings in `outputs/guided_sampling/`. For a smaller run, use `uv run python scripts/03_sample_guided.py --n-sequences 2 --n-particles 2 --output-dir outputs/guided_sampling/trial`. Use `--seed` when reproducible sampling is needed.

## Citation

Seki, K., Gaur, I., Guo, A. B., Akpinaroglu, D., Listgarten, J., and Kortemme, T. *Computational design and multi-property optimization of sequence-divergent, functional tyrosine kinases*.

Previous preprint: [bioRxiv 2025.08.03.668353](https://doi.org/10.1101/2025.08.03.668353).

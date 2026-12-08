import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import json

    import marimo as mo
    import polars as pl

    from kinase_design.completions import sample_completions
    from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
    from kinase_design.evaluation import load_gp_splits, load_splits
    from kinase_design.evaluation_plots import (
        plot_approximation_errors,
        plot_marginal_distances,
    )
    from kinase_design.mask_free import (
        approximation_errors,
        evaluate_samples,
        load_samples,
        marginal_distances,
    )
    from kinase_design.plots import display_figure

    return (
        DATA_DIR,
        OUTPUTS_DIR,
        approximation_errors,
        display_figure,
        evaluate_samples,
        json,
        load_gp_splits,
        load_samples,
        load_splits,
        marginal_distances,
        mo,
        pl,
        plot_approximation_errors,
        plot_marginal_distances,
        sample_completions,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Testing the mask-free approximation

    By default, use the original **50 parents × 5 masking levels × 100 completions**
    and their cached predictions from the original 15-model LOCK-GP ensemble.
    No GP fitting, pMPNN weights, or sampling is needed to reproduce these plots.

    **Total variation** compares pMPNN marginals with empirical completion frequencies.
    **Prediction error** compares the soft-input prediction with the mean prediction
    over 100 completions. Empirical marginals provide a control for the GP's
    nonlinearity. Error bars bootstrap the 50 parent sequences.

    Set `recompute_predictions = True` to evaluate the models saved by the GP
    notebook. Set `regenerate_samples = True` to sample new sequences and evaluate
    them with those models. Both settings default to False to use the paper cache.
    """)


@app.cell
def _(DATA_DIR, OUTPUTS_DIR, json):
    config = json.loads((DATA_DIR / "evaluation_config.json").read_text())
    cache_dir = DATA_DIR / "cache"
    regenerate_samples = False
    recompute_predictions = False
    model_scheme = "balanced"  # Or "tenfold", after fitting it in gp_training.py.
    model_dir = OUTPUTS_DIR / "gp_evaluation" / model_scheme
    output_dir = OUTPUTS_DIR / "mask_free"
    output_dir.mkdir(parents=True, exist_ok=True)
    wild_type = "".join((DATA_DIR / "wt.fasta").read_text().splitlines()[1:])
    n_parents = 50
    n_completions = 100
    percentages = [20, 40, 60, 80, 100]
    temperature = 0.3
    sample_seed = 20261022
    batch_size = 128
    device = "cpu"
    return (
        batch_size,
        cache_dir,
        config,
        device,
        model_dir,
        model_scheme,
        n_completions,
        n_parents,
        output_dir,
        percentages,
        recompute_predictions,
        regenerate_samples,
        sample_seed,
        temperature,
        wild_type,
    )


@app.cell
def _(
    DATA_DIR,
    batch_size,
    cache_dir,
    config,
    device,
    load_samples,
    n_completions,
    n_parents,
    output_dir,
    percentages,
    regenerate_samples,
    sample_completions,
    sample_seed,
    temperature,
    wild_type,
):
    if regenerate_samples:
        samples = sample_completions(
            wild_type,
            DATA_DIR / "ephb1_structure.cif",
            config["gp_positions"],
            n_parents=n_parents,
            n_completions=n_completions,
            percentages=percentages,
            temperature=temperature,
            seed=sample_seed,
            batch_size=batch_size,
            device=device,
            output_path=output_dir / "new_samples.npz",
        )
    else:
        samples = load_samples(cache_dir / "mask_free_samples.npz")
    return (samples,)


@app.cell
def _(marginal_distances, output_dir, samples):
    tv_completions = (
        100  # Original script used 100; use 50 to match the manuscript caption.
    )
    distances = marginal_distances(samples, n_completions=tv_completions)
    distances.write_csv(output_dir / "marginal_distances.csv")
    return (distances,)


@app.cell(hide_code=True)
def _(display_figure, distances, output_dir, plot_marginal_distances):
    display_figure(
        plot_marginal_distances(distances), output_dir / "marginal_distances.png"
    )


@app.cell
def _(
    batch_size,
    cache_dir,
    evaluate_samples,
    load_gp_splits,
    load_splits,
    model_dir,
    model_scheme,
    output_dir,
    pl,
    recompute_predictions,
    regenerate_samples,
    samples,
):
    if recompute_predictions or regenerate_samples:
        models = load_gp_splits(
            model_dir, load_splits(model_scheme), ["activity", "expression"]
        )
        expectations = evaluate_samples(samples, models, batch_size=batch_size)
    else:
        expectations = pl.read_csv(cache_dir / "mask_free_predictions.csv")
    expectations.write_csv(output_dir / "predictions.csv")
    return (expectations,)


@app.cell
def _(approximation_errors, expectations, mo, output_dir):
    errors = approximation_errors(expectations, n_bootstrap=5000, seed=20261030)
    errors.write_csv(output_dir / "prediction_errors.csv")
    mo.ui.table(errors)
    return (errors,)


@app.cell(hide_code=True)
def _(display_figure, errors, output_dir, plot_approximation_errors):
    display_figure(
        plot_approximation_errors(errors), output_dir / "prediction_errors.png"
    )


if __name__ == "__main__":
    app.run()

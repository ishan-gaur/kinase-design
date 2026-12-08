import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import json

    import marimo as mo
    import numpy as np

    from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
    from kinase_design.data import load_data
    from kinase_design.evaluation import (
        fit_gp_splits,
        load_splits,
        predict_gp_splits,
        spearman_correlations,
    )
    from kinase_design.evaluation_plots import (
        plot_expression_distribution,
        plot_heldout_predictions,
        plot_thresholds,
    )
    from kinase_design.plots import display_figure
    from kinase_design.thresholds import (
        masked_predictions,
        select_activity_threshold,
        summarize_thresholds,
        threshold_probabilities,
    )

    return (
        DATA_DIR,
        OUTPUTS_DIR,
        display_figure,
        fit_gp_splits,
        json,
        load_data,
        load_splits,
        masked_predictions,
        mo,
        np,
        plot_expression_distribution,
        plot_heldout_predictions,
        plot_thresholds,
        predict_gp_splits,
        select_activity_threshold,
        spearman_correlations,
        summarize_thresholds,
        threshold_probabilities,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # GP training, held-out prediction, and guidance thresholds

    Choose the original **15 balanced holdouts** or **10-fold evaluation** below.
    Both use the saved 505-sequence cohort and 74 GP positions. The loader still
    includes WT; the historical evaluation assignments determine which rows enter
    these fits. To evaluate other input data, supply a matching split table.

    Each plotted point averages only predictions from models that held that
    sequence out. Results for the two schemes are saved separately. Change the
    settings below, then run the fitting and evaluation cells.
    """)


@app.cell(hide_code=True)
def _(mo):
    scheme = mo.ui.dropdown(
        ["balanced", "tenfold"], value="balanced", label="Split scheme"
    )
    mo.hstack([scheme])
    return (scheme,)


@app.cell
def _(DATA_DIR, OUTPUTS_DIR, json, load_data, load_splits, scheme):
    config = json.loads((DATA_DIR / "evaluation_config.json").read_text())
    targets = ["activity", "expression"]
    dataset = load_data(singles=False, combis=True, guided=False, targets=targets)
    splits = load_splits(scheme.value)
    positions = config["gp_positions"]
    maxiter = 2000
    seed = config["gp_seeds"][scheme.value]
    output_dir = OUTPUTS_DIR / "gp_evaluation" / scheme.value
    return (
        config,
        dataset,
        maxiter,
        output_dir,
        positions,
        seed,
        splits,
        targets,
    )


@app.cell
def _(
    dataset,
    fit_gp_splits,
    maxiter,
    output_dir,
    positions,
    seed,
    splits,
    targets,
):
    models = fit_gp_splits(
        dataset,
        splits,
        positions,
        targets,
        maxiter=maxiter,
        seed=seed,
        output_dir=output_dir,
    )
    return (models,)


@app.cell
def _(
    dataset,
    mo,
    models,
    output_dir,
    predict_gp_splits,
    spearman_correlations,
    splits,
    targets,
):
    predictions = predict_gp_splits(models, dataset, splits, targets)
    correlations = spearman_correlations(predictions)
    predictions.write_csv(output_dir / "heldout_predictions.csv")
    correlations.write_csv(output_dir / "spearman.csv")
    mo.ui.table(correlations)
    return (predictions,)


@app.cell(hide_code=True)
def _(display_figure, output_dir, plot_heldout_predictions, predictions):
    display_figure(
        plot_heldout_predictions(predictions), output_dir / "heldout_predictions.png"
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Guidance threshold selection

    At masked positions, use pMPNN amino-acid probabilities as the GP input.
    Use 11 masking times (including both endpoints) and latent GP variance.
    The original diagnostics have pMPNN temperature 1.0 and 0.3 versions; this
    notebook defaults to 0.3 and evaluates the newly fitted LOCKGP models.

    For activity, select the largest tested threshold with a positive **high minus
    low** difference at every masking time. This compares mean success probabilities
    between measured activity groups; it does not require either probability to
    exceed 0.5. If no tested threshold qualifies, report that explicitly.
    For expression, inspect the predicted-value distribution and probability
    curves; the paper chose 0.5 WT from the separation between prediction clusters.
    These data select guidance settings, so this is not an independent test of
    the selected threshold. Changing thresholds reuses the masked predictions.
    """)


@app.cell(hide_code=True)
def _(display_figure, output_dir, plot_expression_distribution, predictions):
    display_figure(
        plot_expression_distribution(predictions),
        output_dir / "expression_distribution.png",
    )


@app.cell
def _(DATA_DIR, config, np):
    structure_path = DATA_DIR / "ephb1_structure.cif"
    times = np.linspace(0, 1, config["mask_time_points"]).tolist()
    mask_seed = config["mask_seed"]
    pmpnn_temperature = 0.3
    batch_size = 32
    device = "cpu"  # Change to "cuda" when available.
    include_observation_noise = False
    return (
        batch_size,
        device,
        include_observation_noise,
        mask_seed,
        pmpnn_temperature,
        structure_path,
        times,
    )


@app.cell
def _(
    batch_size,
    dataset,
    device,
    include_observation_noise,
    mask_seed,
    masked_predictions,
    models,
    output_dir,
    pmpnn_temperature,
    positions,
    splits,
    structure_path,
    targets,
    times,
):
    masked = masked_predictions(
        models,
        dataset,
        splits,
        targets,
        structure_path,
        positions,
        times=times,
        temperature=pmpnn_temperature,
        seed=mask_seed,
        batch_size=batch_size,
        device=device,
        include_observation_noise=include_observation_noise,
    )
    masked.write_csv(output_dir / "masked_predictions.csv")
    return (masked,)


@app.cell
def _():
    thresholds = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]
    activity_cutoff = 0.6
    expression_cutoff = 0.5
    return activity_cutoff, expression_cutoff, thresholds


@app.cell
def _(
    activity_cutoff,
    expression_cutoff,
    masked,
    mo,
    output_dir,
    select_activity_threshold,
    summarize_thresholds,
    threshold_probabilities,
    thresholds,
):
    probabilities = threshold_probabilities(masked, thresholds)
    threshold_summary = summarize_thresholds(
        probabilities,
        activity_cutoff=activity_cutoff,
        expression_cutoff=expression_cutoff,
    )
    probabilities.write_csv(output_dir / "threshold_probabilities.csv")
    threshold_summary.write_csv(output_dir / "threshold_summary.csv")
    selected_threshold = select_activity_threshold(threshold_summary)
    mo.md(
        "### Selected activity guidance threshold\n\n"
        + (
            f"**{selected_threshold:g} × WT activity**"
            if selected_threshold is not None
            else "No tested threshold meets the selection criterion."
        )
    )
    return (threshold_summary,)


@app.cell(hide_code=True)
def _(display_figure, output_dir, plot_thresholds, threshold_summary):
    display_figure(plot_thresholds(threshold_summary), output_dir / "thresholds.png")


if __name__ == "__main__":
    app.run()

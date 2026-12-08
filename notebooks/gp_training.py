import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import json

    import marimo as mo
    import numpy as np

    from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
    from kinase_design.data import activity_balanced_splits, load_data
    from kinase_design.lockgp import (
        fit_gp_splits,
        predict_gp_splits,
    )
    from kinase_design.plots import (
        display_figure,
        plot_expression_distribution,
        plot_heldout_predictions,
        plot_thresholds,
    )
    from kinase_design.metrics import spearman_correlations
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
        activity_balanced_splits,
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

    By default you can choose one of two different splits to see how the
    heldout performance changes:
    **15 activity-balanced holdouts** (6 high + 14 low activity variants per split) or
    **10-fold CV**.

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
def _(
    DATA_DIR,
    OUTPUTS_DIR,
    json,
    load_data,
    activity_balanced_splits,
    scheme,
):
    config = json.loads((DATA_DIR / "evaluation_config.json").read_text())
    targets = ["activity", "expression"]
    dataset = load_data(singles=False, combis=True, guided=False, targets=targets)
    if scheme.value == "balanced":
        splits = activity_balanced_splits(dataset, activity=dataset.labels[:, 0])
    else:
        splits = dataset.split(n_splits=10)
    positions = [
        position
        for position, residues in enumerate(zip(*dataset.sequences, strict=True))
        if len(set(residues)) > 1
    ]
    maxiter = 2000
    output_dir = OUTPUTS_DIR / "gp_evaluation" / scheme.value
    return (
        config,
        dataset,
        maxiter,
        output_dir,
        positions,
        splits,
        targets,
    )


@app.cell
def _(
    fit_gp_splits,
    maxiter,
    output_dir,
    positions,
    splits,
    targets,
):
    models = fit_gp_splits(
        splits,
        positions,
        targets,
        maxiter=maxiter,
        output_dir=output_dir,
    )
    return (models,)


@app.cell
def _(
    mo,
    models,
    output_dir,
    predict_gp_splits,
    spearman_correlations,
    splits,
    targets,
):
    predictions = predict_gp_splits(models, splits, targets)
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
    Use 11 masking times (including both endpoints) and temperate 0.3 for PMPNN.

    For activity, select the largest tested threshold with a positive **high minus
    low** difference at every masking time.
    For expression, the paper chose 0.5 WT from the separation between prediction clusters.
    We include the same high minus low differences here for completeness, not
    because they were used for threshold selection in the paper.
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
    pmpnn_temperature = 0.3
    batch_size = 32
    device = "cpu"  # Change to "cuda" when available.
    include_observation_noise = False
    return (
        batch_size,
        device,
        include_observation_noise,
        pmpnn_temperature,
        structure_path,
        times,
    )


@app.cell
def _(
    batch_size,
    device,
    include_observation_noise,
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
        splits,
        targets,
        structure_path,
        positions,
        times=times,
        temperature=pmpnn_temperature,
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

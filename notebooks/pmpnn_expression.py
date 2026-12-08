import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import json
    import secrets

    import marimo as mo
    from proteingen.data import ProteinDataset

    from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
    from kinase_design.data import activity_balanced_splits, load_data, save_splits
    from kinase_design.metrics import spearman_correlations
    from kinase_design.plots import display_figure, plot_heldout_predictions
    from kinase_design.pmpnn_sampling import evaluate_expression, load_scores

    return (
        DATA_DIR,
        OUTPUTS_DIR,
        ProteinDataset,
        display_figure,
        evaluate_expression,
        json,
        secrets,
        load_data,
        activity_balanced_splits,
        save_splits,
        mo,
        plot_heldout_predictions,
        load_scores,
        spearman_correlations,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Expression prediction from pMPNN log likelihood

    Fit a straight line and a constant residual variance on each training set;
    evaluate Spearman correlation on held-out sequences. Each run draws fresh
    decoding orders (10 per sequence, temperature 1) and scores all 538 sequences.
    Scores are cached under that run's seed; changing the seed recomputes them.

    `random` draws 15 fresh random 20-sequence holdouts. `balanced` draws 6 high-
    and 14 low-activity variants per holdout. All
    use the loaded 538-sequence dataset and fresh splits on each run. Reuse
    saved assignments for paired GP/pMPNN comparisons. Likelihood scores are
    independent of these splits.
    """)


@app.cell(hide_code=True)
def _(mo):
    scheme = mo.ui.dropdown(
        ["random", "balanced"], value="random", label="Split scheme"
    )
    mo.hstack([scheme])
    return (scheme,)


@app.cell
def _(
    DATA_DIR,
    OUTPUTS_DIR,
    json,
    secrets,
    load_data,
    scheme,
):
    config = json.loads((DATA_DIR / "evaluation_config.json").read_text())
    measurements = load_data(
        singles=False, combis=True, guided=False, targets=["expression"]
    )
    structure = DATA_DIR / "ephb1_structure.cif"
    recompute_likelihoods = False
    n_orders = 10
    score_seed = secrets.randbits(32)
    print(f"pMPNN scoring seed: {score_seed}")
    device = "cpu"
    batch_size = 32
    output_dir = OUTPUTS_DIR / "pmpnn_expression" / scheme.value
    output_dir.mkdir(parents=True, exist_ok=True)
    return (
        batch_size,
        config,
        measurements,
        device,
        n_orders,
        output_dir,
        recompute_likelihoods,
        score_seed,
        structure,
    )


@app.cell
def _(
    OUTPUTS_DIR,
    batch_size,
    config,
    device,
    n_orders,
    output_dir,
    recompute_likelihoods,
    score_seed,
    load_scores,
    measurements,
    structure,
):
    scores = load_scores(
        measurements.sequences,
        structure,
        config["pmpnn_positions"],
        n_orders=n_orders,
        seed=score_seed,
        batch_size=batch_size,
        device=device,
        cache_dir=OUTPUTS_DIR / "pmpnn_likelihoods",
        recompute=recompute_likelihoods,
    )
    scores.write_csv(output_dir / "log_likelihoods.csv")
    return (scores,)


@app.cell
def _(
    ProteinDataset, measurements, scores, load_data, activity_balanced_splits, scheme
):
    dataset = ProteinDataset(
        sequences=measurements.sequences,
        labels=measurements.labels,
        observations=measurements.observations
        | {"log_likelihood": scores["log_likelihood"].to_list()},
    )
    if scheme.value == "balanced":
        activity = load_data(
            singles=False, combis=True, guided=False, targets=["activity"]
        ).labels
        splits = activity_balanced_splits(dataset, activity=activity)
    else:
        splits = dataset.split(n_splits=15, test_size=20, disjoint=False)
    return (splits,)


@app.cell
def _(evaluate_expression, mo, output_dir, save_splits, spearman_correlations, splits):
    predictions, fits = evaluate_expression(splits)
    correlations = spearman_correlations(predictions)
    save_splits(splits, output_dir / "splits.json")
    predictions.write_csv(output_dir / "heldout_predictions.csv")
    fits.write_csv(output_dir / "fits.csv")
    correlations.write_csv(output_dir / "spearman.csv")
    mo.ui.table(correlations)
    return (predictions,)


@app.cell(hide_code=True)
def _(display_figure, output_dir, plot_heldout_predictions, predictions):
    display_figure(
        plot_heldout_predictions(predictions), output_dir / "heldout_predictions.png"
    )


if __name__ == "__main__":
    app.run()

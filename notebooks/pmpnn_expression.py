import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import json

    import marimo as mo
    import polars as pl

    from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
    from kinase_design.data import load_data
    from kinase_design.evaluation import load_splits, spearman_correlations
    from kinase_design.evaluation_plots import plot_heldout_predictions
    from kinase_design.plots import display_figure
    from kinase_design.pmpnn import evaluate_expression, score_sequences

    return (
        DATA_DIR,
        OUTPUTS_DIR,
        display_figure,
        evaluate_expression,
        json,
        load_data,
        load_splits,
        mo,
        pl,
        plot_heldout_predictions,
        score_sequences,
        spearman_correlations,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Expression prediction from pMPNN log likelihood

    Fit a straight line and a constant residual variance on each training set;
    evaluate Spearman correlation on held-out sequences. The default uses the
    **original cached likelihoods** (10 random decoding orders, temperature 1).

    `pmpnn` reproduces the original 15 random holdouts. Select `balanced` or
    `tenfold` for a comparison on exactly the same splits as the GP notebook.
    Recomputing likelihoods is optional and uses ProteinGen teacher-forced decoding.
    """)


@app.cell(hide_code=True)
def _(mo):
    scheme = mo.ui.dropdown(
        ["pmpnn", "balanced", "tenfold"], value="pmpnn", label="Split scheme"
    )
    mo.hstack([scheme])
    return (scheme,)


@app.cell
def _(DATA_DIR, OUTPUTS_DIR, json, load_data, load_splits, scheme):
    config = json.loads((DATA_DIR / "evaluation_config.json").read_text())
    dataset = load_data(
        singles=False, combis=True, guided=False, targets=["expression"]
    )
    splits = load_splits(scheme.value)
    structure = DATA_DIR / "ephb1_structure.cif"
    recompute_likelihoods = False
    n_orders = 10
    score_seed = config["pmpnn_score_seed"]
    device = "cpu"
    batch_size = 32
    output_dir = OUTPUTS_DIR / "pmpnn_expression" / scheme.value
    output_dir.mkdir(parents=True, exist_ok=True)
    return (
        batch_size,
        config,
        dataset,
        device,
        n_orders,
        output_dir,
        recompute_likelihoods,
        score_seed,
        splits,
        structure,
    )


@app.cell
def _(
    DATA_DIR,
    batch_size,
    config,
    device,
    n_orders,
    output_dir,
    pl,
    recompute_likelihoods,
    score_seed,
    score_sequences,
    splits,
    structure,
):
    if recompute_likelihoods:
        scores = score_sequences(
            splits["variant"].to_list(),
            structure,
            config["pmpnn_positions"],
            n_orders=n_orders,
            seed=score_seed,
            batch_size=batch_size,
            device=device,
        )
    else:
        scores = pl.read_csv(DATA_DIR / "pmpnn_log_likelihoods.csv")
    scores.write_csv(output_dir / "log_likelihoods.csv")
    return (scores,)


@app.cell
def _(
    dataset, evaluate_expression, mo, output_dir, scores, spearman_correlations, splits
):
    predictions, fits = evaluate_expression(dataset, splits, scores)
    correlations = spearman_correlations(predictions)
    splits.write_csv(output_dir / "splits.csv")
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

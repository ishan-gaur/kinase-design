import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import json

    import marimo as mo
    import polars as pl

    from kinase_design.constants import OUTPUTS_DIR
    from kinase_design.mutation_tree import (
        fit_mutation_model,
        load_or_fit_tree,
        load_paper_tips,
        mutation_ancestors,
        plot_mutation_tree,
    )
    from kinase_design.plots import display_figure

    return (
        OUTPUTS_DIR, display_figure, fit_mutation_model, json,
        load_or_fit_tree, load_paper_tips, mo, mutation_ancestors,
        pl, plot_mutation_tree,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Activity-associated mutations and the guided-library tree

    The pooled linear ridge model uses the 280 pMPNN, 257 F2S, and 94 guided
    sequences in the paper figure. Each unique sequence contributes once. The
    response is measured specific activity in units of its library's WT assay.
    Full-sequence one-hot features are centered on the WT sequence, and ridge
    strength is selected by leave-one-sequence-out squared error.

    Mutation effects compare a mutant amino acid with WT at the same position.
    Significance uses sequence bootstraps stratified by library and
    Benjamini–Yekutieli correction across all observed substitutions. A test
    needs at least five mutant and five WT carriers and an estimable contrast.

    The saved LG+G4 maximum-likelihood tree reproduces the paper topology.
    The bundled tip table and collaborator-normalized guided activity values
    preserve the figure inputs. Enable refitting to run IQ-TREE 3 on the same
    aligned sequences with seed 42. WT orients the tree for display. A carrier
    least common ancestor locates a clade and does not imply a historical
    mutation origin.
    """)


@app.cell(hide_code=True)
def _(mo):
    bootstrap_replicates = mo.ui.number(
        value=9999, start=99, step=100, label="Bootstrap replicates"
    )
    refit_tree = mo.ui.checkbox(value=False, label="Refit tree with IQ-TREE 3")
    run_analysis = mo.ui.run_button(label="Fit model and draw tree")
    mo.hstack([bootstrap_replicates, refit_tree, run_analysis], gap=2)
    return bootstrap_replicates, refit_tree, run_analysis


@app.cell
def _(
    OUTPUTS_DIR, bootstrap_replicates, fit_mutation_model, json,
    load_paper_tips, mo, run_analysis,
):
    mo.stop(not run_analysis.value, mo.md("Run the analysis when ready."))
    output_dir = OUTPUTS_DIR / "activity_mutation_tree"
    output_dir.mkdir(parents=True, exist_ok=True)
    tips = load_paper_tips()
    mutations, penalty_curve, model_summary = fit_mutation_model(
        tips, bootstrap_replicates=int(bootstrap_replicates.value)
    )
    mutations.write_csv(output_dir / "mutation_effects.csv")
    penalty_curve.write_csv(output_dir / "ridge_penalty_loocv.csv")
    (output_dir / "model_summary.json").write_text(json.dumps(model_summary, indent=2) + "\n")
    return model_summary, mutations, output_dir, tips


@app.cell(hide_code=True)
def _(mo, model_summary):
    mo.md(
        f"**{model_summary['n_sequences']} designs**, "
        f"**{model_summary['n_tested']} tested mutations**, "
        f"**{model_summary['n_significant']} significant mutations** "
        f"(BY q < 0.05). Selected ridge penalty: {model_summary['alpha']:.4g}."
    )


@app.cell(hide_code=True)
def _(mo, mutations, pl):
    significant = mutations.filter(pl.col("significant_by_05"))
    mo.ui.table(significant.select(
        "mutation", "estimate", "bootstrap_se", "by_q", "n_mutant", "n_wt"
    ), selection=None)
    return significant,


@app.cell
def _(load_or_fit_tree, mutation_ancestors, output_dir, refit_tree, significant, tips):
    tree = load_or_fit_tree(tips, output_dir, refit=refit_tree.value)
    ancestors = mutation_ancestors(tree, tips, significant)
    ancestors.write_csv(output_dir / "mutation_ancestors.csv")
    return ancestors, tree


@app.cell(hide_code=True)
def _(ancestors, mo):
    mo.ui.table(ancestors, selection=None)


@app.cell(hide_code=True)
def _(ancestors, display_figure, mo, mutations, output_dir, plot_mutation_tree, tips, tree):
    figure = plot_mutation_tree(tree, tips, mutations, ancestors)
    figure.savefig(output_dir / "tree.pdf")
    mo.vstack([
        display_figure(figure, output_dir / "tree.png"),
        mo.md("""
        Branch lengths are expected substitutions per site. Branch opacity follows
        the highest measured activity among descendant tips. Black tips exceed
        0.2× WT activity. The three aligned strips show library identity, positive
        mutation count (green, up to 4), and negative mutation count (purple, up to 8).
        Lettered nodes mark the carrier least common ancestors in the table above.
        """),
    ])


if __name__ == "__main__":
    app.run()

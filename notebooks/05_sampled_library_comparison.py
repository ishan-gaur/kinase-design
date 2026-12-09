import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import polars as pl

    from kinase_design.constants import DATA_DIR
    from kinase_design.data import load_tables
    from kinase_design.library_comparison import (
        compare_library_sequences,
        run_gp_checkpoints,
        sampling_runs,
        summarize_libraries,
    )
    from kinase_design.plots import display_figure, plot_library_comparison

    return (
        DATA_DIR,
        compare_library_sequences,
        display_figure,
        load_tables,
        mo,
        pl,
        plot_library_comparison,
        run_gp_checkpoints,
        sampling_runs,
        summarize_libraries,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Sampled designs versus the three measured libraries

    Compare selected designs with singles, combis, and guided variants. Each
    distinct sequence counts once per library. The two diversity measures count
    residue differences from WT and between all unordered pairs within a library.
    The pairwise measure requires at least two distinct sequences.

    Expression and activity are posterior means in WT-normalized units from the
    selected run's GPs. The GPs were fitted on combis, so predictions for that
    library are in-sample. Use the sequence table to inspect individual designs.
    """)


@app.cell(hide_code=True)
def _(mo, sampling_runs):
    runs = sampling_runs()
    mo.stop(
        not runs,
        mo.md("Run `scripts/03_sample_guided.py` to generate selected sequences."),
    )
    _preferred = "modal_gpu_dec09/guided_50"
    _default = _preferred if _preferred in runs else next(iter(runs))
    run_picker = mo.ui.dropdown(list(runs), value=_default, label="Sampling run")
    mo.hstack([run_picker])
    return run_picker, runs


@app.cell
def _(DATA_DIR, load_tables, pl, run_gp_checkpoints, run_picker, runs):
    run_dir = runs[run_picker.value]
    checkpoints = run_gp_checkpoints(run_dir)
    batch_size = 32
    output_dir = run_dir / "library_comparison"
    output_dir.mkdir(exist_ok=True)
    wild_type = "".join((DATA_DIR / "wt.fasta").read_text().splitlines()[1:])
    libraries = {
        name: frame["variant"].to_list() for name, frame in load_tables().items()
    }
    libraries["sampled"] = pl.read_csv(run_dir / "sequences.csv")["sequence"].to_list()
    return batch_size, checkpoints, libraries, output_dir, wild_type


@app.cell
def _(
    batch_size, checkpoints, compare_library_sequences, libraries, output_dir, wild_type
):
    comparison = compare_library_sequences(
        libraries, wild_type, checkpoints, batch_size
    )
    comparison.write_csv(output_dir / "predictions.csv")
    return (comparison,)


@app.cell
def _(comparison, mo, output_dir, summarize_libraries):
    summary, pairwise = summarize_libraries(comparison)
    summary.write_csv(output_dir / "summary.csv")
    mo.ui.table(summary, selection=None)
    return (pairwise,)


@app.cell(hide_code=True)
def _(comparison, display_figure, output_dir, pairwise, plot_library_comparison):
    display_figure(
        plot_library_comparison(comparison, pairwise), output_dir / "comparison.png"
    )


@app.cell(hide_code=True)
def _(comparison, mo, pl):
    _table = comparison.sort(
        pl.col("library") != "sampled",
        "library",
        "predicted_activity",
        descending=[False, False, True],
    )
    mo.vstack(
        [mo.md("## Sequence-level predictions"), mo.ui.table(_table, selection=None)]
    )


if __name__ == "__main__":
    app.run()

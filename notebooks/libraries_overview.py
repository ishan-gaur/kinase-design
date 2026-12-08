import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import marimo as mo

    from kinase_design.constants import DATA_DIR
    from kinase_design.data import load_tables
    from kinase_design.plots import (
        plot_activity_vs_expression,
        plot_mutational_distance_vs_activity,
        plot_within_library_pairwise_hamming,
    )

    def display_figure(figure):
        output = mo.as_html(figure)
        plt.close(figure)
        return output

    return (
        DATA_DIR, display_figure, load_tables, mo,
        plot_activity_vs_expression, plot_mutational_distance_vs_activity,
        plot_within_library_pairwise_hamming,
    )


@app.cell
def _(mo):
    mo.md(
        "# Activity, expression, and sequence diversity\n\n"
        "Each library is normalized against its own wild-type measurements. "
        "Negative rates are clipped to zero before replicate means are taken. "
        "Hamming distances use the full 295-residue sequence; the flanking "
        "residues are fixed, so this equals the distance in the designed region."
    )
    return


@app.cell
def _(DATA_DIR, load_tables):
    libraries = load_tables()
    wild_type = "".join(
        line.strip()
        for line in (DATA_DIR / "wt.fasta").read_text().splitlines()
        if not line.startswith(">")
    )
    return libraries, wild_type


@app.cell
def _(display_figure, libraries, plot_activity_vs_expression):
    display_figure(plot_activity_vs_expression(libraries))
    return


@app.cell
def _(display_figure, libraries, plot_mutational_distance_vs_activity, wild_type):
    display_figure(plot_mutational_distance_vs_activity(libraries, wild_type))
    return


@app.cell
def _(display_figure, libraries, plot_within_library_pairwise_hamming):
    display_figure(plot_within_library_pairwise_hamming(libraries))
    return


if __name__ == "__main__":
    app.run()

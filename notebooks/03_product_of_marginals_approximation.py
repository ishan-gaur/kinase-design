import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    from kinase_design.constants import DATA_DIR, OUTPUTS_DIR
    from kinase_design.plots import (
        display_figure,
        plot_approximation_errors,
        plot_marginal_distances,
    )
    from kinase_design.metrics import approximation_errors, marginal_distances
    from kinase_design.pmpnn_sampling import (
        compute_marginals_and_sample_joint_completions,
        evaluate_samples,
        load_samples,
    )

    return (
        DATA_DIR,
        OUTPUTS_DIR,
        approximation_errors,
        compute_marginals_and_sample_joint_completions,
        display_figure,
        evaluate_samples,
        load_samples,
        marginal_distances,
        mo,
        plot_approximation_errors,
        plot_marginal_distances,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Testing the product-of-marginals approximation

    We have 50 unconditional samples from PMPNN that we mask at 20/40/60/80/100%
    based on the actual decoding order for that sample. Then we sample 100 new completions
    using that same order. Then, we can look at the TV distance per position (since our
    predictor is linear) and soft-input prediction error to check if the true marginal
    at each position is sufficiently different from that predicted by PMPNN on the partially
    masked sequence.

    Set `regenerate_samples = True` to sample new sequences. Regeneration draws
    fresh orders independently for each parent; its 100 completions share the
    remaining order. Sampling requires running pMPNN.
    """)


@app.cell
def _(OUTPUTS_DIR):
    regenerate_samples = False
    batch_size = 128
    output_dir = OUTPUTS_DIR / "mask_free"
    output_dir.mkdir(parents=True, exist_ok=True)
    return batch_size, output_dir, regenerate_samples


@app.cell
def _(
    DATA_DIR,
    batch_size,
    compute_marginals_and_sample_joint_completions,
    load_samples,
    output_dir,
    regenerate_samples,
):
    if regenerate_samples:
        import json

        _config = json.loads((DATA_DIR / "evaluation_config.json").read_text())
        _wild_type = "".join((DATA_DIR / "wt.fasta").read_text().splitlines()[1:])
        samples = compute_marginals_and_sample_joint_completions(
            _wild_type,
            DATA_DIR / "ephb1_structure.cif",
            _config["gp_positions"],
            n_parents=50,
            n_completions=100,
            percentages=[20, 40, 60, 80, 100],
            temperature=0.3,
            batch_size=batch_size,
            device="cpu",
            output_path=output_dir / "new_samples.npz",
        )
    else:
        samples = load_samples(DATA_DIR / "cache" / "mask_free_samples.npz")
    return (samples,)


@app.cell
def _(marginal_distances, output_dir, samples):
    distances = marginal_distances(samples, n_completions=samples["completions"].shape[2])
    distances.write_csv(output_dir / "marginal_distances.csv")
    return (distances,)


@app.cell(hide_code=True)
def _(display_figure, distances, output_dir, plot_marginal_distances):
    display_figure(
        plot_marginal_distances(distances), output_dir / "marginal_distances.png"
    )


@app.cell
async def _(OUTPUTS_DIR):
    import asyncio
    import sys

    from proteingen.modeling import LOCKGP

    from kinase_design.constants import PROJECT_DIR

    _model_dir = OUTPUTS_DIR / "lock_gp"
    _targets = ("activity", "expression")
    if not all(
        (_model_dir / target / filename).is_file()
        for target in _targets
        for filename in ("config.json", "model.pt")
    ):
        _script = PROJECT_DIR / "scripts" / "01_train_lock_gp.py"
        _training = await asyncio.create_subprocess_exec(sys.executable, str(_script))
        if await _training.wait() != 0:
            raise RuntimeError(f"GP training failed. See the output from {_script}.")
    models = {
        target: LOCKGP.from_checkpoint(_model_dir / target) for target in _targets
    }
    return (models,)


@app.cell
def _(batch_size, evaluate_samples, models, output_dir, samples):
    expectations = evaluate_samples(samples, models, batch_size=batch_size)
    expectations.write_csv(output_dir / "predictions.csv")
    return (expectations,)


@app.cell
def _(approximation_errors, expectations, mo, output_dir):
    errors = approximation_errors(expectations, n_bootstrap=5000)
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

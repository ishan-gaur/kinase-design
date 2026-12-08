import numpy as np
import polars as pl
import torch
from proteingen.data import ProteinDataset

from kinase_design.constants import DATA_DIR
from kinase_design.evaluation import (
    fit_gp_splits,
    load_gp_splits,
    predict_gp_splits,
)
from kinase_design.mask_free import evaluate_samples, load_samples, marginal_distances


def test_cache_preserves_unmasked_residues():
    samples = load_samples(DATA_DIR / "cache/mask_free_samples.npz")
    alphabet = samples["alphabet"].tolist()
    parents = np.array(
        [
            [alphabet.index(s[p]) for p in samples["positions"]]
            for s in samples["sequences"]
        ]
    )
    for level, masks in enumerate(samples["masks"]):
        actual = samples["completions"][level].transpose(1, 0, 2)
        assert (actual[:, ~masks] == parents[~masks]).all()
    tv = marginal_distances(samples, 100)
    assert len(tv) == int(samples["masks"].sum())
    assert tv["tv"].is_between(0, 1).all()


def test_gp_holdout_checkpoint_and_soft_endpoint(tmp_path):
    dataset = ProteinDataset(
        sequences=["AA", "AC", "AD", "AE"],
        labels=torch.tensor([[0.0, 1.0], [1.0, 2.0], [2.0, 4.0], [3.0, 8.0]]),
    )
    splits = pl.DataFrame(
        {"variant": dataset.sequences, "split_0": [False, False, False, True]}
    )
    models = fit_gp_splits(
        dataset,
        splits,
        [1],
        ["activity", "expression"],
        maxiter=2,
        seed=7,
        output_dir=tmp_path,
    )
    loaded = load_gp_splits(tmp_path, splits, ["activity", "expression"])
    expected = predict_gp_splits(models, dataset, splits, ["activity", "expression"])
    actual = predict_gp_splits(loaded, dataset, splits, ["activity", "expression"])
    assert actual["variant"].to_list() == ["AE", "AE"]
    np.testing.assert_allclose(actual["predicted"], expected["predicted"])
    for model in loaded["split_0"].values():
        assert len(model.gp.train_targets) == 3
    # Degenerate marginals and identical completions must yield the hard prediction.
    samples = {
        "sequences": np.array(["AE"]),
        "positions": np.array([1]),
        "alphabet": np.array(list("AE")),
        "percentages": np.array([100]),
        "probabilities": np.array([[[[0.0, 1.0]]]]),
        "completions": np.ones((1, 1, 2, 1), dtype=np.uint8),
    }
    estimates = evaluate_samples(samples, loaded, batch_size=2)
    np.testing.assert_allclose(estimates["completion_mean"], actual["predicted"])
    np.testing.assert_allclose(estimates["pmpnn_soft"], actual["predicted"])
    np.testing.assert_allclose(estimates["empirical_soft"], actual["predicted"])

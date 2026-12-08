import numpy as np
import polars as pl
import pytest
import torch
from proteingen.data import ProteinDataset

from kinase_design.data import load_data
from kinase_design.evaluation import (
    align_dataset,
    fit_gp_splits,
    load_gp_splits,
    load_splits,
    predict_gp_splits,
)
from kinase_design.thresholds import threshold_probabilities


@pytest.mark.parametrize(
    "scheme,total,unique",
    [
        ("balanced", 300, 199),
        ("tenfold", 505, 505),
        ("pmpnn", 300, 219),
    ],
)
def test_saved_splits(scheme, total, unique):
    splits = load_splits(scheme)
    flags = splits.drop("variant").to_numpy()
    assert flags.sum() == total
    assert flags.any(axis=1).sum() == unique
    if scheme == "tenfold":
        assert (flags.sum(axis=1) == 1).all()
    dataset = load_data(singles=False, combis=True, guided=False)
    reversed_data = ProteinDataset(
        sequences=dataset.sequences[::-1], labels=dataset.labels.flip(0)
    )
    sequences = splits["variant"].to_list()
    torch.testing.assert_close(
        align_dataset(dataset, sequences).labels,
        align_dataset(reversed_data, sequences).labels,
    )


def test_threshold_averages_component_probabilities():
    from scipy.special import ndtr

    predictions = pl.DataFrame(
        {
            "variant": ["AA", "AA"],
            "target": ["activity", "activity"],
            "time": [0.0, 0.0],
            "observed": [1.0, 1.0],
            "predicted": [0.0, 2.0],
            "variance": [1.0, 0.01],
        }
    )
    result = threshold_probabilities(predictions, [0.5])
    assert result["probability"][0] == pytest.approx((ndtr(-0.5) + ndtr(15.0)) / 2)


def test_gp_holdout_checkpoint(tmp_path):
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


def test_activity_threshold_uses_group_separation():
    from kinase_design.thresholds import select_activity_threshold

    summary = pl.DataFrame(
        {
            "target": ["activity"] * 8,
            "threshold": [0.5] * 4 + [0.6] * 4,
            "time": [0.0, 0.0, 1.0, 1.0] * 2,
            "group": ["high", "low"] * 4,
            "probability": [0.02, 0.01, 0.2, 0.1, 0.002, 0.003, 0.02, 0.01],
        }
    )
    assert select_activity_threshold(summary) == 0.5
    assert select_activity_threshold(summary.filter(pl.col("threshold") == 0.6)) is None

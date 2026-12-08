import json
from contextlib import nullcontext

import numpy as np
import polars as pl
import pytest
import torch
from proteingen.data import ProteinDataset

from kinase_design.lockgp import (
    fit_gp_splits,
    load_gp_splits,
    predict_gp_splits,
)
from kinase_design.thresholds import threshold_probabilities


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


def test_gp_holdout_checkpoint(tmp_path, monkeypatch):
    dataset = ProteinDataset(
        sequences=["AA", "AC", "AD", "AE", "AF"],
        labels=torch.tensor(
            [[0.0, 1.0], [1.0, 2.0], [2.0, 4.0], [999.0, 999.0], [3.0, 8.0]]
        ),
    )
    splits = [(dataset.select([2, 0, 1]), dataset.select([3]), dataset.select([4]))]
    models = fit_gp_splits(
        splits,
        [1],
        ["activity", "expression"],
        maxiter=2,
        seed=7,
        output_dir=tmp_path,
    )
    (tmp_path / "split_99").mkdir()  # Stale model directories are not ensemble members.
    loaded = load_gp_splits(tmp_path, ["activity", "expression"])
    expected = predict_gp_splits(models, splits, ["activity", "expression"])
    actual = predict_gp_splits(loaded, splits, ["activity", "expression"])
    assert actual["variant"].to_list() == ["AF", "AF"]
    np.testing.assert_allclose(actual["predicted"], expected["predicted"])
    for model in loaded["split_0"].values():
        assert len(model.gp.train_targets) == 3

    manifest = json.loads((tmp_path / "splits.json").read_text())
    assert manifest["split_0"]["val"] == ["AE"]
    assert list(loaded) == ["split_0"]

    # Full unmasking must agree with direct held-out evaluation.
    from proteingen.modeling import MPNNTokenizer

    from kinase_design import thresholds

    class Marginals(torch.nn.Module):
        tokenizer = MPNNTokenizer(include_mask_token=True)

        def conditioned_on(self, condition):
            return nullcontext()

        def with_temp(self, temperature):
            return nullcontext()

        def get_log_probs(self, tokens):
            return torch.zeros(*tokens.shape, self.tokenizer.vocab_size)

    monkeypatch.setattr(thresholds, "ProteinMPNN", lambda _: Marginals())
    monkeypatch.setattr(thresholds, "load_pdb", lambda _: None)
    masked = thresholds.masked_predictions(
        models,
        splits,
        ["activity", "expression"],
        tmp_path / "unused.cif",
        [1],
        times=[0.0, 1.0],
        temperature=1.0,
        seed=7,
        batch_size=1,
        device="cpu",
        include_observation_noise=True,
    )
    assert masked["variant"].unique().to_list() == ["AF"]
    endpoint = masked.filter(pl.col("time") == 1.0)
    np.testing.assert_allclose(endpoint["predicted"], expected["predicted"])
    np.testing.assert_allclose(endpoint["variance"], expected["variance"])
    np.testing.assert_allclose(endpoint["observed"], expected["observed"])

    # Existing checkpoints with a CSV manifest remain loadable.
    (tmp_path / "splits.json").unlink()
    pl.DataFrame({"variant": ["AF"], "split_0": [True]}).write_csv(
        tmp_path / "splits.csv"
    )
    legacy = load_gp_splits(tmp_path, ["activity", "expression"])
    actual = predict_gp_splits(legacy, splits, ["activity", "expression"])
    np.testing.assert_allclose(actual["predicted"], expected["predicted"])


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

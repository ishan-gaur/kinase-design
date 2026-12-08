import numpy as np
import pytest
import torch
from proteingen.data import ProteinDataset

from kinase_design.pmpnn_sampling import evaluate_expression


def test_expression_fit_ignores_validation_and_heldout_labels():
    dataset = ProteinDataset(
        sequences=["AA", "AC", "AD", "AE", "AF"],
        labels=torch.tensor([1.0, 3.0, 5.0, 999.0, -999.0]),
        observations={"log_likelihood": [0.0, 1.0, 2.0, 1000.0, 3.0]},
    )
    splits = [(dataset.select([2, 0, 1]), dataset.select([3]), dataset.select([4]))]
    predictions, fits = evaluate_expression(splits)
    assert predictions["variant"].to_list() == ["AF"]
    assert predictions["observed"][0] == -999.0
    assert predictions["predicted"][0] == pytest.approx(7.0)
    assert fits["slope"][0] == pytest.approx(2.0)
    assert fits["variance"][0] == pytest.approx(0.0)
    assert fits["n_train"][0] == 3


def test_expression_fit_consumes_native_random_splits():
    dataset = ProteinDataset(
        sequences=[f"sequence_{i}" for i in range(8)],
        labels=1.0 + 2.0 * torch.arange(8),
        observations={"log_likelihood": list(range(8))},
    )
    splits = dataset.split(n_splits=2, val_size=2, test_size=2, seed=19)
    predictions, fits = evaluate_expression(splits)
    np.testing.assert_allclose(predictions["predicted"], predictions["observed"])
    assert fits["n_train"].to_list() == [4, 4]

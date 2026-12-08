import polars as pl
import pytest
import torch
from proteingen.data import ProteinDataset

from kinase_design.pmpnn import evaluate_expression


def test_expression_fit_ignores_heldout_labels():
    dataset = ProteinDataset(
        sequences=["AA", "AC", "AD", "AE"], labels=torch.tensor([1.0, 3.0, 5.0, 999.0])
    )
    splits = pl.DataFrame(
        {"variant": dataset.sequences, "split_0": [False, False, False, True]}
    )
    scores = pl.DataFrame(
        {"variant": dataset.sequences, "log_likelihood": [0.0, 1.0, 2.0, 3.0]}
    )
    predictions, fits = evaluate_expression(dataset, splits, scores)
    assert predictions["predicted"][0] == pytest.approx(7.0)
    assert fits["slope"][0] == pytest.approx(2.0)
    assert fits["variance"][0] == pytest.approx(0.0)

"""Paper-specific balancing and recording native dataset partitions."""

import json

import pytest
import torch
from proteingen.data import ProteinDataset

from kinase_design.data import activity_balanced_splits, save_splits


@pytest.fixture
def dataset():
    return ProteinDataset(
        sequences=[f"sequence_{i}" for i in range(103)],
        labels=torch.linspace(0, 1, 103),
        observations={"index": list(range(103))},
    )


def test_fresh_and_repeatable_balanced_splits(dataset):
    first = activity_balanced_splits(dataset, activity=dataset.labels, seed=19)
    repeated = activity_balanced_splits(dataset, activity=dataset.labels, seed=19)
    changed = activity_balanced_splits(dataset, activity=dataset.labels, seed=20)
    assert [test.sequences for _, _, test in first] == [
        test.sequences for _, _, test in repeated
    ]
    assert [test.sequences for _, _, test in first] != [
        test.sequences for _, _, test in changed
    ]
    fresh = [
        activity_balanced_splits(dataset, activity=dataset.labels) for _ in range(2)
    ]
    assert [test.sequences for _, _, test in fresh[0]] != [
        test.sequences for _, _, test in fresh[1]
    ]
    assert len(first) == 15
    for train, val, test in first:
        assert len(train) == 83 and len(test) == 20 and val is None
        assert (test.labels > 0.6).sum() == 6
        assert (test.labels <= 0.6).sum() == 14
        assert set(train.sequences).isdisjoint(test.sequences)
        torch.testing.assert_close(
            test.labels, dataset.labels[test.observations["index"]]
        )


@pytest.mark.parametrize("val_size", [0, 0.1])
def test_saved_membership_preserves_all_partitions(dataset, tmp_path, val_size):
    splits = dataset.split(n_splits=10, val_size=val_size, seed=19)
    path = tmp_path / "splits.json"
    save_splits(splits, path)
    membership = json.loads(path.read_text())
    for i, (train, val, test) in enumerate(splits):
        assert membership[f"split_{i}"] == {
            "train": train.sequences,
            "val": None if val is None else val.sequences,
            "test": test.sequences,
        }


def test_balancing_requires_finite_activity_and_keeps_cutoff_in_low_group(dataset):
    with pytest.raises(ValueError, match="activity"):
        activity_balanced_splits(dataset, activity=torch.full((103,), float("nan")))
    values = torch.full((103,), 0.6, dtype=torch.float64)
    values[:6] = 0.7
    splits = activity_balanced_splits(dataset, activity=values, seed=1)
    for _, _, test in splits:
        assert set(dataset.sequences[:6]).issubset(test.sequences)

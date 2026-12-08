"""Missing scores are computed once; changed settings never reuse stale scores."""

import hashlib
import json

import polars as pl

from kinase_design import pmpnn_sampling


def test_cache_misses_and_scoring_settings(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    structure = data_dir / "ephb1_structure.cif"
    structure.write_text("fake structure")
    (data_dir / "evaluation_config.json").write_text(
        json.dumps(
            {
                "pmpnn_positions": [0, 1],
                "pmpnn_score_orders": 10,
                "pmpnn_score_seed": 12,
                "sources": {
                    "data/af3_outputs/ephb1_wt_only_7kpm_template.cif": hashlib.sha256(
                        structure.read_bytes()
                    ).hexdigest()
                },
            }
        )
    )
    pl.DataFrame({"variant": ["AA"], "log_likelihood": [-1.0]}).write_csv(
        data_dir / "pmpnn_log_likelihoods.csv"
    )
    monkeypatch.setattr(pmpnn_sampling, "DATA_DIR", data_dir)
    calls = []

    def score(sequences, *args, **kwargs):
        calls.append(sequences)
        return pl.DataFrame(
            {"variant": sequences, "log_likelihood": [-2.0] * len(sequences)}
        )

    monkeypatch.setattr(pmpnn_sampling, "score_sequences", score)
    kwargs = {
        "n_orders": 10,
        "seed": 12,
        "batch_size": 4,
        "device": "cpu",
        "cache_dir": tmp_path / "cache",
    }
    result = pmpnn_sampling.load_scores(["AC", "AA", "AC"], structure, [0, 1], **kwargs)
    assert calls == [["AC"]]
    assert result["variant"].to_list() == ["AC", "AA", "AC"]
    assert result["log_likelihood"].to_list() == [-2.0, -1.0, -2.0]
    pmpnn_sampling.load_scores(["AA", "AC"], structure, [0, 1], **kwargs)
    assert calls == [["AC"]]
    for changed in ({"seed": 13}, {"n_orders": 2}):
        pmpnn_sampling.load_scores(["AA", "AC"], structure, [0, 1], **(kwargs | changed))
        assert calls[-1] == ["AA", "AC"]
    pmpnn_sampling.load_scores(["AA", "AC"], structure, [1], **kwargs)
    assert calls[-1] == ["AA", "AC"]
    structure.write_text("another structure")
    pmpnn_sampling.load_scores(["AA", "AC"], structure, [0, 1], **kwargs)
    assert calls[-1] == ["AA", "AC"]

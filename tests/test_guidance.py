"""Check the joint event and cross-tokenizer mask-free inputs."""

from contextlib import contextmanager

import pytest
import torch
from proteingen.data import ProteinDataset
from proteingen.modeling import LOCKGP, IndependentTargets, MarginalImputationPredictor, LOCKGPTokenizer, MPNNTokenizer, SimplexValuedPredictiveModel

from kinase_design.pmpnn_expression import (
    PMPNNExpression,
    fit_expression_regression,
)


class Marginals(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = MPNNTokenizer(include_mask_token=True)
        # Use a different output column order to exercise the generator boundary.
        self.output_token_to_column = {
            token: self.tokenizer.vocab_size - 1 - column
            for token, column in self.tokenizer.vocab.items()
        }
        self.n_marginal_calls = 0
        self.temp = 0.3

    @contextmanager
    def with_temp(self, value):
        old = self.temp
        self.temp = value
        try:
            yield self
        finally:
            self.temp = old

    def get_log_probs(self, tokens):
        assert self.temp == 1.0
        self.n_marginal_calls += 1
        probabilities = torch.zeros(*tokens.shape, self.tokenizer.vocab_size)
        probabilities[..., self.output_token_to_column["A"]] = 0.7
        probabilities[..., self.output_token_to_column["R"]] = 0.3
        return probabilities.log()


class Gaussian(SimplexValuedPredictiveModel):
    format_raw_to_logits = LOCKGP.format_raw_to_logits

    def __init__(self, mean):
        super().__init__(LOCKGPTokenizer())
        self.mean = mean

    def forward(self, ohe):
        self.inputs = ohe
        return torch.full((len(ohe),), self.mean, dtype=torch.float64), torch.full(
            (len(ohe),), 1.0, dtype=torch.float64
        ).log()


def test_masked_joint_probability_and_threshold_context():
    generator = Marginals()
    models = {
        "activity": Gaussian(1.0),
        "expression": Gaussian(-1.0),
    }
    activity_expression_scorer = MarginalImputationPredictor(
        generator, IndependentTargets(models), marginal_temperature=1.0
    )
    tokens = torch.tensor(
        [[generator.tokenizer.vocab["W"], generator.tokenizer.mask_token_id]]
    )
    with torch.no_grad(), activity_expression_scorer.with_target({"activity": 0.0, "expression": 0.0}):
        probability = activity_expression_scorer.get_log_probs(tokens).exp()
        assert generator.n_marginal_calls == 1
        expected = torch.special.ndtr(
            torch.tensor(1.0, dtype=torch.float64)
        ) * torch.special.ndtr(torch.tensor(-1.0, dtype=torch.float64))
        torch.testing.assert_close(probability, expected.expand(1))
        with activity_expression_scorer.with_target({"activity": 0.0}):
            torch.testing.assert_close(
                activity_expression_scorer.get_log_probs(tokens).exp(),
                torch.special.ndtr(torch.tensor([1.0], dtype=torch.float64)),
            )
        assert activity_expression_scorer.target == {"activity": 0.0, "expression": 0.0}
    assert activity_expression_scorer.target is None and generator.temp == 0.3
    model = models["activity"]
    expected_ohe = torch.zeros(1, 2, model.tokenizer.vocab_size)
    expected_ohe[0, 0, model.tokenizer.vocab["W"]] = 1.0
    expected_ohe[0, 1, model.tokenizer.vocab["A"]] = 0.7
    expected_ohe[0, 1, model.tokenizer.vocab["R"]] = 0.3
    torch.testing.assert_close(model.inputs, expected_ohe)


def test_expression_calibration_uses_dataset_observations():
    dataset = ProteinDataset(
        ["AA", "AC", "AD"],
        labels=torch.tensor([1.0, 3.0, 5.0]),
        observations={"log_likelihood": [0.0, 1.0, 2.0]},
    ).select([2, 0, 1])
    coefficients, variance = fit_expression_regression(
        dataset.observations["log_likelihood"], dataset.labels
    )
    model = PMPNNExpression(Marginals(), coefficients, variance, [[0, 1]], batch_size=3)
    torch.testing.assert_close(
        model.coefficients, torch.tensor([1.0, 2.0], dtype=torch.float64)
    )
    assert model.variance.item() == 1e-12


def test_expression_scores_are_stable_across_batches(monkeypatch):
    from kinase_design import pmpnn_expression

    def trajectory(sequences, model, orders, batch_size):
        assert model.temp == 1.0
        return {
            "decoded_position_log_probs": [
                -(order.float() + 1) * torch.arange(1, len(order) + 1)
                for order in orders
            ]
        }

    monkeypatch.setattr(pmpnn_expression, "compute_decoding_log_prob_trajectory", trajectory)
    generator = Marginals()
    model = PMPNNExpression(generator, [1.0, 2.0], 0.1, [[1, 0, 2], [2, 1, 0]], batch_size=2)
    tokens = generator.tokenizer(["AAA", "ACD", "AAA"], return_tensors="pt")[
        "input_ids"
    ]
    ohe = torch.nn.functional.one_hot(tokens, generator.tokenizer.vocab_size).float()
    rng_state = torch.random.get_rng_state()
    together, _ = model(tokens)
    torch.testing.assert_close(model(ohe), model(tokens))
    alone, _ = model(ohe[1:2])
    torch.testing.assert_close(together[1:2], alone)
    torch.testing.assert_close(together[0], together[2])
    assert torch.equal(rng_state, torch.random.get_rng_state())
    assert generator.temp == 0.3

    activity_model = Gaussian(1.0)
    joint = IndependentTargets({"expression": model, "activity": activity_model})
    with (
        model.with_target(-6.0),
        activity_model.with_target(0.0),
        joint.with_target({"expression": -6.0, "activity": 0.0}),
    ):
        activity_tokens = activity_model.tokenizer(
            ["AAA", "ACD", "AAA"], return_tensors="pt"
        )["input_ids"]
        expected = model.get_log_probs(tokens) + activity_model.get_log_probs(
            activity_tokens
        )
        torch.testing.assert_close(joint.get_log_probs(tokens), expected)

    masked = tokens.clone()
    masked[:, 0] = generator.tokenizer.mask_token_id
    for inputs in (masked, model.tokens_to_ohe(masked)):
        with pytest.raises(ValueError, match="completed sequences"):
            model(inputs)
    for inputs in (ohe * 0.5, torch.zeros_like(ohe), torch.ones_like(ohe)):
        with pytest.raises(ValueError, match="hard one-hot rows"):
            model(inputs)

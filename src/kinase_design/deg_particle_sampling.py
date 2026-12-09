"""GP-guided prefixes followed by Bayesian selection of pMPNN completions."""

import json
from pathlib import Path

import polars as pl
import torch
from proteingen.eval import compute_decoding_log_prob_trajectory
from proteingen.modeling import (
    DEG,
    PredictiveModel,
    ProteinMPNN,
    gaussian_binary_logits,
)
from proteingen.sampling import any_order_ancestral_step, sample, sample_particles
from proteingen.sampling.sampling import tensor_to_string


def fit_expression_regression(log_likelihoods, expression_levels):
    features = torch.as_tensor(log_likelihoods, dtype=torch.float64)
    design = torch.stack([torch.ones_like(features), features], dim=-1)
    labels = expression_levels.double().reshape(-1)
    coefficients = torch.linalg.lstsq(design, labels).solution
    variance = (labels - design @ coefficients).square().mean().clamp_min(1e-12)
    return coefficients.tolist(), variance.item()


class PMPNNExpression(PredictiveModel):
    """Gaussian OLS expression model using mean teacher-forced pMPNN log likelihood.

    Load coefficients, residual variance and fixed decoding orders from training.
    Score completed sequences at temperature 1.
    S: sequences, P: positions, O: orders, C: two regression coefficients.
    """

    def __init__(
        self,
        generator: ProteinMPNN,
        coefficients: list[float],
        variance: float,
        decoding_orders: list[list[int]],
        *,
        batch_size: int,
    ):
        super().__init__(generator.tokenizer)
        self.generator = generator
        self.orders = [torch.tensor(order) for order in decoding_orders]
        self.batch_size = batch_size
        self.register_buffer("coefficients", torch.tensor(coefficients, dtype=torch.float64))
        self.register_buffer("variance", torch.tensor(variance, dtype=torch.float64))

    @classmethod
    def from_checkpoint(cls, path: Path, generator: ProteinMPNN, *, batch_size: int):
        checkpoint = json.loads(path.read_text())
        return cls(
            generator,
            checkpoint["coefficients"],
            checkpoint["variance"],
            checkpoint["decoding_orders"],
            batch_size=batch_size,
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate completed sequences given native token IDs or hard one-hot rows."""
        if inputs.ndim == 2 and inputs.dtype == torch.long:
            tokens = inputs  # [S, P] native pMPNN token IDs
            if ((tokens < 0) | (tokens >= self.tokenizer.vocab_size)).any():
                raise ValueError("Expression token IDs must be in the tokenizer vocabulary")
        elif inputs.ndim == 3 and inputs.size(-1) == self.tokenizer.vocab_size:
            if not ((inputs == 0) | (inputs == 1)).all() or not (inputs.sum(-1) == 1).all():
                raise ValueError("Expression likelihood requires hard one-hot rows")
            tokens = inputs.long().argmax(-1)  # [S, P] token selected at each position
        else:
            raise ValueError("Expected native token IDs [S, P] or hard one-hot rows [S, P, T]")
        if (tokens == self.tokenizer.mask_token_id).any():
            raise ValueError("Expression likelihood requires completed sequences")
        sequences = tensor_to_string(tokens, self.tokenizer)
        order_scores = []
        with self.generator.with_temp(1.0):
            for order in self.orders:
                trajectory = compute_decoding_log_prob_trajectory(
                    sequences, self.generator, [order] * len(sequences), self.batch_size
                )
                order_scores.append(
                    torch.stack(
                        [
                            values.mean()
                            for values in trajectory["decoded_position_log_probs"]
                        ]
                    )
                )
        likelihood = (
            torch.stack(order_scores).mean(0).to(self.coefficients)
        )  # [S] - mean log likelihood per designed residue
        mean = (
            self.coefficients[0] + self.coefficients[1] * likelihood
        )  # [S] - predicted WT expression
        return mean, self.variance.log().expand_as(mean)

    def format_raw_to_logits(
        self,
        raw_output: tuple[torch.Tensor, torch.Tensor],
        seq_SPT: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return gaussian_binary_logits(*raw_output, self.target)


@torch.no_grad()
def sample_deg_then_particles(
    generator: ProteinMPNN,
    activity_expression_scorer: PredictiveModel,
    expression: PMPNNExpression,
    wild_type: str,
    positions: list[int],
    *,
    n_sequences: int,
    n_particles: int,
    remaining_positions: int,
    batch_size: int,
) -> pl.DataFrame:
    """DEG prefix, then independent completions and one weighted draw per prefix.

    Condition the generator on structure and set temperatures/targets before
    calling. Prefixes are held fixed during particle selection: this is a
    conditional approximation, not exact posterior sampling over full sequences.
    Returns all particles and their selection flags for inspection.
    B: prefixes, S: flattened particles, P: sequence positions.
    """
    if not 0 < remaining_positions <= len(positions):
        raise ValueError("remaining_positions must be between 1 and the design length")
    if n_sequences < 1 or batch_size < 1:
        raise ValueError("n_sequences and batch_size must be positive")

    def propose(partial: torch.Tensor) -> torch.Tensor:
        sequences = sample(generator, partial, live_preview=False)["sequences"]
        return generator.tokenizer(sequences, return_tensors="pt")["input_ids"].to(
            partial.device
        )

    def log_likelihood(completed: torch.Tensor) -> torch.Tensor:
        with activity_expression_scorer.with_target({"activity": activity_expression_scorer.target["activity"]}):
            activity = activity_expression_scorer.get_log_probs(
                completed
            )  # [S] - activity event log likelihood
        return activity + expression.get_log_probs(completed)

    deg_prefix_model = DEG(generator, activity_expression_scorer)
    frames = []
    for start in range(0, n_sequences, batch_size):
        count = min(batch_size, n_sequences - start)
        tokens = generator.tokenizer([wild_type] * count, return_tensors="pt")[
            "input_ids"
        ].to(generator.device)  # [B, P] - fixed WT context
        tokens[:, positions] = generator.tokenizer.mask_token_id
        for step in range(len(positions) - remaining_positions):
            any_order_ancestral_step(
                deg_prefix_model,
                tokens,
                n_parallel=1,
                mask_token_id=generator.tokenizer.mask_token_id,
            )
            print(
                f"Prefixes {start + 1}–{start + count}: DEG {step + 1}/{len(positions) - remaining_positions}",
                flush=True,
            )

        result = sample_particles(
            propose, log_likelihood, tokens, n_particles=n_particles
        )
        sequences = tensor_to_string(
            result["particles"].flatten(0, 1), generator.tokenizer
        )
        frames.append(
            pl.DataFrame(
                {
                    "prefix": [
                        start + i for i in range(count) for _ in range(n_particles)
                    ],
                    "particle": list(range(n_particles)) * count,
                    "sequence": sequences,
                    "log_weight": result["log_weights"].flatten().cpu().tolist(),
                    "selected": [
                        j == index
                        for index in result["indices"].tolist()
                        for j in range(n_particles)
                    ],
                }
            )
        )
        print(f"Selected {start + count}/{n_sequences} sequences", flush=True)
    return pl.concat(frames)

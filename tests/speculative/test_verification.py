from __future__ import annotations

import math

import pytest
import torch


def _logits_for_argmax(token_ids: list[int], vocab_size: int) -> torch.Tensor:
    logits = torch.full((1, len(token_ids), vocab_size), -10.0)
    for position, token_id in enumerate(token_ids):
        logits[0, position, token_id] = 10.0
    return logits


def test_greedy_all_accept_returns_prefix_and_bonus_replacement():
    from freetoken.speculative.verification import greedy_verify

    drafts = torch.tensor([[1, 2, 3]])
    result = greedy_verify(drafts, _logits_for_argmax([1, 2, 3, 4], 6))

    assert result.accepted_lengths.tolist() == [3]
    assert result.accepted_token_ids.tolist() == [[1, 2, 3]]
    assert result.replacement_token_ids.tolist() == [4]
    assert result.has_replacement.tolist() == [True]


def test_greedy_stops_at_first_mismatch_including_zero_accept():
    from freetoken.speculative.verification import greedy_verify

    drafts = torch.tensor([[5, 2, 3], [1, 5, 3]])
    target = torch.cat(
        (
            _logits_for_argmax([1, 2, 3, 4], 6),
            _logits_for_argmax([1, 2, 3, 4], 6),
        )
    )
    result = greedy_verify(drafts, target)

    assert result.accepted_lengths.tolist() == [0, 1]
    assert result.accepted_token_ids.tolist() == [[-1, -1, -1], [1, -1, -1]]
    assert result.replacement_token_ids.tolist() == [1, 2]
    assert result.has_replacement.tolist() == [True, True]


def test_greedy_never_verifies_past_an_accepted_or_replacement_stop():
    from freetoken.speculative.verification import greedy_verify

    drafts = torch.tensor([[1, 5, 0], [4, 1, 2]])
    target = torch.cat(
        (
            _logits_for_argmax([1, 5, 3, 2], 6),
            _logits_for_argmax([5, 1, 2, 3], 6),
        )
    )
    result = greedy_verify(drafts, target, stop_token_ids=(5,))

    assert result.accepted_lengths.tolist() == [2, 0]
    assert result.accepted_token_ids.tolist() == [[1, 5, -1], [-1, -1, -1]]
    assert result.replacement_token_ids.tolist() == [-1, 5]
    assert result.has_replacement.tolist() == [False, True]


def test_stochastic_accepts_by_probability_ratio_then_resamples_residual():
    from freetoken.speculative.verification import stochastic_verify

    drafts = torch.tensor([[1, 1]])
    target = torch.tensor(
        [
            [
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ]
    )
    proposal = torch.tensor(
        [
            [
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ]
    )

    result = stochastic_verify(
        drafts,
        target,
        proposal,
        request_seeds=torch.tensor([17]),
        absolute_positions=torch.tensor([[100, 101, 102]]),
    )

    assert result.accepted_lengths.tolist() == [1]
    assert result.accepted_token_ids.tolist() == [[1, -1]]
    assert result.replacement_token_ids.tolist() == [0]


def test_stochastic_all_accept_returns_target_bonus():
    from freetoken.speculative.verification import stochastic_verify

    drafts = torch.tensor([[0, 1]])
    target = torch.tensor(
        [[[1.0, 0.0], [0.0, 1.0], [0.25, 0.75]]]
    )
    proposal = target[:, :2].clone()

    result = stochastic_verify(
        drafts,
        target,
        proposal,
        request_seeds=torch.tensor([9]),
        absolute_positions=torch.tensor([[7, 8, 9]]),
    )

    assert result.accepted_lengths.tolist() == [2]
    assert result.accepted_token_ids.tolist() == [[0, 1]]
    assert result.has_replacement.tolist() == [True]
    assert result.replacement_token_ids.item() in (0, 1)


def test_sparse_proposal_is_equivalent_to_full_vocab_q():
    from freetoken.speculative.verification import (
        SparseProposalDistribution,
        stochastic_verify,
    )

    drafts = torch.tensor([[1]])
    target = torch.tensor([[[0.8, 0.0, 0.2, 0.0], [0.0, 0.0, 1.0, 0.0]]])
    full = torch.tensor([[[0.0, 0.75, 0.0, 0.25]]])
    sparse = SparseProposalDistribution(
        candidate_ids=torch.tensor([[[1, 3]]]),
        probabilities=torch.tensor([[[0.75, 0.25]]]),
        vocab_size=4,
    )
    kwargs = {
        "request_seeds": torch.tensor([41]),
        "absolute_positions": torch.tensor([[20, 21]]),
    }

    full_result = stochastic_verify(drafts, target, full, **kwargs)
    sparse_result = stochastic_verify(drafts, target, sparse, **kwargs)

    assert torch.equal(full_result.accepted_lengths, sparse_result.accepted_lengths)
    assert torch.equal(
        full_result.replacement_token_ids,
        sparse_result.replacement_token_ids,
    )
    assert sparse_result.accepted_lengths.tolist() == [0]
    assert sparse_result.replacement_token_ids.tolist() == [0]


def test_q_zero_is_safe_and_p_equals_q_accepts_without_division():
    from freetoken.speculative.verification import stochastic_verify

    drafts = torch.tensor([[0, 1]])
    target = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.2, 0.8, 0.0], [0.0, 0.0, 1.0]]]
    )
    proposal = torch.tensor(
        [[[0.0, 1.0, 0.0], [0.2, 0.8, 0.0]]]
    )

    result = stochastic_verify(
        drafts,
        target,
        proposal,
        request_seeds=torch.tensor([3]),
        absolute_positions=torch.tensor([[0, 1, 2]]),
    )

    assert result.accepted_lengths.tolist() == [2]
    assert result.replacement_token_ids.tolist() == [2]


def test_zero_mass_residual_falls_back_to_target_distribution():
    from freetoken.speculative.verification import residual_distribution

    p = torch.tensor([[0.0, 0.25, 0.75]])
    residual = residual_distribution(p, p)

    torch.testing.assert_close(residual, p)


def test_temperature_zero_dispatches_to_greedy_without_rng_or_q():
    from freetoken.speculative.verification import verify_speculative

    result = verify_speculative(
        torch.tensor([[1, 2]]),
        _logits_for_argmax([1, 0, 3], 4),
        temperature=0.0,
    )

    assert result.accepted_lengths.tolist() == [1]
    assert result.replacement_token_ids.tolist() == [0]


def test_stateless_rng_domains_are_reproducible_and_order_independent():
    from freetoken.speculative.verification import RNGDomain, stateless_uniform

    seeds = torch.tensor([101, 202, 303, 404])
    positions = torch.tensor([10, 20, 30, 40])
    permutation = torch.tensor([2, 0, 3, 1])

    baseline = stateless_uniform(
        seeds,
        positions,
        domain=RNGDomain.DRAFT_PROPOSAL,
    )
    reordered = stateless_uniform(
        seeds[permutation],
        positions[permutation],
        domain=RNGDomain.DRAFT_PROPOSAL,
    )
    split = torch.cat(
        [
            stateless_uniform(
                seeds[:1],
                positions[:1],
                domain=RNGDomain.DRAFT_PROPOSAL,
            ),
            stateless_uniform(
                seeds[1:],
                positions[1:],
                domain=RNGDomain.DRAFT_PROPOSAL,
            ),
        ]
    )

    assert torch.equal(baseline[permutation], reordered)
    assert torch.equal(baseline, split)
    assert torch.equal(
        baseline,
        stateless_uniform(
            seeds,
            positions,
            domain=RNGDomain.DRAFT_PROPOSAL,
        ),
    )
    assert not torch.equal(
        baseline,
        stateless_uniform(
            seeds,
            positions,
            domain=RNGDomain.TARGET_RESIDUAL,
        ),
    )
    assert not torch.equal(
        baseline,
        stateless_uniform(
            seeds,
            positions + 1,
            domain=RNGDomain.DRAFT_PROPOSAL,
        ),
    )


def test_categorical_sampling_is_batch_order_independent():
    from freetoken.speculative.verification import RNGDomain, sample_categorical

    probabilities = torch.tensor(
        [[0.1, 0.2, 0.7], [0.7, 0.2, 0.1], [0.2, 0.6, 0.2]]
    )
    seeds = torch.tensor([11, 12, 13])
    positions = torch.tensor([50, 60, 70])
    permutation = torch.tensor([1, 2, 0])

    baseline = sample_categorical(
        probabilities,
        request_seeds=seeds,
        absolute_positions=positions,
        domain=RNGDomain.DRAFT_PROPOSAL,
    )
    reordered = sample_categorical(
        probabilities[permutation],
        request_seeds=seeds[permutation],
        absolute_positions=positions[permutation],
        domain=RNGDomain.DRAFT_PROPOSAL,
    )

    assert torch.equal(baseline[permutation], reordered)


@pytest.mark.parametrize(
    "bad_target",
    [
        torch.tensor([[[float("nan"), 1.0], [1.0, 0.0]]]),
        torch.tensor([[[float("inf"), 0.0], [1.0, 0.0]]]),
        torch.tensor([[[-0.1, 1.1], [1.0, 0.0]]]),
        torch.tensor([[[0.2, 0.2], [1.0, 0.0]]]),
    ],
)
def test_stochastic_rejects_invalid_target_probabilities(bad_target):
    from freetoken.speculative.verification import stochastic_verify

    with pytest.raises(ValueError, match="target_probabilities"):
        stochastic_verify(
            torch.tensor([[0]]),
            bad_target,
            torch.tensor([[[1.0, 0.0]]]),
            request_seeds=torch.tensor([1]),
            absolute_positions=torch.tensor([[0, 1]]),
        )


@pytest.mark.parametrize(
    "bad_proposal",
    [
        torch.tensor([[[float("nan"), 1.0]]]),
        torch.tensor([[[float("inf"), 0.0]]]),
        torch.tensor([[[-0.1, 1.1]]]),
        torch.tensor([[[0.2, 0.2]]]),
    ],
)
def test_stochastic_rejects_invalid_proposal_probabilities(bad_proposal):
    from freetoken.speculative.verification import stochastic_verify

    with pytest.raises(ValueError, match="proposal"):
        stochastic_verify(
            torch.tensor([[0]]),
            torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
            bad_proposal,
            request_seeds=torch.tensor([1]),
            absolute_positions=torch.tensor([[0, 1]]),
        )


def test_stochastic_fails_fast_on_shape_dtype_and_sparse_id_errors():
    from freetoken.speculative.verification import (
        SparseProposalDistribution,
        stochastic_verify,
    )

    common = {
        "request_seeds": torch.tensor([1]),
        "absolute_positions": torch.tensor([[0, 1]]),
    }
    target = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
    with pytest.raises(ValueError, match="target_probabilities"):
        stochastic_verify(
            torch.tensor([[0, 1]]),
            target,
            torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
            **common,
        )
    with pytest.raises(ValueError, match="dtype"):
        stochastic_verify(
            torch.tensor([[0]]),
            target,
            torch.tensor([[[1.0, 0.0]]], dtype=torch.float64),
            **common,
        )
    with pytest.raises(ValueError, match="integer dtype"):
        stochastic_verify(
            torch.tensor([[0.0]]),
            target,
            torch.tensor([[[1.0, 0.0]]]),
            **common,
        )
    with pytest.raises(ValueError, match="device"):
        stochastic_verify(
            torch.tensor([[0]]),
            torch.empty((1, 2, 2), device="meta"),
            torch.tensor([[[1.0, 0.0]]]),
            **common,
        )
    with pytest.raises(ValueError, match="proposal must have shape"):
        stochastic_verify(
            torch.tensor([[0]]),
            target,
            torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
            **common,
        )
    sparse = SparseProposalDistribution(
        candidate_ids=torch.tensor([[[0, 2]]]),
        probabilities=torch.tensor([[[0.5, 0.5]]]),
        vocab_size=2,
    )
    with pytest.raises(ValueError, match="candidate_ids"):
        stochastic_verify(torch.tensor([[0]]), target, sparse, **common)


@pytest.mark.parametrize("temperature", [-1.0, float("nan"), float("inf")])
def test_verify_speculative_rejects_invalid_temperature(temperature):
    from freetoken.speculative.verification import verify_speculative

    with pytest.raises(ValueError, match="temperature"):
        verify_speculative(
            torch.tensor([[0]]),
            torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
            temperature=temperature,
        )


def _chi_square(sampled: torch.Tensor, expected: torch.Tensor) -> float:
    observed = torch.bincount(sampled.cpu(), minlength=expected.numel()).double()
    expected_counts = expected.double().cpu() * sampled.numel()
    return float(((observed - expected_counts).square() / expected_counts).sum())


def _shared_gumbel_reference(
    target: torch.Tensor,
    proposal: torch.Tensor,
    request_seeds: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    from freetoken.speculative.verification import RNGDomain, stateless_uniform

    vocab_size = target.numel()
    draw_indices = torch.arange(vocab_size)[None, :]
    shared_uniforms = stateless_uniform(
        request_seeds[:, None],
        positions[:, None],
        domain=RNGDomain.DRAFT_PROPOSAL,
        draw_indices=draw_indices,
        dtype=torch.float64,
    ).clamp_min(torch.finfo(torch.float64).tiny)
    shared_gumbels = -torch.log(-torch.log(shared_uniforms))
    draft = (proposal.log()[None, :] + shared_gumbels).argmax(dim=-1)

    p_token = target[draft]
    q_token = proposal[draft]
    acceptance_uniforms = stateless_uniform(
        request_seeds,
        positions,
        domain=RNGDomain.TARGET_ACCEPTANCE,
        dtype=torch.float64,
    )
    accepted = acceptance_uniforms < torch.minimum(
        torch.ones_like(p_token), p_token / q_token
    )

    residual = (target - proposal).clamp_min(0)
    replacement = (residual.log()[None, :] + shared_gumbels).argmax(dim=-1)
    return torch.where(accepted, draft, replacement)


def test_independent_rng_avoids_shared_gumbel_distribution_bias():
    from freetoken.speculative.verification import (
        RNGDomain,
        sample_categorical,
        stochastic_verify,
    )

    num_trials = 200_000
    vocab_size = 16
    generator = torch.Generator().manual_seed(42)
    target_logits = torch.randn(vocab_size, generator=generator)
    proposal_logits = -target_logits
    target = torch.softmax(target_logits, dim=-1)
    proposal = torch.softmax(proposal_logits, dim=-1)
    request_seeds = torch.arange(num_trials, dtype=torch.int64) + 1729
    positions = torch.full((num_trials,), 83, dtype=torch.int64)

    draft = sample_categorical(
        proposal.expand(num_trials, -1),
        request_seeds=request_seeds,
        absolute_positions=positions,
        domain=RNGDomain.DRAFT_PROPOSAL,
    )
    result = stochastic_verify(
        draft[:, None],
        target.view(1, 1, -1).expand(num_trials, 2, -1),
        proposal.view(1, 1, -1).expand(num_trials, 1, -1),
        request_seeds=request_seeds,
        absolute_positions=torch.stack((positions, positions + 1), dim=-1),
    )
    first_output = torch.where(
        result.accepted_lengths == 1,
        draft,
        result.replacement_token_ids,
    )
    shared_output = _shared_gumbel_reference(
        target,
        proposal,
        request_seeds,
        positions,
    )

    degrees_of_freedom = vocab_size - 1
    threshold = degrees_of_freedom + 10 * math.sqrt(2 * degrees_of_freedom)
    correct_chi2 = _chi_square(first_output, target)
    shared_chi2 = _chi_square(shared_output, target)

    assert correct_chi2 < threshold
    assert shared_chi2 > threshold * 4

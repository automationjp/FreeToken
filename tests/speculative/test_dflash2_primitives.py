from __future__ import annotations

import pytest
import torch


def test_grouped_convolution_never_crosses_request_boundaries():
    from freetoken.speculative.dflash2 import grouped_dynamic_depthwise_conv

    hidden = torch.arange(1, 9, dtype=torch.float32).view(8, 1)
    delta = torch.zeros(8, 2, 1)
    base_kernel = torch.ones(2, 1)

    actual = grouped_dynamic_depthwise_conv(
        hidden,
        delta,
        base_kernel,
        group_size=1,
        request_lengths=(3, 5),
    )

    expected = torch.tensor(
        [[1], [3], [5], [4], [9], [11], [13], [15]], dtype=torch.float32
    )
    torch.testing.assert_close(actual, expected)


def test_grouped_convolution_validates_request_partition():
    from freetoken.speculative.dflash2 import grouped_dynamic_depthwise_conv

    with pytest.raises(ValueError, match="request_lengths"):
        grouped_dynamic_depthwise_conv(
            torch.zeros(4, 2),
            torch.zeros(4, 2, 1),
            torch.zeros(2, 2),
            group_size=2,
            request_lengths=(3, 2),
        )


def test_grouped_convolution_resets_at_each_fixed_block():
    from freetoken.speculative.dflash2 import grouped_dynamic_depthwise_conv

    actual = grouped_dynamic_depthwise_conv(
        torch.arange(1, 9, dtype=torch.float32).view(8, 1),
        torch.zeros(8, 2, 1),
        torch.ones(2, 1),
        group_size=1,
        block_size=4,
    )

    assert actual[:, 0].tolist() == [1.0, 3.0, 5.0, 7.0, 5.0, 11.0, 13.0, 15.0]


def _selector_inputs():
    unary_logits = torch.tensor(
        [
            [
                [10.0, 9.0, 0.0, 0.0, -20.0],
                [0.0, 0.0, 3.0, 2.0, -20.0],
                [0.0, 0.0, 3.0, 2.0, -20.0],
            ]
        ]
    )
    predecessor_codebook = torch.tensor([[1.0], [-1.0], [-1.0], [1.0], [0.0]])
    successor_codebook = torch.tensor([[0.0], [0.0], [5.0], [-5.0], [0.0]])
    hidden_states = torch.ones(1, 3, 1)
    anchors = torch.tensor([4])
    return (
        unary_logits,
        hidden_states,
        predecessor_codebook,
        successor_codebook,
        anchors,
    )


def test_selector_uses_topk_unary_candidates_and_walks_conditioned_path():
    from freetoken.speculative.dflash2 import select_dflash2_candidates

    result = select_dflash2_candidates(
        *_selector_inputs(),
        top_k=2,
        temperature=0.0,
    )

    assert result.candidate_ids.tolist() == [[[0, 1], [2, 3], [2, 3]]]
    assert result.token_ids.tolist() == [[0, 2, 3]]
    assert result.candidate_indices.tolist() == [[0, 0, 1]]
    torch.testing.assert_close(result.q.sum(dim=-1), torch.ones(1, 3))
    torch.testing.assert_close(
        result.q,
        torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]]),
    )


def test_selector_q_is_normalized_for_the_selected_predecessor():
    from freetoken.speculative.dflash2 import select_dflash2_candidates

    result = select_dflash2_candidates(
        *_selector_inputs(),
        top_k=2,
        temperature=1.0,
        uniforms=torch.tensor([[0.1, 0.1, 0.1]]),
    )

    torch.testing.assert_close(result.q.sum(dim=-1), torch.ones(1, 3))
    for slot in range(3):
        predecessor_index = 0 if slot == 0 else int(
            result.candidate_indices[0, slot - 1]
        )
        expected = torch.softmax(
            result.transition_scores[0, slot, predecessor_index], dim=-1
        )
        torch.testing.assert_close(result.q[0, slot], expected)


def test_selector_applies_checkpoint_hidden_projection():
    from freetoken.speculative.dflash2 import select_dflash2_candidates

    unary, projected, predecessor, successor, anchors = _selector_inputs()
    hidden = torch.cat((projected, projected * 3), dim=-1)
    projection = torch.tensor([[1.0, 0.0]])

    actual = select_dflash2_candidates(
        unary,
        hidden,
        predecessor,
        successor,
        anchors,
        hidden_projection=projection,
        top_k=2,
    )
    expected = select_dflash2_candidates(
        unary,
        projected,
        predecessor,
        successor,
        anchors,
        top_k=2,
    )

    torch.testing.assert_close(actual.transition_scores, expected.transition_scores)
    assert torch.equal(actual.token_ids, expected.token_ids)


def test_materialized_proposal_distribution_clears_stale_candidate_slots():
    from freetoken.speculative.dflash2 import materialize_proposal_distribution

    output = torch.full((1, 1, 5), 0.25)
    materialize_proposal_distribution(
        torch.tensor([[[1, 4]]]),
        torch.tensor([[[0.3, 0.7]]]),
        vocab_size=5,
        out=output,
    )
    materialize_proposal_distribution(
        torch.tensor([[[0, 2]]]),
        torch.tensor([[[0.6, 0.4]]]),
        vocab_size=5,
        out=output,
    )

    torch.testing.assert_close(
        output, torch.tensor([[[0.6, 0.0, 0.4, 0.0, 0.0]]])
    )


def test_selector_is_deterministic_on_cpu_with_explicit_uniforms():
    from freetoken.speculative.dflash2 import select_dflash2_candidates

    torch.manual_seed(17)
    unary = torch.randn(2, 4, 11)
    hidden = torch.randn(2, 4, 3)
    predecessor = torch.randn(11, 3)
    successor = torch.randn(11, 3)
    anchors = torch.tensor([2, 7])
    uniforms = torch.tensor([[0.1, 0.3, 0.6, 0.9], [0.2, 0.4, 0.5, 0.8]])

    first = select_dflash2_candidates(
        unary,
        hidden,
        predecessor,
        successor,
        anchors,
        top_k=4,
        temperature=torch.tensor([0.7, 1.3]),
        uniforms=uniforms,
    )
    second = select_dflash2_candidates(
        unary,
        hidden,
        predecessor,
        successor,
        anchors,
        top_k=4,
        temperature=torch.tensor([0.7, 1.3]),
        uniforms=uniforms,
    )

    assert torch.equal(first.candidate_ids, second.candidate_ids)
    assert torch.equal(first.token_ids, second.token_ids)
    assert torch.equal(first.candidate_indices, second.candidate_indices)
    assert torch.equal(first.q, second.q)


def test_anchor_mask_builder_shapes_positions_and_validates_inputs():
    from freetoken.speculative.dflash2 import (
        build_anchor_mask_inputs,
        validate_anchor_mask_inputs,
    )

    inputs = build_anchor_mask_inputs(
        torch.tensor([7, 9]),
        torch.tensor([11, 20]),
        block_size=8,
        mask_token_id=248070,
        vocab_size=248320,
        max_position=262144,
    )

    assert inputs.input_ids.shape == (2, 8)
    assert inputs.positions.shape == (2, 8)
    assert inputs.input_ids[:, 0].tolist() == [7, 9]
    assert torch.all(inputs.input_ids[:, 1:] == 248070)
    assert inputs.positions.tolist() == [
        list(range(11, 19)),
        list(range(20, 28)),
    ]
    validate_anchor_mask_inputs(
        inputs.input_ids,
        inputs.positions,
        block_size=8,
        mask_token_id=248070,
        vocab_size=248320,
        max_position=262144,
    )


def test_anchor_mask_builder_rejects_shape_and_position_mismatch():
    from freetoken.speculative.dflash2 import (
        build_anchor_mask_inputs,
        validate_anchor_mask_inputs,
    )

    with pytest.raises(ValueError, match="same 1D shape"):
        build_anchor_mask_inputs(
            torch.tensor([1, 2]),
            torch.tensor([0]),
            block_size=8,
            mask_token_id=248070,
            vocab_size=248320,
            max_position=262144,
        )
    with pytest.raises(ValueError, match="max_position"):
        build_anchor_mask_inputs(
            torch.tensor([1]),
            torch.tensor([262140]),
            block_size=8,
            mask_token_id=248070,
            vocab_size=248320,
            max_position=262144,
        )
    with pytest.raises(ValueError, match="consecutive"):
        validate_anchor_mask_inputs(
            torch.tensor([[1, 248070, 248070]]),
            torch.tensor([[4, 6, 7]]),
            block_size=3,
            mask_token_id=248070,
            vocab_size=248320,
            max_position=262144,
        )

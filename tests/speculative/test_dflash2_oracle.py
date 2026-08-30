from __future__ import annotations

import torch
import torch.nn.functional as F


def _sglang_grouped_conv_oracle(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    *,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Literal small-tensor form of SGLang dflash.py::_grouped_conv."""

    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output = output + coefficients[:, tap] * shifted * (
            position >= tap
        ).view(-1, 1, 1)
    return output.flatten(-2)


def _sglang_score_edges_oracle(
    *,
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Literal small-tensor form of SGLang dflash.py::_score_edges."""

    keys = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        [
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ],
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], keys
    )


def test_dynamic_conv_matches_sglang_oracle_at_fixed_tolerance():
    from freetoken.models.dflash2.model import DFlashGroupedConv

    conv = DFlashGroupedConv(
        hidden_size=4,
        block_size=3,
        taps=2,
        group_size=2,
    )
    conv.base_kernel = torch.tensor(
        [
            [[1.0, 0.75, 0.5, 0.25], [0.2, -0.1, 0.3, -0.2]],
            [[0.5, 0.6, 0.7, 0.8], [-0.4, 0.3, -0.2, 0.1]],
        ],
        dtype=torch.bfloat16,
    )
    conv.kernel_projection.weight = (
        torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4) / 200
    ).to(torch.bfloat16)
    hidden = (
        torch.arange(1, 25, dtype=torch.float32).reshape(6, 4) / 10
    ).to(torch.bfloat16)

    prepared, finish_delta = conv.prepare(hidden)
    projected = F.linear(hidden, conv.kernel_projection.weight).reshape(6, 2, 2, 2)
    expected_prepared = _sglang_grouped_conv_oracle(
        hidden,
        projected[:, 0],
        conv.base_kernel[0],
        block_size=3,
        num_groups=2,
        group_size=2,
        taps=2,
    )
    finished = conv.finish(prepared, finish_delta)
    expected_finished = _sglang_grouped_conv_oracle(
        expected_prepared,
        projected[:, 1],
        conv.base_kernel[1],
        block_size=3,
        num_groups=2,
        group_size=2,
        taps=2,
    )

    torch.testing.assert_close(
        prepared.float(), expected_prepared.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        finished.float(), expected_finished.float(), atol=2e-2, rtol=2e-2
    )


def test_candidate_ids_scores_and_path_match_sglang_oracle():
    from freetoken.models.dflash2.model import CandidateSelector

    selector = CandidateSelector(hidden_size=4, vocab_size=6, rank=2, top_k=3)
    selector.hidden_projection.weight = torch.tensor(
        [[1.0, -0.5, 0.25, 0.0], [0.0, 0.5, -0.25, 1.0]],
        dtype=torch.bfloat16,
    )
    selector.predecessor_codebook = (
        torch.arange(12, dtype=torch.float32).reshape(6, 2) / 10 - 0.5
    ).to(torch.bfloat16)
    selector.successor_codebook = selector.predecessor_codebook.flip(0).contiguous()
    hidden_states = torch.tensor(
        [[[0.5, -0.25, 0.75, 0.1], [0.2, 0.3, -0.4, 0.8]]],
        dtype=torch.bfloat16,
    )
    unary_logits = torch.tensor(
        [[[1.0, 4.0, 2.0, -1.0, 3.0, 0.0], [2.0, 1.0, 5.0, 3.0, 0.0, 4.0]]],
        dtype=torch.float32,
    )
    anchors = torch.tensor([5])

    actual = selector.forward(
        unary_logits=unary_logits,
        hidden_states=hidden_states,
        anchor_token_ids=anchors,
        temperature=0.0,
        uniforms=None,
    )
    expected_unary, expected_ids = torch.topk(unary_logits, 3, dim=-1)
    projected = F.linear(hidden_states, selector.hidden_projection.weight)
    expected_scores = _sglang_score_edges_oracle(
        predecessor_table=selector.predecessor_codebook,
        successor_table=selector.successor_codebook,
        candidate_ids=expected_ids,
        unary_logits=expected_unary,
        hidden=projected,
        anchor_token_ids=anchors,
        top_k=3,
    )
    first = expected_scores[:, 0, 0].argmax(dim=-1)
    second = expected_scores[:, 1].gather(
        1, first[:, None, None].expand(-1, 1, 3)
    )[:, 0].argmax(dim=-1)
    path = torch.stack((first, second), dim=1)
    expected_tokens = expected_ids.gather(-1, path.unsqueeze(-1)).squeeze(-1)

    assert torch.equal(actual.candidate_ids, expected_ids)
    assert torch.equal(actual.token_ids, expected_tokens)
    torch.testing.assert_close(
        actual.transition_scores.float(),
        expected_scores.float(),
        atol=1e-5,
        rtol=1e-5,
    )

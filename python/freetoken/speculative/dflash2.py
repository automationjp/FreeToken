# SPDX-License-Identifier: Apache-2.0
"""Pure PyTorch reference components for DFlash2.

The semantics are independently reimplemented in FreeToken style from the
Apache-2.0 implementations at these immutable revisions:

* SGLang ``https://github.com/sgl-project/sglang/tree/6afb5e17712e2e90b60ba8456ca893e529316869``
* vLLM ``https://github.com/vllm-project/vllm/tree/fe755c88995ad468882517b6c4bdd60138d46a3a``

This module deliberately has no scheduler, KV-cache, GDN, Triton, or engine
dependency. It is the executable reference against which later optimized
integration can be checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

SEMANTIC_REFERENCE_REVISIONS = (
    ("SGLang", "6afb5e17712e2e90b60ba8456ca893e529316869"),
    ("vLLM", "fe755c88995ad468882517b6c4bdd60138d46a3a"),
)

_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
}


def _require_integer(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"{name} must use an integer dtype, got {tensor.dtype}")


def _resolve_request_lengths(
    num_tokens: int,
    *,
    request_lengths: Sequence[int] | torch.Tensor | None,
    block_size: int | None,
) -> tuple[int, ...]:
    if request_lengths is not None:
        if isinstance(request_lengths, torch.Tensor):
            if request_lengths.ndim != 1:
                raise ValueError("request_lengths must be a 1D sequence")
            lengths = tuple(int(value) for value in request_lengths.tolist())
        else:
            lengths = tuple(int(value) for value in request_lengths)
        if any(length <= 0 for length in lengths) or sum(lengths) != num_tokens:
            raise ValueError(
                "request_lengths must contain positive lengths that partition "
                f"all {num_tokens} tokens, got {lengths}"
            )
        if block_size is not None and any(length > block_size for length in lengths):
            raise ValueError(
                f"request_lengths cannot exceed block_size={block_size}, got {lengths}"
            )
        return lengths

    if block_size is None or block_size <= 0:
        raise ValueError("block_size must be positive when request_lengths is omitted")
    if num_tokens % block_size:
        raise ValueError(
            f"{num_tokens} tokens do not form complete block_size={block_size} requests"
        )
    return (block_size,) * (num_tokens // block_size)


def grouped_dynamic_depthwise_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base_kernel: torch.Tensor,
    *,
    group_size: int,
    request_lengths: Sequence[int] | torch.Tensor | None = None,
    block_size: int | None = None,
) -> torch.Tensor:
    """Apply grouped dynamic depthwise convolution without request leakage.

    ``hidden_states`` is ``[tokens, hidden]``, ``delta`` is
    ``[tokens, taps, hidden/group_size]``, and ``base_kernel`` is
    ``[taps, hidden]``. A dynamic coefficient is shared by the channels in one
    group, while every channel retains its own base coefficient.
    """

    if hidden_states.ndim != 2:
        raise ValueError(
            f"hidden_states must have shape [tokens, hidden], got {hidden_states.shape}"
        )
    if delta.ndim != 3:
        raise ValueError(
            f"delta must have shape [tokens, taps, groups], got {delta.shape}"
        )
    if base_kernel.ndim != 2:
        raise ValueError(
            f"base_kernel must have shape [taps, hidden], got {base_kernel.shape}"
        )
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    num_tokens, hidden_size = hidden_states.shape
    taps, base_hidden_size = base_kernel.shape
    if hidden_size % group_size:
        raise ValueError(
            f"group_size={group_size} must divide hidden_size={hidden_size}"
        )
    num_groups = hidden_size // group_size
    if delta.shape != (num_tokens, taps, num_groups):
        raise ValueError(
            "delta shape mismatch: expected "
            f"{(num_tokens, taps, num_groups)}, got {tuple(delta.shape)}"
        )
    if base_hidden_size != hidden_size or taps <= 0:
        raise ValueError(
            "base_kernel shape mismatch: expected a positive tap dimension and "
            f"hidden={hidden_size}, got {tuple(base_kernel.shape)}"
        )
    if not (
        hidden_states.device == delta.device == base_kernel.device
        and hidden_states.dtype == delta.dtype == base_kernel.dtype
    ):
        raise ValueError(
            "hidden_states, delta, and base_kernel must share device and dtype"
        )

    lengths = _resolve_request_lengths(
        num_tokens,
        request_lengths=request_lengths,
        block_size=block_size,
    )
    if num_tokens == 0:
        return hidden_states.clone()

    local_positions = torch.cat(
        [
            torch.arange(length, device=hidden_states.device, dtype=torch.int64)
            for length in lengths
        ]
    )
    blocks = hidden_states.reshape(num_tokens, num_groups, group_size)
    coefficients = base_kernel.reshape(1, taps, num_groups, group_size)
    coefficients = coefficients + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks

    for tap in range(1, taps):
        if tap < num_tokens:
            shifted = torch.cat((torch.zeros_like(blocks[:tap]), blocks[:-tap]), dim=0)
        else:
            shifted = torch.zeros_like(blocks)
        valid = (local_positions >= tap).reshape(num_tokens, 1, 1)
        output = output + coefficients[:, tap] * shifted * valid
    return output.flatten(-2)


@dataclass(frozen=True)
class DFlash2Selection:
    """Candidate lattice, selected path, and its conditional proposal rows."""

    candidate_ids: torch.Tensor
    unary_logits: torch.Tensor
    transition_scores: torch.Tensor
    token_ids: torch.Tensor
    candidate_indices: torch.Tensor
    q: torch.Tensor


def _selector_temperatures(
    temperature: float | torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(temperature, torch.Tensor):
        temperatures = temperature.to(device=device, dtype=torch.float32)
        if temperatures.ndim == 0:
            temperatures = temperatures.expand(batch_size)
        elif temperatures.shape != (batch_size,):
            raise ValueError(
                f"temperature must be scalar or [{batch_size}], got {temperature.shape}"
            )
    else:
        temperatures = torch.full(
            (batch_size,), float(temperature), device=device, dtype=torch.float32
        )
    if torch.any(temperatures < 0):
        raise ValueError("temperature cannot be negative")
    return temperatures


def select_dflash2_candidates(
    unary_logits: torch.Tensor,
    hidden_states: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    *,
    hidden_projection: torch.Tensor | None = None,
    top_k: int,
    temperature: float | torch.Tensor = 0.0,
    uniforms: torch.Tensor | None = None,
) -> DFlash2Selection:
    """Build the top-k lattice and walk one predecessor-conditioned path.

    The score for candidate ``c`` after predecessor ``p`` is
    ``unary[c] + dot(A[p] * hidden, B[c])``. ``q[b, slot]`` is the exact
    distribution used at that slot for the predecessor selected at the
    previous slot. Greedy rows use a point mass, matching their actual proposal.
    """

    if unary_logits.ndim != 3:
        raise ValueError(
            f"unary_logits must have shape [batch, slots, vocab], got {unary_logits.shape}"
        )
    batch_size, num_slots, vocab_size = unary_logits.shape
    if hidden_states.ndim != 3 or hidden_states.shape[:2] != (batch_size, num_slots):
        raise ValueError(
            "hidden_states must have shape [batch, slots, rank] matching unary_logits"
        )
    if predecessor_codebook.ndim != 2 or predecessor_codebook.shape[0] != vocab_size:
        raise ValueError(
            "predecessor_codebook must have shape [vocab, rank], got "
            f"{tuple(predecessor_codebook.shape)}"
        )
    if successor_codebook.shape != predecessor_codebook.shape:
        raise ValueError(
            "successor_codebook must match predecessor_codebook shape "
            f"{tuple(predecessor_codebook.shape)}, got {tuple(successor_codebook.shape)}"
        )
    rank = predecessor_codebook.shape[1]
    if hidden_projection is None:
        if hidden_states.shape[-1] != rank:
            raise ValueError(
                f"hidden_states rank mismatch: expected {rank}, got {hidden_states.shape[-1]}"
            )
        selector_hidden = hidden_states
    else:
        if hidden_projection.shape != (rank, hidden_states.shape[-1]):
            raise ValueError(
                "hidden_projection shape mismatch: expected "
                f"{(rank, hidden_states.shape[-1])}, got {tuple(hidden_projection.shape)}"
            )
        if hidden_projection.dtype != hidden_states.dtype:
            raise ValueError("hidden_projection and hidden_states must share a dtype")
        selector_hidden = F.linear(hidden_states, hidden_projection)
    if anchor_token_ids.shape != (batch_size,):
        raise ValueError(
            f"anchor_token_ids must have shape [{batch_size}], got {anchor_token_ids.shape}"
        )
    _require_integer("anchor_token_ids", anchor_token_ids)
    if top_k <= 0 or top_k > vocab_size:
        raise ValueError(f"top_k must be in [1, {vocab_size}], got {top_k}")
    if not (
        unary_logits.device
        == hidden_states.device
        == predecessor_codebook.device
        == successor_codebook.device
        == anchor_token_ids.device
    ):
        raise ValueError("all selector inputs must be on the same device")
    if hidden_projection is not None and hidden_projection.device != unary_logits.device:
        raise ValueError("hidden_projection must be on the selector input device")
    if anchor_token_ids.numel() and (
        int(anchor_token_ids.min()) < 0
        or int(anchor_token_ids.max()) >= vocab_size
    ):
        raise ValueError("anchor_token_ids contain an id outside the selector vocabulary")

    unary_topk, candidate_ids = torch.topk(unary_logits, top_k, dim=-1)
    successors = successor_codebook[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_codebook[predecessor_ids]
    transition_scores = unary_topk[:, :, None] + torch.einsum(
        "blpr,blcr->blpc",
        predecessors * selector_hidden[:, :, None],
        successors,
    )

    temperatures = _selector_temperatures(
        temperature, batch_size=batch_size, device=unary_logits.device
    )
    probabilistic = temperatures > 0
    if torch.any(probabilistic):
        if uniforms is None:
            raise ValueError(
                "uniforms with shape [batch, slots] are required for temperature > 0"
            )
        if uniforms.shape != (batch_size, num_slots):
            raise ValueError(
                "uniforms shape mismatch: expected "
                f"{(batch_size, num_slots)}, got {tuple(uniforms.shape)}"
            )
        if uniforms.device != unary_logits.device:
            raise ValueError("uniforms must be on the selector input device")
        if torch.any((uniforms < 0) | (uniforms >= 1)):
            raise ValueError("uniforms must lie in [0, 1)")
        sample_uniforms = uniforms.to(dtype=torch.float32)
    else:
        sample_uniforms = torch.zeros(
            batch_size, num_slots, device=unary_logits.device, dtype=torch.float32
        )

    candidate_indices = torch.empty(
        batch_size, num_slots, device=unary_logits.device, dtype=torch.int64
    )
    token_ids = torch.empty_like(candidate_indices)
    q = torch.empty(
        batch_size,
        num_slots,
        top_k,
        device=unary_logits.device,
        dtype=torch.float32,
    )
    previous = torch.zeros(
        batch_size, device=unary_logits.device, dtype=torch.int64
    )
    batch_indices = torch.arange(batch_size, device=unary_logits.device)
    safe_temperatures = torch.where(
        probabilistic, temperatures, torch.ones_like(temperatures)
    )

    for slot in range(num_slots):
        rows = transition_scores[batch_indices, slot, previous].float()
        probabilities = torch.softmax(rows / safe_temperatures[:, None], dim=-1)
        sampled = (
            sample_uniforms[:, slot, None]
            .ge(probabilities.cumsum(dim=-1))
            .sum(dim=-1)
            .clamp_max(top_k - 1)
        )
        greedy = rows.argmax(dim=-1)
        selected = torch.where(probabilistic, sampled, greedy)
        actual_q = torch.where(
            probabilistic[:, None],
            probabilities,
            F.one_hot(greedy, top_k).to(torch.float32),
        )
        candidate_indices[:, slot] = selected
        token_ids[:, slot] = candidate_ids[batch_indices, slot, selected]
        q[:, slot] = actual_q
        previous = selected

    return DFlash2Selection(
        candidate_ids=candidate_ids,
        unary_logits=unary_topk,
        transition_scores=transition_scores,
        token_ids=token_ids,
        candidate_indices=candidate_indices,
        q=q,
    )


def materialize_proposal_distribution(
    candidate_ids: torch.Tensor,
    q: torch.Tensor,
    *,
    vocab_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scatter sparse candidate probabilities and clear every stale vocab slot."""

    if candidate_ids.ndim != 3 or candidate_ids.shape != q.shape:
        raise ValueError(
            "candidate_ids and q must have the same [batch, slots, top_k] shape"
        )
    _require_integer("candidate_ids", candidate_ids)
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if candidate_ids.numel() and (
        int(candidate_ids.min()) < 0 or int(candidate_ids.max()) >= vocab_size
    ):
        raise ValueError("candidate_ids contain an id outside vocab_size")
    if torch.any(q < 0) or not torch.allclose(
        q.sum(dim=-1),
        torch.ones_like(q.sum(dim=-1)),
        atol=1e-6,
        rtol=1e-6,
    ):
        raise ValueError("q must contain normalized non-negative probabilities")

    shape = (*candidate_ids.shape[:-1], vocab_size)
    if out is None:
        out = torch.zeros(shape, dtype=q.dtype, device=q.device)
    elif out.shape != shape or out.device != q.device:
        raise ValueError(
            f"out must have shape {shape} on device {q.device}, got {out.shape}"
        )
    elif not out.is_floating_point():
        raise ValueError("out must use a floating-point dtype")
    out.zero_()
    out.scatter_(-1, candidate_ids.to(dtype=torch.int64), q.to(dtype=out.dtype))
    return out


@dataclass(frozen=True)
class AnchorMaskInputs:
    """Rectangular DFlash2 query blocks: one anchor followed by mask tokens."""

    input_ids: torch.Tensor
    positions: torch.Tensor

    @property
    def flat_input_ids(self) -> torch.Tensor:
        return self.input_ids.reshape(-1)

    @property
    def flat_positions(self) -> torch.Tensor:
        return self.positions.reshape(-1)


def validate_anchor_mask_inputs(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    block_size: int,
    mask_token_id: int,
    vocab_size: int,
    max_position: int,
) -> None:
    """Validate the engine-independent anchor/mask block contract."""

    if input_ids.ndim != 2 or positions.ndim != 2:
        raise ValueError("input_ids and positions must both be 2D")
    if input_ids.shape != positions.shape or input_ids.shape[1] != block_size:
        raise ValueError(
            "input_ids and positions must share shape "
            f"[batch, block_size={block_size}], got {input_ids.shape} and {positions.shape}"
        )
    _require_integer("input_ids", input_ids)
    _require_integer("positions", positions)
    if input_ids.device != positions.device:
        raise ValueError("input_ids and positions must be on the same device")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if not 0 <= mask_token_id < vocab_size:
        raise ValueError(
            f"mask_token_id={mask_token_id} must lie inside vocab_size={vocab_size}"
        )
    if input_ids.numel() and (
        int(input_ids.min()) < 0 or int(input_ids.max()) >= vocab_size
    ):
        raise ValueError("input_ids contain a token outside vocab_size")
    if block_size > 1 and not torch.all(input_ids[:, 1:] == mask_token_id):
        raise ValueError("every non-anchor input slot must contain mask_token_id")
    if positions.numel() and (
        int(positions.min()) < 0 or int(positions.max()) >= max_position
    ):
        raise ValueError(
            f"positions must lie in [0, max_position={max_position})"
        )
    if block_size > 1 and not torch.all(positions[:, 1:] - positions[:, :-1] == 1):
        raise ValueError("positions within each request must be consecutive")


def build_anchor_mask_inputs(
    anchor_token_ids: torch.Tensor,
    prefix_lengths: torch.Tensor,
    *,
    block_size: int,
    mask_token_id: int,
    vocab_size: int,
    max_position: int,
) -> AnchorMaskInputs:
    """Build ``[anchor, mask, ...]`` blocks and absolute query positions."""

    if (
        anchor_token_ids.ndim != 1
        or prefix_lengths.ndim != 1
        or anchor_token_ids.shape != prefix_lengths.shape
    ):
        raise ValueError("anchor_token_ids and prefix_lengths must have the same 1D shape")
    _require_integer("anchor_token_ids", anchor_token_ids)
    _require_integer("prefix_lengths", prefix_lengths)
    if anchor_token_ids.device != prefix_lengths.device:
        raise ValueError("anchor_token_ids and prefix_lengths must share a device")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if anchor_token_ids.numel() and (
        int(anchor_token_ids.min()) < 0
        or int(anchor_token_ids.max()) >= vocab_size
    ):
        raise ValueError("anchor_token_ids contain a token outside vocab_size")
    if prefix_lengths.numel() and int(prefix_lengths.min()) < 0:
        raise ValueError("prefix_lengths cannot be negative")

    batch_size = anchor_token_ids.numel()
    input_ids = torch.full(
        (batch_size, block_size),
        mask_token_id,
        dtype=torch.int64,
        device=anchor_token_ids.device,
    )
    if batch_size:
        input_ids[:, 0] = anchor_token_ids.to(dtype=torch.int64)
    offsets = torch.arange(
        block_size, device=prefix_lengths.device, dtype=torch.int64
    )
    positions = prefix_lengths.to(dtype=torch.int64)[:, None] + offsets
    validate_anchor_mask_inputs(
        input_ids,
        positions,
        block_size=block_size,
        mask_token_id=mask_token_id,
        vocab_size=vocab_size,
        max_position=max_position,
    )
    return AnchorMaskInputs(input_ids=input_ids, positions=positions)


__all__ = [
    "AnchorMaskInputs",
    "DFlash2Selection",
    "SEMANTIC_REFERENCE_REVISIONS",
    "build_anchor_mask_inputs",
    "grouped_dynamic_depthwise_conv",
    "materialize_proposal_distribution",
    "select_dflash2_candidates",
    "validate_anchor_mask_inputs",
]

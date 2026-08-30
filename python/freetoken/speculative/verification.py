# SPDX-License-Identifier: Apache-2.0
"""Lossless verification primitives for linear speculative decoding.

Random draws are stateless and keyed by
``(request_seed, domain, absolute_position, draw_index)``.  The fixed domains
keep draft proposal noise disjoint from target acceptance and residual/bonus
sampling, so batching and concurrent scheduling cannot change a request's
result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

import torch

_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
}
_PROBABILITY_DTYPES = {torch.float32, torch.float64}
_MASK_63 = (1 << 63) - 1
_POSITION_MIX = 0x5851F42D4C957F2D
_DRAW_MIX = 0x14057B7EF767814F
_HASH_MIX_1 = 0x4BE98134A5976FD3
_HASH_MIX_2 = 0x3BC0993A5AD19A13


class RNGDomain(str, Enum):
    """Stable random domains; values are part of the public RNG contract."""

    DRAFT_PROPOSAL = "draft-proposal"
    TARGET_ACCEPTANCE = "target-acceptance"
    TARGET_RESIDUAL = "target-residual"


_DOMAIN_SALTS = {
    RNGDomain.DRAFT_PROPOSAL: 0x12D6874A4F1C2B3D,
    RNGDomain.TARGET_ACCEPTANCE: 0x2A9E5D7C13B648F1,
    RNGDomain.TARGET_RESIDUAL: 0x6C45A9E27D31B08F,
}


@dataclass(frozen=True)
class SparseProposalDistribution:
    """Sparse ``q`` rows for DFlash2 candidates.

    ``candidate_ids`` and ``probabilities`` both have shape
    ``[batch, draft_steps, top_k]``.
    """

    candidate_ids: torch.Tensor
    probabilities: torch.Tensor
    vocab_size: int


@dataclass(frozen=True)
class VerificationResult:
    """Accepted draft prefix plus one target replacement/bonus when required."""

    accepted_token_ids: torch.Tensor
    accepted_lengths: torch.Tensor
    replacement_token_ids: torch.Tensor
    has_replacement: torch.Tensor


def _require_integer(name: str, tensor: torch.Tensor) -> None:
    if tensor.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"{name} must use an integer dtype, got {tensor.dtype}")


def _require_probabilities(name: str, probabilities: torch.Tensor) -> None:
    if probabilities.dtype not in _PROBABILITY_DTYPES:
        raise ValueError(
            f"{name} must use float32 or float64 probabilities, got "
            f"{probabilities.dtype}"
        )
    if not bool(torch.isfinite(probabilities).all()):
        raise ValueError(f"{name} must contain only finite probabilities")
    if bool((probabilities < 0).any()):
        raise ValueError(f"{name} cannot contain negative probabilities")
    totals = probabilities.sum(dim=-1)
    if not torch.allclose(
        totals,
        torch.ones_like(totals),
        atol=1e-6,
        rtol=1e-6,
    ):
        raise ValueError(f"{name} rows must sum to one")


def _coerce_domain(domain: RNGDomain | str) -> RNGDomain:
    try:
        return RNGDomain(domain)
    except ValueError as error:
        values = ", ".join(item.value for item in RNGDomain)
        raise ValueError(f"domain must be one of: {values}") from error


def stateless_uniform(
    request_seeds: torch.Tensor,
    absolute_positions: torch.Tensor,
    *,
    domain: RNGDomain | str,
    draw_indices: int | torch.Tensor = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return reproducible uniforms without mutable generator state.

    Inputs use normal PyTorch broadcasting.  ``draw_indices`` distinguishes
    per-vocabulary Gumbel draws at one request position.
    """

    _require_integer("request_seeds", request_seeds)
    _require_integer("absolute_positions", absolute_positions)
    if request_seeds.device != absolute_positions.device:
        raise ValueError("request_seeds and absolute_positions must share a device")
    if bool((absolute_positions < 0).any()):
        raise ValueError("absolute_positions cannot be negative")
    if not dtype.is_floating_point:
        raise ValueError(f"dtype must be floating point, got {dtype}")

    if isinstance(draw_indices, torch.Tensor):
        _require_integer("draw_indices", draw_indices)
        if draw_indices.device != request_seeds.device:
            raise ValueError("draw_indices must share the RNG input device")
        if bool((draw_indices < 0).any()):
            raise ValueError("draw_indices cannot be negative")
        draws = draw_indices.to(dtype=torch.int64)
    else:
        if draw_indices < 0:
            raise ValueError("draw_indices cannot be negative")
        draws = torch.tensor(
            draw_indices,
            dtype=torch.int64,
            device=request_seeds.device,
        )

    try:
        seeds, positions, draws = torch.broadcast_tensors(
            request_seeds.to(dtype=torch.int64),
            absolute_positions.to(dtype=torch.int64),
            draws,
        )
    except RuntimeError as error:
        raise ValueError(
            "request_seeds, absolute_positions, and draw_indices must broadcast"
        ) from error

    rng_domain = _coerce_domain(domain)
    mixed = (
        seeds
        ^ _DOMAIN_SALTS[rng_domain]
        ^ (positions * _POSITION_MIX)
        ^ (draws * _DRAW_MIX)
    )
    mixed = torch.bitwise_and(mixed, _MASK_63)
    mixed = mixed ^ (mixed >> 31)
    mixed = torch.bitwise_and(mixed * _HASH_MIX_1, _MASK_63)
    mixed = mixed ^ (mixed >> 27)
    mixed = torch.bitwise_and(mixed * _HASH_MIX_2, _MASK_63)
    mixed = mixed ^ (mixed >> 33)

    # Keep the high 53 bits so conversion to float64 is exact and always < 1.
    mantissa = mixed >> 10
    uniforms = mantissa.to(dtype=torch.float64) * (1.0 / (1 << 53))
    return uniforms.to(dtype=dtype)


def sample_categorical(
    probabilities: torch.Tensor,
    *,
    request_seeds: torch.Tensor,
    absolute_positions: torch.Tensor,
    domain: RNGDomain | str,
) -> torch.Tensor:
    """Sample categorical rows with stateless, domain-separated Gumbel noise."""

    if probabilities.ndim < 2 or probabilities.shape[-1] <= 0:
        raise ValueError("probabilities must have shape [..., vocab]")
    _require_probabilities("probabilities", probabilities)
    leading_shape = probabilities.shape[:-1]
    if request_seeds.shape != leading_shape:
        raise ValueError(
            f"request_seeds must have shape {leading_shape}, got "
            f"{tuple(request_seeds.shape)}"
        )
    if absolute_positions.shape != leading_shape:
        raise ValueError(
            f"absolute_positions must have shape {leading_shape}, got "
            f"{tuple(absolute_positions.shape)}"
        )
    if not (
        probabilities.device
        == request_seeds.device
        == absolute_positions.device
    ):
        raise ValueError("categorical inputs must share a device")
    _require_integer("request_seeds", request_seeds)
    _require_integer("absolute_positions", absolute_positions)

    vocab_size = probabilities.shape[-1]
    draw_indices = torch.arange(
        vocab_size,
        dtype=torch.int64,
        device=probabilities.device,
    )
    uniforms = stateless_uniform(
        request_seeds.unsqueeze(-1),
        absolute_positions.unsqueeze(-1),
        domain=domain,
        draw_indices=draw_indices,
        dtype=torch.float64,
    )
    tiny = torch.finfo(torch.float64).tiny
    epsilon = torch.finfo(torch.float64).eps
    uniforms = uniforms.clamp(min=tiny, max=1.0 - epsilon)
    gumbels = -torch.log(-torch.log(uniforms))
    scores = probabilities.to(dtype=torch.float64).log() + gumbels
    return scores.argmax(dim=-1).to(dtype=torch.int64)


def residual_distribution(
    target_probabilities: torch.Tensor,
    proposal_probabilities: torch.Tensor,
) -> torch.Tensor:
    """Normalize ``max(p-q, 0)`` and safely fall back to ``p`` at zero mass."""

    if target_probabilities.shape != proposal_probabilities.shape:
        raise ValueError("target and proposal probabilities must have the same shape")
    if target_probabilities.device != proposal_probabilities.device:
        raise ValueError("target and proposal probabilities must share a device")
    if target_probabilities.dtype != proposal_probabilities.dtype:
        raise ValueError("target and proposal probabilities must share a dtype")
    _require_probabilities("target_probabilities", target_probabilities)
    _require_probabilities("proposal_probabilities", proposal_probabilities)

    residual = (target_probabilities - proposal_probabilities).clamp_min(0)
    mass = residual.sum(dim=-1, keepdim=True)
    normalized = residual / mass.clamp_min(torch.finfo(residual.dtype).tiny)
    return torch.where(mass > 0, normalized, target_probabilities)


def _validate_drafts_and_target(
    draft_token_ids: torch.Tensor,
    target: torch.Tensor,
    *,
    target_name: str,
) -> tuple[int, int, int]:
    if draft_token_ids.ndim != 2:
        raise ValueError(
            "draft_token_ids must have shape [batch, draft_steps], got "
            f"{tuple(draft_token_ids.shape)}"
        )
    _require_integer("draft_token_ids", draft_token_ids)
    if target.ndim != 3:
        raise ValueError(
            f"{target_name} must have shape [batch, draft_steps + 1, vocab]"
        )
    batch_size, draft_steps = draft_token_ids.shape
    if target.shape[:2] != (batch_size, draft_steps + 1):
        raise ValueError(
            f"{target_name} must have shape "
            f"[{batch_size}, {draft_steps + 1}, vocab], got {tuple(target.shape)}"
        )
    vocab_size = target.shape[-1]
    if vocab_size <= 0:
        raise ValueError(f"{target_name} must have a non-empty vocabulary")
    if draft_token_ids.device != target.device:
        raise ValueError(f"draft_token_ids and {target_name} must share a device")
    if draft_token_ids.numel() and (
        int(draft_token_ids.min()) < 0
        or int(draft_token_ids.max()) >= vocab_size
    ):
        raise ValueError("draft_token_ids contain an id outside the target vocabulary")
    return batch_size, draft_steps, vocab_size


def _stop_mask(
    stop_token_ids: Sequence[int] | torch.Tensor | None,
    *,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    if stop_token_ids is None:
        return mask
    if isinstance(stop_token_ids, torch.Tensor):
        _require_integer("stop_token_ids", stop_token_ids)
        if stop_token_ids.ndim != 1:
            raise ValueError("stop_token_ids must be a 1D sequence")
        ids = stop_token_ids.to(device=device, dtype=torch.int64)
    else:
        ids = torch.tensor(
            tuple(int(token_id) for token_id in stop_token_ids),
            dtype=torch.int64,
            device=device,
        )
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= vocab_size):
        raise ValueError("stop_token_ids contain an id outside the target vocabulary")
    if ids.numel():
        mask[ids] = True
    return mask


def _empty_result(
    draft_token_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = draft_token_ids.shape[0]
    accepted = torch.full_like(draft_token_ids, -1, dtype=torch.int64)
    lengths = torch.zeros(
        batch_size,
        dtype=torch.int64,
        device=draft_token_ids.device,
    )
    replacement = torch.full(
        (batch_size,),
        -1,
        dtype=torch.int64,
        device=draft_token_ids.device,
    )
    has_replacement = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=draft_token_ids.device,
    )
    return accepted, lengths, replacement, has_replacement


def greedy_verify(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    *,
    stop_token_ids: Sequence[int] | torch.Tensor | None = None,
) -> VerificationResult:
    """Verify drafts in order against target argmax and stop at first mismatch."""

    batch_size, draft_steps, vocab_size = _validate_drafts_and_target(
        draft_token_ids,
        target_logits,
        target_name="target_logits",
    )
    if not target_logits.is_floating_point():
        raise ValueError("target_logits must use a floating-point dtype")
    if not bool(torch.isfinite(target_logits).all()):
        raise ValueError("target_logits must contain only finite values")

    stop_mask = _stop_mask(
        stop_token_ids,
        vocab_size=vocab_size,
        device=target_logits.device,
    )
    accepted, lengths, replacement, has_replacement = _empty_result(
        draft_token_ids
    )
    target_tokens = target_logits.argmax(dim=-1)
    active = torch.ones(batch_size, dtype=torch.bool, device=target_logits.device)

    for position in range(draft_steps):
        draft = draft_token_ids[:, position].to(dtype=torch.int64)
        target = target_tokens[:, position]
        matches = active & (draft == target)
        accepted[matches, position] = draft[matches]
        lengths[matches] += 1

        rejected = active & ~matches
        replacement[rejected] = target[rejected]
        has_replacement[rejected] = True

        accepted_stop = matches & stop_mask[draft]
        active = matches & ~accepted_stop

    if bool(active.any()):
        bonus = target_tokens[:, draft_steps]
        replacement[active] = bonus[active]
        has_replacement[active] = True

    return VerificationResult(
        accepted_token_ids=accepted,
        accepted_lengths=lengths,
        replacement_token_ids=replacement,
        has_replacement=has_replacement,
    )


def _materialize_proposal(
    proposal: torch.Tensor | SparseProposalDistribution,
    *,
    batch_size: int,
    draft_steps: int,
    vocab_size: int,
    target_probabilities: torch.Tensor,
) -> torch.Tensor:
    expected_full_shape = (batch_size, draft_steps, vocab_size)
    if isinstance(proposal, torch.Tensor):
        if proposal.shape != expected_full_shape:
            raise ValueError(
                f"proposal must have shape {expected_full_shape}, got "
                f"{tuple(proposal.shape)}"
            )
        if proposal.device != target_probabilities.device:
            raise ValueError("proposal and target_probabilities must share a device")
        if proposal.dtype != target_probabilities.dtype:
            raise ValueError("proposal and target_probabilities must share a dtype")
        _require_probabilities("proposal", proposal)
        return proposal

    candidate_ids = proposal.candidate_ids
    sparse_probabilities = proposal.probabilities
    if proposal.vocab_size != vocab_size:
        raise ValueError(
            f"sparse proposal vocab_size={proposal.vocab_size} does not match "
            f"target vocab_size={vocab_size}"
        )
    if candidate_ids.ndim != 3 or candidate_ids.shape != sparse_probabilities.shape:
        raise ValueError(
            "sparse proposal candidate_ids and probabilities must have the same "
            "[batch, draft_steps, top_k] shape"
        )
    if candidate_ids.shape[:2] != (batch_size, draft_steps):
        raise ValueError(
            "sparse proposal batch and draft dimensions must match draft_token_ids"
        )
    if candidate_ids.shape[-1] <= 0:
        raise ValueError("sparse proposal top_k must be positive")
    _require_integer("candidate_ids", candidate_ids)
    if not (
        candidate_ids.device
        == sparse_probabilities.device
        == target_probabilities.device
    ):
        raise ValueError("sparse proposal and target_probabilities must share a device")
    if sparse_probabilities.dtype != target_probabilities.dtype:
        raise ValueError(
            "sparse proposal and target_probabilities must share a dtype"
        )
    if candidate_ids.numel() and (
        int(candidate_ids.min()) < 0 or int(candidate_ids.max()) >= vocab_size
    ):
        raise ValueError("candidate_ids contain an id outside vocab_size")
    if candidate_ids.shape[-1] > 1:
        sorted_ids = candidate_ids.sort(dim=-1).values
        if bool((sorted_ids[..., 1:] == sorted_ids[..., :-1]).any()):
            raise ValueError("candidate_ids must be unique within each proposal row")
    _require_probabilities("proposal probabilities", sparse_probabilities)

    full = torch.zeros(
        expected_full_shape,
        dtype=target_probabilities.dtype,
        device=target_probabilities.device,
    )
    full.scatter_(
        -1,
        candidate_ids.to(dtype=torch.int64),
        sparse_probabilities,
    )
    return full


def stochastic_verify(
    draft_token_ids: torch.Tensor,
    target_probabilities: torch.Tensor,
    proposal: torch.Tensor | SparseProposalDistribution,
    *,
    request_seeds: torch.Tensor,
    absolute_positions: torch.Tensor,
    stop_token_ids: Sequence[int] | torch.Tensor | None = None,
) -> VerificationResult:
    """Perform lossless speculative rejection sampling.

    Each draft token is accepted with ``min(1, p(x) / q(x))``.  The first
    rejection is replaced from normalized ``max(p-q, 0)``; after full
    acceptance, the next target row supplies the bonus token.
    """

    batch_size, draft_steps, vocab_size = _validate_drafts_and_target(
        draft_token_ids,
        target_probabilities,
        target_name="target_probabilities",
    )
    _require_probabilities("target_probabilities", target_probabilities)
    proposal_probabilities = _materialize_proposal(
        proposal,
        batch_size=batch_size,
        draft_steps=draft_steps,
        vocab_size=vocab_size,
        target_probabilities=target_probabilities,
    )

    if request_seeds.shape != (batch_size,):
        raise ValueError(
            f"request_seeds must have shape [{batch_size}], got "
            f"{tuple(request_seeds.shape)}"
        )
    if absolute_positions.shape != (batch_size, draft_steps + 1):
        raise ValueError(
            "absolute_positions must have shape "
            f"[{batch_size}, {draft_steps + 1}], got "
            f"{tuple(absolute_positions.shape)}"
        )
    _require_integer("request_seeds", request_seeds)
    _require_integer("absolute_positions", absolute_positions)
    if not (
        request_seeds.device
        == absolute_positions.device
        == target_probabilities.device
    ):
        raise ValueError("verification probability and RNG inputs must share a device")
    if bool((absolute_positions < 0).any()):
        raise ValueError("absolute_positions cannot be negative")

    stop_mask = _stop_mask(
        stop_token_ids,
        vocab_size=vocab_size,
        device=target_probabilities.device,
    )
    accepted, lengths, replacement, has_replacement = _empty_result(
        draft_token_ids
    )
    active = torch.ones(
        batch_size,
        dtype=torch.bool,
        device=target_probabilities.device,
    )

    for position in range(draft_steps):
        draft = draft_token_ids[:, position].to(dtype=torch.int64)
        p_row = target_probabilities[:, position]
        q_row = proposal_probabilities[:, position]
        p_token = p_row.gather(-1, draft[:, None]).squeeze(-1)
        q_token = q_row.gather(-1, draft[:, None]).squeeze(-1)

        positive_q = q_token > 0
        ratio = torch.where(
            positive_q,
            p_token / q_token.clamp_min(torch.finfo(q_token.dtype).tiny),
            torch.where(
                p_token > 0,
                torch.ones_like(p_token),
                torch.zeros_like(p_token),
            ),
        ).clamp(max=1)
        uniforms = stateless_uniform(
            request_seeds,
            absolute_positions[:, position],
            domain=RNGDomain.TARGET_ACCEPTANCE,
            dtype=target_probabilities.dtype,
        )
        matches = active & (uniforms < ratio)
        accepted[matches, position] = draft[matches]
        lengths[matches] += 1

        rejected = active & ~matches
        residual = residual_distribution(p_row, q_row)
        sampled_replacement = sample_categorical(
            residual,
            request_seeds=request_seeds,
            absolute_positions=absolute_positions[:, position],
            domain=RNGDomain.TARGET_RESIDUAL,
        )
        replacement[rejected] = sampled_replacement[rejected]
        has_replacement[rejected] = True

        accepted_stop = matches & stop_mask[draft]
        active = matches & ~accepted_stop

    if bool(active.any()):
        bonus = sample_categorical(
            target_probabilities[:, draft_steps],
            request_seeds=request_seeds,
            absolute_positions=absolute_positions[:, draft_steps],
            domain=RNGDomain.TARGET_RESIDUAL,
        )
        replacement[active] = bonus[active]
        has_replacement[active] = True

    return VerificationResult(
        accepted_token_ids=accepted,
        accepted_lengths=lengths,
        replacement_token_ids=replacement,
        has_replacement=has_replacement,
    )


def verify_speculative(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    proposal: torch.Tensor | SparseProposalDistribution | None = None,
    *,
    temperature: float,
    request_seeds: torch.Tensor | None = None,
    absolute_positions: torch.Tensor | None = None,
    stop_token_ids: Sequence[int] | torch.Tensor | None = None,
) -> VerificationResult:
    """Dispatch temperature zero to greedy, otherwise verify normalized ``p``."""

    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if temperature == 0:
        return greedy_verify(
            draft_token_ids,
            target_logits,
            stop_token_ids=stop_token_ids,
        )
    if proposal is None:
        raise ValueError("proposal is required when temperature is positive")
    if request_seeds is None or absolute_positions is None:
        raise ValueError(
            "request_seeds and absolute_positions are required when temperature "
            "is positive"
        )
    if not target_logits.is_floating_point():
        raise ValueError("target_logits must use a floating-point dtype")
    if target_logits.dtype not in _PROBABILITY_DTYPES:
        raise ValueError("target_logits must use float32 or float64")
    if not bool(torch.isfinite(target_logits).all()):
        raise ValueError("target_logits must contain only finite values")

    target_probabilities = torch.softmax(target_logits / temperature, dim=-1)
    return stochastic_verify(
        draft_token_ids,
        target_probabilities,
        proposal,
        request_seeds=request_seeds,
        absolute_positions=absolute_positions,
        stop_token_ids=stop_token_ids,
    )


__all__ = [
    "RNGDomain",
    "SparseProposalDistribution",
    "VerificationResult",
    "greedy_verify",
    "residual_distribution",
    "sample_categorical",
    "stateless_uniform",
    "stochastic_verify",
    "verify_speculative",
]

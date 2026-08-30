"""Production eager DFlash2 scheduler adapter.

This is intentionally a correctness-first vertical slice.  It keeps one explicit,
request-local last-2048 target-feature context and executes speculative requests
sequentially on the target engine stream.  The optimized paged draft-KV and CUDA-graph
paths can replace this adapter later without changing the transaction/publication
contract.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from freetoken.utils import init_logger

DFLASH2_BLOCK_SIZE = 8
DFLASH2_PROPOSAL_COUNT = DFLASH2_BLOCK_SIZE - 1
DFLASH2_CONTEXT_TOKENS = 2048
DFLASH2_CIRCUIT_BREAKER_THRESHOLD = 3

logger = init_logger(__name__)


@dataclass(frozen=True)
class DFlash2Commit:
    """One verified output block.

    ``output_tokens`` is accepted proposals followed by exactly one target
    replacement/bonus, except when an accepted stop token intentionally suppresses
    replacement. ``replay_input_tokens`` is the equally-sized target input prefix
    whose KV/GDN state reaches the last published token's predecessor.
    """

    accepted_proposals: int
    output_tokens: torch.Tensor
    replay_input_tokens: torch.Tensor
    replacement_or_bonus: int | None

    @property
    def state_tokens(self) -> int:
        return int(self.replay_input_tokens.numel())


def _row_proposal(
    candidate_ids: torch.Tensor | None,
    proposal_probabilities: torch.Tensor | None,
    row: int,
    *,
    vocab_size: int,
):
    if candidate_ids is None and proposal_probabilities is None:
        return None
    if candidate_ids is None or proposal_probabilities is None:
        raise ValueError("candidate_ids and proposal_probabilities must be supplied together")
    from freetoken.speculative.verification import SparseProposalDistribution

    return SparseProposalDistribution(
        candidate_ids=candidate_ids[row : row + 1],
        probabilities=proposal_probabilities[row : row + 1].float(),
        vocab_size=vocab_size,
    )


def resolve_verified_block(
    *,
    anchor_token_ids: torch.Tensor,
    proposal_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    request_seeds: torch.Tensor,
    absolute_positions: torch.Tensor,
    candidate_ids: torch.Tensor | None = None,
    proposal_probabilities: torch.Tensor | None = None,
    stop_token_ids: Sequence[int] | torch.Tensor | None = None,
) -> tuple[DFlash2Commit, ...]:
    """Verify seven proposals against eight target rows and retain replacement/bonus."""

    from freetoken.speculative.verification import verify_speculative

    if proposal_token_ids.ndim != 2:
        raise ValueError("proposal_token_ids must have shape [batch, 7]")
    batch_size, proposal_count = proposal_token_ids.shape
    if proposal_count != DFLASH2_PROPOSAL_COUNT:
        raise ValueError(
            f"DFlash2 block size {DFLASH2_BLOCK_SIZE} requires exactly "
            f"{DFLASH2_PROPOSAL_COUNT} proposals, got {proposal_count}"
        )
    expected_logits = (batch_size, DFLASH2_BLOCK_SIZE)
    if target_logits.ndim != 3 or target_logits.shape[:2] != expected_logits:
        raise ValueError(
            "target_logits must have shape "
            f"[batch, block_size={DFLASH2_BLOCK_SIZE}, vocab]"
        )
    if anchor_token_ids.shape != (batch_size,):
        raise ValueError(f"anchor_token_ids must have shape [{batch_size}]")
    if temperatures.shape != (batch_size,):
        raise ValueError(f"temperatures must have shape [{batch_size}]")
    if request_seeds.shape != (batch_size,):
        raise ValueError(f"request_seeds must have shape [{batch_size}]")
    if absolute_positions.shape != (batch_size, DFLASH2_BLOCK_SIZE):
        raise ValueError(
            f"absolute_positions must have shape [{batch_size}, {DFLASH2_BLOCK_SIZE}]"
        )

    commits: list[DFlash2Commit] = []
    vocab_size = int(target_logits.shape[-1])
    for row in range(batch_size):
        temperature = float(temperatures[row].item())
        proposal = _row_proposal(
            candidate_ids,
            proposal_probabilities,
            row,
            vocab_size=vocab_size,
        )
        verified = verify_speculative(
            proposal_token_ids[row : row + 1],
            target_logits[row : row + 1].float(),
            proposal,
            temperature=temperature,
            request_seeds=request_seeds[row : row + 1],
            absolute_positions=absolute_positions[row : row + 1],
            stop_token_ids=stop_token_ids,
        )
        accepted_count = int(verified.accepted_lengths[0].item())
        accepted = verified.accepted_token_ids[0, :accepted_count].to(torch.int64)
        has_replacement = bool(verified.has_replacement[0].item())
        replacement = (
            verified.replacement_token_ids[0:1].to(torch.int64)
            if has_replacement
            else accepted[:0]
        )
        output = torch.cat((accepted, replacement))
        if output.numel() == 0:
            raise RuntimeError("DFlash2 verification produced no committed output token")

        # Target verification inputs are [anchor, proposal0, ...].  Retaining the
        # first len(output) rows advances KV/GDN to the predecessor of the final
        # published output token, including the full-accept bonus case.
        inputs = torch.cat(
            (
                anchor_token_ids[row : row + 1].to(torch.int64),
                proposal_token_ids[row, : max(0, int(output.numel()) - 1)].to(torch.int64),
            )
        )
        if inputs.numel() != output.numel():
            raise RuntimeError("DFlash2 output/state prefix lengths diverged")
        commits.append(
            DFlash2Commit(
                accepted_proposals=accepted_count,
                output_tokens=output,
                replay_input_tokens=inputs,
                replacement_or_bonus=(
                    int(verified.replacement_token_ids[0].item())
                    if has_replacement
                    else None
                ),
            )
        )
    return tuple(commits)


@dataclass(frozen=True)
class DFlash2Context:
    hidden_states: tuple[torch.Tensor, ...]
    positions: torch.Tensor


def _normalize_context(
    hidden_states: Sequence[torch.Tensor],
    positions: torch.Tensor,
) -> DFlash2Context:
    hidden = tuple(hidden_states)
    if len(hidden) != 5:
        raise ValueError(f"DFlash2 context requires five target hidden tensors, got {len(hidden)}")
    normalized: list[torch.Tensor] = []
    token_count: int | None = None
    for tensor in hidden:
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 3 or tensor.shape[0] != 1:
            raise ValueError("each DFlash2 context tensor must have shape [1, tokens, hidden]")
        if token_count is None:
            token_count = int(tensor.shape[1])
        elif tensor.shape[1] != token_count:
            raise ValueError("DFlash2 target hidden tensors must share a token dimension")
        normalized.append(tensor.detach().clone())
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    if positions.shape != (1, token_count or 0):
        raise ValueError(
            f"DFlash2 context positions must have shape {(1, token_count or 0)}, "
            f"got {tuple(positions.shape)}"
        )
    return DFlash2Context(tuple(normalized), positions.detach().clone().to(torch.int64))


class DFlash2TentativePrefixResource:
    """Concrete draft context transaction used by SpeculativeStateTransaction."""

    def __init__(
        self,
        store: "DFlash2ContextStore",
        request_id: int,
        expected_tokens: int,
    ) -> None:
        self._store = store
        self.request_id = request_id
        self.expected_tokens = expected_tokens
        self._before = store._contexts.get(request_id)
        self._staged: DFlash2Context | None = None
        self._committed = False
        self._closed = False

    def stage(
        self,
        hidden_states: Sequence[torch.Tensor],
        positions: torch.Tensor,
    ) -> None:
        if self._closed or self._staged is not None:
            raise RuntimeError("DFlash2 tentative context is closed or already staged")
        context = _normalize_context(hidden_states, positions)
        if context.positions.shape[1] != self.expected_tokens:
            raise ValueError(
                f"expected {self.expected_tokens} tentative context tokens, "
                f"got {context.positions.shape[1]}"
            )
        self._staged = context

    def commit_prefix(self, accepted_tokens: int) -> None:
        if self._closed or self._staged is None:
            raise RuntimeError("DFlash2 tentative context has not been staged")
        if not 1 <= accepted_tokens <= self.expected_tokens:
            raise ValueError(
                f"accepted draft context must be 1..{self.expected_tokens}, got {accepted_tokens}"
            )
        prefix = DFlash2Context(
            tuple(tensor[:, :accepted_tokens] for tensor in self._staged.hidden_states),
            self._staged.positions[:, :accepted_tokens],
        )
        self._store._append(self.request_id, prefix)
        self._committed = True

    def finalize(self) -> None:
        if self._closed:
            return
        if not self._committed:
            raise RuntimeError("cannot finalize an uncommitted DFlash2 context")
        self._closed = True
        self._store._active.pop(self.request_id, None)

    def abort(self) -> None:
        if self._closed:
            return
        if self._committed:
            if self._before is None:
                self._store._contexts.pop(self.request_id, None)
            else:
                self._store._contexts[self.request_id] = self._before
        self._closed = True
        self._store._active.pop(self.request_id, None)


class DFlash2ContextStore:
    """Request-local eager target-feature context with a fixed last-N bound."""

    def __init__(self, max_context_tokens: int = DFLASH2_CONTEXT_TOKENS) -> None:
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive")
        self.max_context_tokens = int(max_context_tokens)
        self._contexts: dict[int, DFlash2Context] = {}
        self._active: dict[int, DFlash2TentativePrefixResource] = {}

    def has_context(self, request_id: int) -> bool:
        return request_id in self._contexts

    def get(self, request_id: int) -> DFlash2Context:
        try:
            return self._contexts[request_id]
        except KeyError:
            raise RuntimeError(f"request {request_id} has no DFlash2 target context") from None

    def _append(self, request_id: int, context: DFlash2Context) -> None:
        current = self._contexts.get(request_id)
        if current is None:
            hidden = context.hidden_states
            positions = context.positions
        else:
            hidden = tuple(
                torch.cat((old, new), dim=1)
                for old, new in zip(current.hidden_states, context.hidden_states, strict=True)
            )
            positions = torch.cat((current.positions, context.positions), dim=1)
        start = max(0, int(positions.shape[1]) - self.max_context_tokens)
        self._contexts[request_id] = DFlash2Context(
            tuple(tensor[:, start:].detach().clone() for tensor in hidden),
            positions[:, start:].detach().clone(),
        )

    def append_committed(
        self,
        request_id: int,
        hidden_states: Sequence[torch.Tensor],
        positions: torch.Tensor,
    ) -> None:
        if request_id in self._active:
            raise RuntimeError(f"request {request_id} has an active DFlash2 context transaction")
        self._append(request_id, _normalize_context(hidden_states, positions))

    def begin_tentative(
        self, request_id: int, *, expected_tokens: int
    ) -> DFlash2TentativePrefixResource:
        if request_id in self._active:
            raise RuntimeError(f"request {request_id} already has a tentative DFlash2 context")
        resource = DFlash2TentativePrefixResource(self, request_id, expected_tokens)
        self._active[request_id] = resource
        return resource

    def release(self, request_id: int) -> None:
        resource = self._active.get(request_id)
        if resource is not None:
            resource.abort()
        self._contexts.pop(request_id, None)

    @property
    def has_active_transactions(self) -> bool:
        return bool(self._active)


class DFlash2Metrics:
    """Aggregate-only scheduler metrics; token values and request IDs are never retained."""

    def __init__(self) -> None:
        self.draft_cycles = 0
        self.drafted_token_count = 0
        self.accepted_token_count = 0
        self.rejected_token_count = 0
        self.fallback_reasons: Counter[str] = Counter()
        self.state_rollback_count = 0
        self.replay_count = 0

    def record_commit(self, commit: DFlash2Commit, *, replayed: bool) -> None:
        self.draft_cycles += 1
        self.drafted_token_count += DFLASH2_PROPOSAL_COUNT
        self.accepted_token_count += commit.accepted_proposals
        self.rejected_token_count += DFLASH2_PROPOSAL_COUNT - commit.accepted_proposals
        if commit.accepted_proposals < DFLASH2_PROPOSAL_COUNT:
            self.state_rollback_count += 1
        if replayed:
            self.replay_count += 1

    def record_fallback(self, reason: str) -> None:
        self.fallback_reasons[reason] += 1

    def snapshot(self) -> dict[str, object]:
        drafted = self.drafted_token_count
        accepted = self.accepted_token_count
        cycles = self.draft_cycles
        return {
            "draft_cycles": cycles,
            "drafted_token_count": drafted,
            "accepted_token_count": accepted,
            "rejected_token_count": self.rejected_token_count,
            "acceptance_rate": accepted / drafted if drafted else 0.0,
            "mean_accepted_length": accepted / cycles if cycles else 0.0,
            "fallback_count": sum(self.fallback_reasons.values()),
            "fallback_reasons": dict(sorted(self.fallback_reasons.items())),
            "state_rollback_count": self.state_rollback_count,
            "replay_count": self.replay_count,
        }


@dataclass(frozen=True)
class DFlash2BatchForwardOutput:
    """Variable-length output consumed by Scheduler._process_last_data."""

    token_rows_cpu: tuple[torch.Tensor, ...]
    host_committed: tuple[bool, ...]
    copy_done_event: Any


class DFlash2EagerRuntime:
    """Sequential request-local DRAFT→VERIFY→REPLAY→PUBLISH executor."""

    def __init__(
        self,
        *,
        engine: Any,
        cache_manager: Any,
        token_pool: torch.Tensor,
        config: Any,
        eos_token_ids: Sequence[int],
        target_forward: Callable[..., tuple[torch.Tensor, tuple[torch.Tensor, ...]]],
        target_only_forward: Callable[[Any], Any],
    ) -> None:
        self.engine = engine
        self.cache_manager = cache_manager
        self.token_pool = token_pool
        self.config = config
        self.eos_token_ids = tuple(int(token) for token in eos_token_ids)
        self.target_forward = target_forward
        self.target_only_forward = target_only_forward
        self.contexts = DFlash2ContextStore()
        self.metrics = DFlash2Metrics()
        self._target_only_requests: set[int] = set()
        self._active_transactions: dict[int, Any] = {}
        self._consecutive_runtime_failures = 0
        self._circuit_open = False

    def capture_prefill(
        self,
        batch: Any,
        hidden_states: Sequence[torch.Tensor],
        positions: torch.Tensor,
        lengths: Sequence[int],
    ) -> None:
        offset = 0
        for req, length in zip(batch.reqs, lengths, strict=True):
            end = offset + int(length)
            req_positions = positions[offset:end].view(1, -1)
            if (
                not self.contexts.has_context(req.uid)
                and req_positions.numel()
                and int(req_positions[0, 0].item()) != 0
            ):
                self.mark_target_only(req.uid, "prefix_cache_context_miss")
            elif req.uid not in self._target_only_requests:
                self.contexts.append_committed(
                    req.uid,
                    tuple(tensor[offset:end].unsqueeze(0) for tensor in hidden_states),
                    req_positions,
                )
            offset = end
        if offset != int(positions.numel()):
            raise RuntimeError("DFlash2 prefill capture lengths do not partition positions")

    def mark_target_only(self, request_id: int, reason: str) -> None:
        if request_id not in self._target_only_requests:
            self.metrics.record_fallback(reason)
        self._target_only_requests.add(request_id)
        self.contexts.release(request_id)

    def cancel(self, request_id: int) -> None:
        transaction = self._active_transactions.pop(request_id, None)
        if transaction is not None:
            transaction.abort()
        self.contexts.release(request_id)
        self._target_only_requests.discard(request_id)

    def release(self, request_id: int) -> None:
        if request_id in self._active_transactions:
            raise RuntimeError("cannot release a request with an active DFlash2 transaction")
        self.contexts.release(request_id)
        self._target_only_requests.discard(request_id)

    @property
    def has_active_transactions(self) -> bool:
        return bool(self._active_transactions) or self.contexts.has_active_transactions

    def active_transaction(self, request_id: int):
        return self._active_transactions.get(request_id)

    def metrics_snapshot(self) -> dict[str, object]:
        return self.metrics.snapshot()

    def before_cache_rebuild(self) -> None:
        if self.has_active_transactions:
            raise RuntimeError("cannot rebuild cache with active DFlash2 transactions")
        for request_id in tuple(self.contexts._contexts):
            self.mark_target_only(request_id, "cache_rebuild")

    def _fallback_reason(self, req: Any) -> str | None:
        if self._circuit_open:
            return "circuit_open"
        if req.uid in self._target_only_requests:
            return "request_target_only"
        if req.sampling_params.stop_strs:
            return "stop_string"
        if req.max_device_len - req.committed_len < DFLASH2_BLOCK_SIZE:
            return "remaining_tokens"
        if not self.contexts.has_context(req.uid):
            return "missing_context"
        required = DFLASH2_BLOCK_SIZE + int(self.config.speculative_capacity_reserve)
        if self.cache_manager.available_size < required:
            return "capacity_reserve"
        pool = self.engine.linear_state_pool
        if pool is not None and pool.num_free_slots < 1:
            return "linear_state_capacity"
        return None

    def _record_target_only(self, req: Any, reason: str) -> Any:
        self.mark_target_only(req.uid, reason)
        return self.target_only_forward(req)

    def _target_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        target = self.engine.model
        embedding = getattr(getattr(target, "model", None), "embed_tokens", None)
        embedding_weight = getattr(embedding, "weight", None)
        lm_head_weight = getattr(getattr(target, "lm_head", None), "weight", None)
        if embedding_weight is None or lm_head_weight is None:
            raise RuntimeError(
                "DFlash2 eager mode requires dense target embedding and lm_head weights"
            )
        return embedding_weight, lm_head_weight

    def _draft(self, req: Any):
        from freetoken.speculative.dflash2 import build_anchor_mask_inputs
        from freetoken.speculative.verification import RNGDomain, stateless_uniform

        draft_model = self.engine.dflash2_draft_model
        args = draft_model._config.dflash2_args
        device = self.engine.device
        anchor = req.input_ids[-1:].to(device=device, dtype=torch.int64)
        prefix = torch.tensor([req.cached_len], device=device, dtype=torch.int64)
        block = build_anchor_mask_inputs(
            anchor,
            prefix,
            block_size=DFLASH2_BLOCK_SIZE,
            mask_token_id=args.mask_token_id,
            vocab_size=args.vocab_size,
            max_position=args.max_position,
        )
        absolute = torch.arange(
            req.committed_len,
            req.committed_len + DFLASH2_PROPOSAL_COUNT,
            device=device,
            dtype=torch.int64,
        ).view(1, -1)
        seed = torch.tensor([req.uid], device=device, dtype=torch.int64)
        uniforms = (
            stateless_uniform(
                seed[:, None],
                absolute,
                domain=RNGDomain.DRAFT_PROPOSAL,
            )
            if req.sampling_params.temperature > 0
            else None
        )
        context = self.contexts.get(req.uid)
        embedding_weight, lm_head_weight = self._target_weights()
        return draft_model.forward(
            block.input_ids,
            block.positions,
            target_hidden_states=context.hidden_states,
            target_positions=context.positions.to(device),
            embedding_weight=embedding_weight,
            lm_head_weight=lm_head_weight,
            temperature=req.sampling_params.temperature,
            uniforms=uniforms,
        )

    def _run_speculative(self, req: Any) -> tuple[torch.Tensor, bool]:
        from freetoken.scheduler.transaction import SpeculativeStateTransaction

        draft_output = self._draft(req)
        proposals = draft_output.token_ids.to(torch.int64)
        if proposals.shape != (1, DFLASH2_PROPOSAL_COUNT):
            raise RuntimeError(
                f"DFlash2 draft returned {tuple(proposals.shape)}, expected "
                f"(1, {DFLASH2_PROPOSAL_COUNT})"
            )
        device = self.engine.device
        anchor = req.input_ids[-1:].to(device=device, dtype=torch.int64)
        verify_inputs = torch.cat((anchor.view(1, 1), proposals), dim=1)
        positions = torch.arange(
            req.cached_len,
            req.cached_len + DFLASH2_BLOCK_SIZE,
            device=device,
            dtype=torch.int64,
        ).view(1, -1)
        draft_resource = self.contexts.begin_tentative(
            req.uid, expected_tokens=DFLASH2_BLOCK_SIZE
        )
        transaction = SpeculativeStateTransaction.begin_dflash2(
            req=req,
            verify_token_count=DFLASH2_BLOCK_SIZE,
            target_cache=self.cache_manager,
            linear_state_pool=self.engine.linear_state_pool,
            draft_kv=draft_resource,
        )
        self._active_transactions[req.uid] = transaction
        committed = False
        try:
            logits, hidden = self.target_forward(
                req=req,
                input_ids=verify_inputs.flatten(),
                positions=positions.flatten(),
                phase="verify",
            )
            draft_resource.stage(
                tuple(tensor.view(1, DFLASH2_BLOCK_SIZE, -1) for tensor in hidden),
                positions,
            )
            absolute_positions = torch.arange(
                req.committed_len,
                req.committed_len + DFLASH2_BLOCK_SIZE,
                device=device,
                dtype=torch.int64,
            ).view(1, -1)
            commit = resolve_verified_block(
                anchor_token_ids=anchor,
                proposal_token_ids=proposals,
                target_logits=logits.view(1, DFLASH2_BLOCK_SIZE, -1),
                temperatures=torch.tensor(
                    [req.sampling_params.temperature],
                    device=device,
                    dtype=torch.float32,
                ),
                request_seeds=torch.tensor([req.uid], device=device, dtype=torch.int64),
                absolute_positions=absolute_positions,
                candidate_ids=draft_output.candidate_ids,
                proposal_probabilities=draft_output.q,
                stop_token_ids=(
                    None if req.sampling_params.ignore_eos else self.eos_token_ids
                ),
            )[0]
            remaining = max(
                0,
                req.sampling_params.max_tokens
                - (
                    req.committed_len
                    - (req.max_device_len - req.output_len)
                ),
            )
            output_tokens = commit.output_tokens[:remaining]
            replay_inputs = commit.replay_input_tokens[: int(output_tokens.numel())]
            if (
                not req.sampling_params.ignore_eos
                and self.eos_token_ids
                and output_tokens.numel()
            ):
                eos_ids = torch.as_tensor(
                    self.eos_token_ids,
                    dtype=output_tokens.dtype,
                    device=output_tokens.device,
                )
                eos_positions = torch.nonzero(
                    (output_tokens[:, None] == eos_ids[None, :]).any(dim=-1)
                ).flatten()
                if eos_positions.numel():
                    keep = int(eos_positions[0].item()) + 1
                    output_tokens = output_tokens[:keep]
                    replay_inputs = replay_inputs[:keep]
            if output_tokens.numel() == 0:
                transaction.abort()
                return output_tokens.to("cpu", dtype=req.input_ids.dtype), True
            result = transaction.resolve_dflash2(
                output_tokens=output_tokens.to("cpu", dtype=req.input_ids.dtype),
                replay_input_tokens=replay_inputs.to("cpu", dtype=req.input_ids.dtype),
            )
            replayed = False
            if result.replay_required:
                self.target_forward(
                    req=req,
                    input_ids=replay_inputs.to(device),
                    positions=positions.flatten()[: int(replay_inputs.numel())],
                    phase="replay",
                )
                result = transaction.commit_replay(
                    replayed_tokens=int(replay_inputs.numel())
                )
                replayed = True
            committed = True
            output_cpu = result.publishable_tokens.to("cpu", dtype=req.input_ids.dtype)
            output_start = req.committed_len - int(output_cpu.numel())
            self.token_pool[
                req.table_idx, output_start : output_start + int(output_cpu.numel())
            ].copy_(output_cpu.to(self.token_pool.device), non_blocking=True)
            self.metrics.record_commit(commit, replayed=replayed)
            return output_cpu, True
        except Exception:
            if not committed and not transaction.target_kv.adopted:
                transaction.abort()
            else:
                raise RuntimeError(
                    "DFlash2 failed after transaction commit; target-only fallback is unsafe"
                )
            raise
        finally:
            self._active_transactions.pop(req.uid, None)

    def forward(self, batch: Any) -> DFlash2BatchForwardOutput:
        rows: list[torch.Tensor] = []
        host_committed: list[bool] = []
        last_event = None
        for req in batch.reqs:
            reason = self._fallback_reason(req)
            if reason is not None:
                output = self._record_target_only(req, reason)
                rows.append(output.next_tokens_cpu[:1])
                host_committed.append(False)
                last_event = output.copy_done_event
                continue
            try:
                row, is_committed = self._run_speculative(req)
            except Exception as error:
                if self.config.speculative_fallback_policy == "raise":
                    raise
                # _run_speculative rolls every pre-commit resource back. If a
                # post-commit fault occurs it raises the explicit unsafe marker and
                # must never enter this continuation.
                if "after transaction commit" in str(error):
                    raise
                logger.warning_rank0(
                    "DFlash2 request-local execution failed before commit "
                    "(%s: %s); falling back to target-only serving",
                    type(error).__name__,
                    error,
                )
                self._consecutive_runtime_failures += 1
                if (
                    self._consecutive_runtime_failures
                    >= DFLASH2_CIRCUIT_BREAKER_THRESHOLD
                ):
                    self._circuit_open = True
                    logger.warning_rank0(
                        "DFlash2 circuit breaker opened after %d consecutive "
                        "pre-commit runtime failures",
                        self._consecutive_runtime_failures,
                    )
                output = self._record_target_only(req, "runtime_error")
                rows.append(output.next_tokens_cpu[:1])
                host_committed.append(False)
                last_event = output.copy_done_event
            else:
                self._consecutive_runtime_failures = 0
                rows.append(row)
                host_committed.append(is_committed)
        if self.engine.device.type == "cuda":
            last_event = torch.cuda.Event()
            last_event.record(self.engine.stream)
        return DFlash2BatchForwardOutput(tuple(rows), tuple(host_committed), last_event)


__all__ = [
    "DFLASH2_BLOCK_SIZE",
    "DFLASH2_CIRCUIT_BREAKER_THRESHOLD",
    "DFLASH2_CONTEXT_TOKENS",
    "DFLASH2_PROPOSAL_COUNT",
    "DFlash2BatchForwardOutput",
    "DFlash2Commit",
    "DFlash2Context",
    "DFlash2ContextStore",
    "DFlash2EagerRuntime",
    "DFlash2Metrics",
    "DFlash2TentativePrefixResource",
    "resolve_verified_block",
]

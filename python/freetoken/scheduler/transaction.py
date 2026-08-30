from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from freetoken.core import Req
from freetoken.kvcache.linear_state_pool import (
    LinearStatePool,
    LinearStateTransaction,
)

from .cache import CacheManager, TentativeKVTransaction


class TentativePrefixResource(Protocol):
    """Optional draft-side resource participating in the same accepted-prefix decision."""

    def commit_prefix(self, accepted_tokens: int) -> None: ...

    def abort(self) -> None: ...


@dataclass(frozen=True)
class VerificationResult:
    """Scheduler-visible verification decision.

    ``publishable_tokens`` is deliberately empty while replay_required is true. This enforces
    the central invariant: no token stream is emitted until target KV, draft KV, GDN state, and
    request token lengths describe the same accepted prefix.
    """

    accepted_tokens: int
    state_start_len: int
    state_end_len: int
    replay_required: bool
    replay_tokens: torch.Tensor
    publishable_tokens: torch.Tensor


class SpeculativeStateTransaction:
    """Coordinate tentative request tokens, target KV, optional draft KV, and GDN state.

    Qwen GDN verification snapshots live conv+recurrent state before verify. A full block accept
    keeps the advanced live state. Any partial accept restores the snapshot and returns an
    explicit replay-required result; the scheduler must replay only ``replay_tokens`` and call
    ``commit_replay`` before sending output. Per-token optimized GDN commit is intentionally not
    claimed by this correctness path.
    """

    def __init__(
        self,
        *,
        req: Req,
        candidate_tokens: torch.Tensor,
        state_start_len: int,
        target_cache: CacheManager,
        target_kv: TentativeKVTransaction,
        linear_state_pool: LinearStatePool | None,
        linear_state: LinearStateTransaction | None,
        draft_kv: TentativePrefixResource | None,
        dflash2_mode: bool = False,
        verify_token_count: int | None = None,
    ) -> None:
        self.req = req
        self.candidate_tokens = candidate_tokens
        self.state_start_len = state_start_len
        self.target_cache = target_cache
        self.target_kv = target_kv
        self.linear_state_pool = linear_state_pool
        self.linear_state = linear_state
        self.draft_kv = draft_kv
        self.dflash2_mode = dflash2_mode
        self.verify_token_count = verify_token_count
        self._pending_replay: int | None = None
        self._pending_output_tokens: torch.Tensor | None = None
        self._result: VerificationResult | None = None

    @classmethod
    def begin(
        cls,
        *,
        req: Req,
        candidate_tokens: torch.Tensor,
        state_start_len: int,
        target_cache: CacheManager,
        linear_state_pool: LinearStatePool | None = None,
        draft_kv: TentativePrefixResource | None = None,
    ) -> SpeculativeStateTransaction:
        """Stage every rollback resource before the tentative verify may run."""
        if state_start_len < 0:
            raise ValueError(f"state_start_len must be non-negative, got {state_start_len}")
        if state_start_len != req.committed_len:
            raise ValueError(
                f"state_start_len {state_start_len} != request committed_len "
                f"{req.committed_len}"
            )
        candidates = candidate_tokens.clone()
        target_kv = None
        linear_state = None
        req.stage_tentative(candidates)
        try:
            target_kv = target_cache.begin_tentative_kv(
                req,
                start_len=state_start_len,
                token_count=int(candidates.numel()),
            )
            if linear_state_pool is not None:
                if req.linear_slot_idx is None:
                    raise RuntimeError("GDN verification requires req.linear_slot_idx")
                linear_state = linear_state_pool.begin_transaction(req.linear_slot_idx)
        except Exception:
            if linear_state is not None:
                linear_state_pool.abort_transaction(linear_state)
            if target_kv is not None:
                target_cache.release_tentative_kv(target_kv)
            req.abort_tentative()
            if draft_kv is not None:
                draft_kv.abort()
            raise
        return cls(
            req=req,
            candidate_tokens=candidates,
            state_start_len=state_start_len,
            target_cache=target_cache,
            target_kv=target_kv,
            linear_state_pool=linear_state_pool,
            linear_state=linear_state,
            draft_kv=draft_kv,
        )

    @classmethod
    def begin_dflash2(
        cls,
        *,
        req: Req,
        verify_token_count: int,
        target_cache: CacheManager,
        linear_state_pool: LinearStatePool | None = None,
        draft_kv: TentativePrefixResource | None = None,
    ) -> SpeculativeStateTransaction:
        """Snapshot every state before an anchor+proposal target verification.

        Unlike the legacy candidate-prefix transaction, DFlash2 does not know the
        publishable block until verification supplies its replacement/bonus. Request
        tokens are therefore staged by ``resolve_dflash2`` after the target forward,
        while target KV and GDN rollback resources are acquired here beforehand.
        """
        if verify_token_count != 8:
            raise ValueError(
                f"DFlash2 verify_token_count must be the fixed block size 8, "
                f"got {verify_token_count}"
            )
        state_start_len = req.cached_len
        if req.committed_len != state_start_len + 1:
            raise ValueError(
                "DFlash2 requires one unprocessed anchor: "
                f"committed_len={req.committed_len}, cached_len={state_start_len}"
            )
        target_kv = None
        linear_state = None
        try:
            target_kv = target_cache.begin_tentative_kv(
                req,
                start_len=state_start_len,
                token_count=verify_token_count,
            )
            if linear_state_pool is not None:
                if req.linear_slot_idx is None:
                    raise RuntimeError("GDN verification requires req.linear_slot_idx")
                # This snapshot is deliberately taken before the verify callback can
                # launch a kernel that mutates the live recurrent state.
                linear_state = linear_state_pool.begin_transaction(req.linear_slot_idx)
        except Exception:
            if linear_state is not None:
                linear_state_pool.abort_transaction(linear_state)
            if target_kv is not None:
                target_cache.release_tentative_kv(target_kv)
            if draft_kv is not None:
                draft_kv.abort()
            raise
        return cls(
            req=req,
            candidate_tokens=req.input_ids[:0].clone(),
            state_start_len=state_start_len,
            target_cache=target_cache,
            target_kv=target_kv,
            linear_state_pool=linear_state_pool,
            linear_state=linear_state,
            draft_kv=draft_kv,
            dflash2_mode=True,
            verify_token_count=verify_token_count,
        )

    def resolve(self, *, accepted_tokens: int) -> VerificationResult:
        """Apply one verifier decision without exposing unsafe partial-accept tokens."""
        if self._result is not None or self._pending_replay is not None:
            raise RuntimeError("speculative transaction is already resolved")
        verified_tokens = int(self.candidate_tokens.numel())
        if not 0 <= accepted_tokens <= verified_tokens:
            raise ValueError(
                f"accepted token count must be 0..{verified_tokens}, got {accepted_tokens}"
            )

        if accepted_tokens == 0:
            if self.linear_state is not None:
                self.linear_state_pool.resolve_transaction(
                    self.linear_state, accepted_tokens=0, verified_tokens=verified_tokens
                )
            self.target_cache.abort_tentative_kv(self.target_kv)
            if self.draft_kv is not None:
                self.draft_kv.abort()
            self.req.abort_tentative()
            self._result = self._make_result(0, replay_required=False, publish=False)
            return self._result

        try:
            self.target_cache.commit_tentative_kv(
                self.target_kv, accepted_tokens=accepted_tokens
            )
            if self.draft_kv is not None:
                self.draft_kv.commit_prefix(accepted_tokens)
            linear_result = (
                self.linear_state_pool.resolve_transaction(
                    self.linear_state,
                    accepted_tokens=accepted_tokens,
                    verified_tokens=verified_tokens,
                )
                if self.linear_state is not None
                else None
            )
        except Exception:
            self.target_cache.release_tentative_kv(self.target_kv)
            if self.linear_state is not None and self.linear_state.active:
                self.linear_state_pool.abort_transaction(self.linear_state)
            self.req.abort_tentative()
            if self.draft_kv is not None:
                self.draft_kv.abort()
            raise

        replay_required = bool(linear_result and linear_result.replay_required)
        if replay_required:
            self._pending_replay = accepted_tokens
            return self._make_result(
                accepted_tokens, replay_required=True, publish=False
            )

        self.target_cache.adopt_tentative_kv(self.target_kv)
        self.req.commit_tentative(accepted_tokens)
        self._result = self._make_result(
            accepted_tokens, replay_required=False, publish=True
        )
        return self._result

    def resolve_dflash2(
        self,
        *,
        output_tokens: torch.Tensor,
        replay_input_tokens: torch.Tensor,
    ) -> VerificationResult:
        """Resolve a DFlash2 block without dropping its replacement/bonus token."""
        if not self.dflash2_mode:
            raise RuntimeError("resolve_dflash2 requires a DFlash2 transaction")
        if self._result is not None or self._pending_replay is not None:
            raise RuntimeError("speculative transaction is already resolved")
        if (
            not output_tokens.is_cpu
            or not replay_input_tokens.is_cpu
            or output_tokens.ndim != 1
            or replay_input_tokens.ndim != 1
        ):
            raise ValueError("DFlash2 output and replay inputs must be 1-D CPU tensors")
        if output_tokens.dtype != self.req.input_ids.dtype:
            raise ValueError("DFlash2 output dtype must match the request token dtype")
        if replay_input_tokens.dtype != self.req.input_ids.dtype:
            raise ValueError("DFlash2 replay input dtype must match the request token dtype")
        state_tokens = int(replay_input_tokens.numel())
        if state_tokens != int(output_tokens.numel()) or not 1 <= state_tokens <= 8:
            raise ValueError(
                "DFlash2 output and target-state prefixes must have the same length in 1..8"
            )

        self.req.stage_tentative(output_tokens)
        try:
            self.target_cache.commit_tentative_kv(
                self.target_kv, accepted_tokens=state_tokens
            )
            if self.draft_kv is not None:
                self.draft_kv.commit_prefix(state_tokens)
            linear_result = (
                self.linear_state_pool.resolve_transaction(
                    self.linear_state,
                    accepted_tokens=state_tokens,
                    verified_tokens=self.verify_token_count,
                )
                if self.linear_state is not None
                else None
            )
        except Exception:
            self.target_cache.release_tentative_kv(self.target_kv)
            if self.linear_state is not None and self.linear_state.active:
                self.linear_state_pool.abort_transaction(self.linear_state)
            self.req.abort_tentative()
            if self.draft_kv is not None:
                self.draft_kv.abort()
            raise

        replay_required = bool(linear_result and linear_result.replay_required)
        if replay_required:
            self._pending_replay = state_tokens
            self._pending_output_tokens = output_tokens.clone()
            return self._make_dflash2_result(
                output_tokens,
                replay_input_tokens,
                replay_required=True,
                publish=False,
            )

        self.target_cache.adopt_tentative_kv(self.target_kv)
        self.req.commit_speculative(self.state_start_len + state_tokens)
        self._finalize_draft_resource()
        self._result = self._make_dflash2_result(
            output_tokens,
            replay_input_tokens,
            replay_required=False,
            publish=True,
        )
        return self._result

    def commit_replay(self, *, replayed_tokens: int) -> VerificationResult:
        """Acknowledge completed accepted-prefix replay, then make its tokens publishable."""
        if self._pending_replay is None:
            raise RuntimeError("no accepted-prefix replay is pending")
        if replayed_tokens != self._pending_replay:
            raise ValueError(
                f"replayed token count {replayed_tokens} != required {self._pending_replay}"
            )
        accepted_tokens = self._pending_replay
        if self.dflash2_mode:
            assert self._pending_output_tokens is not None
            output_tokens = self._pending_output_tokens
            replay_inputs = self._result_replay_tokens()
            self.target_cache.adopt_tentative_kv(self.target_kv)
            self.req.commit_speculative(self.state_start_len + accepted_tokens)
            self._pending_replay = None
            self._pending_output_tokens = None
            self._finalize_draft_resource()
            self._result = self._make_dflash2_result(
                output_tokens,
                replay_inputs,
                replay_required=False,
                publish=True,
            )
            return self._result
        self.target_cache.adopt_tentative_kv(self.target_kv)
        self.req.commit_tentative(accepted_tokens)
        self._pending_replay = None
        self._result = self._make_result(
            accepted_tokens, replay_required=False, publish=True
        )
        return self._result

    def abort(self) -> None:
        """Rollback/release all still-tentative resources; idempotent after final resolution."""
        if self._result is not None:
            return
        if self._pending_replay is not None:
            self.target_cache.release_tentative_kv(self.target_kv)
            if self.draft_kv is not None:
                self.draft_kv.abort()
            self.req.abort_tentative()
            self._pending_replay = None
        else:
            self.target_cache.release_tentative_kv(self.target_kv)
            if self.linear_state is not None and self.linear_state.active:
                self.linear_state_pool.abort_transaction(self.linear_state)
            if self.draft_kv is not None:
                self.draft_kv.abort()
            self.req.abort_tentative()
        self._result = self._make_result(0, replay_required=False, publish=False)

    def _result_replay_tokens(self) -> torch.Tensor:
        if self.dflash2_mode and self._pending_replay is not None:
            # The pending result has not been assigned to ``_result`` because it is
            # deliberately unpublishable; retain the replay prefix separately.
            replay = getattr(self, "_dflash2_replay_inputs", None)
            if replay is None:
                raise RuntimeError("DFlash2 replay prefix is missing")
            return replay
        return self.candidate_tokens[:0].clone()

    def _finalize_draft_resource(self) -> None:
        finalize = getattr(self.draft_kv, "finalize", None)
        if callable(finalize):
            finalize()

    def _make_dflash2_result(
        self,
        output_tokens: torch.Tensor,
        replay_input_tokens: torch.Tensor,
        *,
        replay_required: bool,
        publish: bool,
    ) -> VerificationResult:
        if replay_required:
            self._dflash2_replay_inputs = replay_input_tokens.clone()
        empty = output_tokens[:0].clone()
        return VerificationResult(
            accepted_tokens=int(output_tokens.numel()),
            state_start_len=self.state_start_len,
            state_end_len=self.state_start_len + int(replay_input_tokens.numel()),
            replay_required=replay_required,
            replay_tokens=replay_input_tokens.clone() if replay_required else empty,
            publishable_tokens=output_tokens.clone() if publish else empty,
        )

    def _make_result(
        self, accepted_tokens: int, *, replay_required: bool, publish: bool
    ) -> VerificationResult:
        accepted = self.candidate_tokens[:accepted_tokens].clone()
        empty = self.candidate_tokens[:0].clone()
        return VerificationResult(
            accepted_tokens=accepted_tokens,
            state_start_len=self.state_start_len,
            state_end_len=self.state_start_len + accepted_tokens,
            replay_required=replay_required,
            replay_tokens=accepted if replay_required else empty,
            publishable_tokens=accepted if publish else empty,
        )


__all__ = [
    "SpeculativeStateTransaction",
    "TentativePrefixResource",
    "VerificationResult",
]

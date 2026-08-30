"""Engine-independent DFlash2 serving control plane.

The coordinator deliberately depends only on structural protocols. Model execution,
verification math, and concrete cache ownership stay behind adapters supplied by the
production scheduler. One call to :meth:`advance` performs one state-machine phase so
requests can be interleaved without sharing candidate or transaction state.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from threading import RLock
from typing import Any, Mapping, Protocol, Sequence


class DFlash2FallbackPolicy(str, Enum):
    """Action after a speculative phase fails."""

    TARGET_ONLY = "target_only"
    RAISE = "raise"


class DFlash2Phase(str, Enum):
    DRAFT = "draft"
    VERIFY = "verify"
    REPLAY = "replay"
    PUBLISH = "publish"


class ServingMode(str, Enum):
    SPECULATIVE = "speculative"
    TARGET_ONLY = "target_only"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class DFlash2ServingConfig:
    """Validated production controls; speculative serving is opt-in."""

    enabled: bool = False
    algorithm: str = "dflash2"
    draft_model_path: str | None = None
    draft_model_revision: str | None = None
    num_draft_tokens: int = 8
    fallback_policy: DFlash2FallbackPolicy = DFlash2FallbackPolicy.TARGET_ONLY
    capacity_reserve: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a bool")
        if self.algorithm != "dflash2":
            raise ValueError(
                f"algorithm must be 'dflash2', got {self.algorithm!r}"
            )
        if self.draft_model_path is not None and (
            not isinstance(self.draft_model_path, str)
            or not self.draft_model_path.strip()
        ):
            raise ValueError("draft_model_path must be a non-empty string")
        if self.enabled and self.draft_model_path is None:
            raise ValueError("draft_model_path is required when DFlash2 is enabled")
        if self.draft_model_revision is not None and (
            not isinstance(self.draft_model_revision, str)
            or not self.draft_model_revision.strip()
        ):
            raise ValueError("draft_model_revision must be a non-empty string")
        if self.draft_model_revision is not None and self.draft_model_path is None:
            raise ValueError("draft_model_revision requires draft_model_path")
        if (
            isinstance(self.num_draft_tokens, bool)
            or not isinstance(self.num_draft_tokens, int)
            or not 1 <= self.num_draft_tokens <= 8
        ):
            raise ValueError("num_draft_tokens must be an integer in 1..8")
        try:
            policy = DFlash2FallbackPolicy(self.fallback_policy)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "fallback_policy must be 'target_only' or 'raise'"
            ) from exc
        object.__setattr__(self, "fallback_policy", policy)
        if (
            isinstance(self.capacity_reserve, bool)
            or not isinstance(self.capacity_reserve, int)
            or self.capacity_reserve < 0
        ):
            raise ValueError("capacity_reserve must be a non-negative integer")


class VerificationResultProtocol(Protocol):
    accepted_tokens: int
    replay_required: bool
    replay_tokens: Any
    publishable_tokens: Any


class SpeculativeStateTransactionProtocol(Protocol):
    """Structural subset implemented by ``SpeculativeStateTransaction``."""

    def resolve(self, *, accepted_tokens: int) -> VerificationResultProtocol: ...

    def commit_replay(
        self, *, replayed_tokens: int
    ) -> VerificationResultProtocol: ...

    def abort(self) -> None: ...


class TransactionFactoryProtocol(Protocol):
    """Production adapter from request IDs to concrete scheduler transactions."""

    def begin(
        self, *, request_id: str, candidate_tokens: tuple[int, ...]
    ) -> SpeculativeStateTransactionProtocol: ...


class DraftProtocol(Protocol):
    def propose(self, *, request_id: str, max_tokens: int) -> Sequence[int]: ...


class VerifierProtocol(Protocol):
    def verify(
        self, *, request_id: str, candidate_tokens: tuple[int, ...]
    ) -> int: ...


class ReplayProtocol(Protocol):
    def replay(
        self, *, request_id: str, replay_tokens: tuple[int, ...]
    ) -> None: ...


class CapacityProtocol(Protocol):
    def has_capacity(self, *, request_id: str, reserve: int) -> bool: ...


@dataclass(frozen=True)
class DFlash2Outcome:
    """Scheduler result; only this committed tuple may enter the token stream."""

    request_id: str
    mode: ServingMode
    publishable_tokens: tuple[int, ...] = ()
    fallback_reason: str | None = None


@dataclass(frozen=True)
class DFlash2MetricsSnapshot:
    """Aggregate counters only; never stores request IDs, prompts, or token values."""

    draft_cycles: int
    drafted_token_count: int
    accepted_token_count: int
    rejected_token_count: int
    acceptance_rate: float
    mean_accepted_length: float
    fallback_count: int
    fallback_reasons: Mapping[str, int]
    state_rollback_count: int
    replay_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "draft_cycles": self.draft_cycles,
            "drafted_token_count": self.drafted_token_count,
            "accepted_token_count": self.accepted_token_count,
            "rejected_token_count": self.rejected_token_count,
            "acceptance_rate": self.acceptance_rate,
            "mean_accepted_length": self.mean_accepted_length,
            "fallback_count": self.fallback_count,
            "fallback_reasons": dict(self.fallback_reasons),
            "state_rollback_count": self.state_rollback_count,
            "replay_count": self.replay_count,
        }


@dataclass
class _RequestState:
    phase: DFlash2Phase = DFlash2Phase.DRAFT
    candidate_tokens: tuple[int, ...] = ()
    transaction: SpeculativeStateTransactionProtocol | None = None
    verification: VerificationResultProtocol | None = None
    publishable_tokens: tuple[int, ...] = ()
    rollback_recorded: bool = False
    committed: bool = False


class DFlash2Coordinator:
    """Per-request draft/verify/replay/publish state machine."""

    def __init__(
        self,
        *,
        config: DFlash2ServingConfig,
        draft: DraftProtocol,
        verifier: VerifierProtocol,
        transactions: TransactionFactoryProtocol,
        replayer: ReplayProtocol,
        capacity: CapacityProtocol | None = None,
    ) -> None:
        self.config = config
        self._draft = draft
        self._verifier = verifier
        self._transactions = transactions
        self._replayer = replayer
        self._capacity = capacity
        self._requests: dict[str, _RequestState] = {}
        self._lock = RLock()

        self._draft_cycles = 0
        self._drafted_tokens = 0
        self._accepted_tokens = 0
        self._rejected_tokens = 0
        self._fallback_reasons: Counter[str] = Counter()
        self._state_rollbacks = 0
        self._replays = 0

    def start(self, request_id: str) -> DFlash2Outcome | None:
        """Start one cycle, or direct the unchanged request to target-only serving."""
        _validate_request_id(request_id)
        with self._lock:
            if request_id in self._requests:
                raise RuntimeError(f"request {request_id!r} is already active")
            if not self.config.enabled:
                return self._target_only(request_id)
            if self._capacity is not None:
                try:
                    available = self._capacity.has_capacity(
                        request_id=request_id,
                        reserve=self.config.capacity_reserve,
                    )
                except Exception:
                    if self.config.fallback_policy is DFlash2FallbackPolicy.RAISE:
                        raise
                    return self._fallback(request_id, "capacity_error")
                if not available:
                    if self.config.fallback_policy is DFlash2FallbackPolicy.RAISE:
                        raise RuntimeError(
                            "DFlash2 capacity reserve is unavailable"
                        )
                    return self._fallback(request_id, "capacity_reserve")
            self._requests[request_id] = _RequestState()
            return None

    def phase(self, request_id: str) -> DFlash2Phase | None:
        with self._lock:
            state = self._requests.get(request_id)
            return None if state is None else state.phase

    def advance(self, request_id: str) -> DFlash2Outcome | None:
        """Execute exactly one phase for one request."""
        with self._lock:
            state = self._requests.get(request_id)
            if state is None:
                raise RuntimeError(f"request {request_id!r} is not active")
            try:
                if state.phase is DFlash2Phase.DRAFT:
                    self._advance_draft(request_id, state)
                    return None
                if state.phase is DFlash2Phase.VERIFY:
                    self._advance_verify(request_id, state)
                    return None
                if state.phase is DFlash2Phase.REPLAY:
                    self._advance_replay(request_id, state)
                    return None
                return self._publish(request_id, state)
            except Exception as error:
                return self._handle_phase_failure(request_id, state, error)

    def cancel(self, request_id: str) -> DFlash2Outcome:
        """Abort tentative resources and suppress every unpublished token."""
        with self._lock:
            state = self._requests.get(request_id)
            if state is not None:
                self._abort_state(state)
                self._requests.pop(request_id, None)
            return DFlash2Outcome(
                request_id=request_id,
                mode=ServingMode.CANCELLED,
            )

    def metrics_snapshot(self) -> DFlash2MetricsSnapshot:
        with self._lock:
            drafted = self._drafted_tokens
            accepted = self._accepted_tokens
            cycles = self._draft_cycles
            return DFlash2MetricsSnapshot(
                draft_cycles=cycles,
                drafted_token_count=drafted,
                accepted_token_count=accepted,
                rejected_token_count=self._rejected_tokens,
                acceptance_rate=accepted / drafted if drafted else 0.0,
                mean_accepted_length=accepted / cycles if cycles else 0.0,
                fallback_count=sum(self._fallback_reasons.values()),
                fallback_reasons=dict(sorted(self._fallback_reasons.items())),
                state_rollback_count=self._state_rollbacks,
                replay_count=self._replays,
            )

    def _advance_draft(self, request_id: str, state: _RequestState) -> None:
        candidates = _to_token_tuple(
            self._draft.propose(
                request_id=request_id,
                max_tokens=self.config.num_draft_tokens,
            )
        )
        if not 1 <= len(candidates) <= self.config.num_draft_tokens:
            raise ValueError(
                "draft proposal length must be within configured num_draft_tokens"
            )
        self._draft_cycles += 1
        self._drafted_tokens += len(candidates)
        state.candidate_tokens = candidates
        state.transaction = self._transactions.begin(
            request_id=request_id,
            candidate_tokens=candidates,
        )
        state.phase = DFlash2Phase.VERIFY

    def _advance_verify(self, request_id: str, state: _RequestState) -> None:
        assert state.transaction is not None
        accepted = self._verifier.verify(
            request_id=request_id,
            candidate_tokens=state.candidate_tokens,
        )
        if (
            isinstance(accepted, bool)
            or not isinstance(accepted, int)
            or not 0 <= accepted <= len(state.candidate_tokens)
        ):
            raise ValueError(
                "verifier accepted count must be an integer within the draft"
            )
        result = state.transaction.resolve(accepted_tokens=accepted)
        state.verification = result
        state.committed = not result.replay_required
        if result.accepted_tokens != accepted:
            raise RuntimeError("transaction result changed verifier accepted count")

        self._accepted_tokens += accepted
        self._rejected_tokens += len(state.candidate_tokens) - accepted
        if accepted < len(state.candidate_tokens):
            self._record_rollback(state)

        if result.replay_required:
            replay_tokens = _to_token_tuple(result.replay_tokens)
            if accepted == 0 or len(replay_tokens) != accepted:
                raise RuntimeError("invalid transaction replay contract")
            if _to_token_tuple(result.publishable_tokens):
                raise RuntimeError("replay-pending transaction exposed tokens")
            state.phase = DFlash2Phase.REPLAY
            return

        publishable = _to_token_tuple(result.publishable_tokens)
        if len(publishable) != accepted:
            raise RuntimeError("transaction did not publish its committed prefix")
        state.publishable_tokens = publishable
        state.phase = DFlash2Phase.PUBLISH

    def _advance_replay(self, request_id: str, state: _RequestState) -> None:
        assert state.transaction is not None
        assert state.verification is not None
        replay_tokens = _to_token_tuple(state.verification.replay_tokens)
        self._replayer.replay(
            request_id=request_id,
            replay_tokens=replay_tokens,
        )
        result = state.transaction.commit_replay(
            replayed_tokens=state.verification.accepted_tokens
        )
        state.verification = result
        state.committed = True
        if result.replay_required:
            raise RuntimeError("transaction still requires replay after commit")
        publishable = _to_token_tuple(result.publishable_tokens)
        if len(publishable) != state.verification.accepted_tokens:
            raise RuntimeError("replay commit did not publish the accepted prefix")
        state.publishable_tokens = publishable
        self._replays += 1
        state.phase = DFlash2Phase.PUBLISH

    def _publish(
        self, request_id: str, state: _RequestState
    ) -> DFlash2Outcome:
        self._requests.pop(request_id)
        return DFlash2Outcome(
            request_id=request_id,
            mode=ServingMode.SPECULATIVE,
            publishable_tokens=state.publishable_tokens,
        )

    def _handle_phase_failure(
        self, request_id: str, state: _RequestState, error: Exception
    ) -> DFlash2Outcome:
        phase = state.phase.value
        try:
            self._abort_state(state)
        except Exception as abort_error:
            raise RuntimeError(
                f"DFlash2 {phase} failed and transaction rollback also failed"
            ) from abort_error
        finally:
            self._requests.pop(request_id, None)

        if state.committed:
            raise RuntimeError(
                f"DFlash2 {phase} failed after state commit; "
                "target-only fallback is unsafe"
            ) from error
        if self.config.fallback_policy is DFlash2FallbackPolicy.RAISE:
            raise error
        return self._fallback(request_id, f"{phase}_error")

    def _abort_state(self, state: _RequestState) -> None:
        if state.transaction is None:
            return
        state.transaction.abort()
        if not state.committed and state.phase in (
            DFlash2Phase.VERIFY,
            DFlash2Phase.REPLAY,
        ):
            self._record_rollback(state)

    def _record_rollback(self, state: _RequestState) -> None:
        if not state.rollback_recorded:
            self._state_rollbacks += 1
            state.rollback_recorded = True

    def _fallback(self, request_id: str, reason: str) -> DFlash2Outcome:
        self._fallback_reasons[reason] += 1
        return self._target_only(request_id, reason=reason)

    @staticmethod
    def _target_only(
        request_id: str, *, reason: str | None = None
    ) -> DFlash2Outcome:
        return DFlash2Outcome(
            request_id=request_id,
            mode=ServingMode.TARGET_ONLY,
            fallback_reason=reason,
        )


def _to_token_tuple(tokens: Any) -> tuple[int, ...]:
    values = tokens.tolist() if hasattr(tokens, "tolist") else tokens
    if isinstance(values, (str, bytes)):
        raise TypeError("token sequence must not be text")
    try:
        return tuple(int(token) for token in values)
    except TypeError as exc:
        raise TypeError("tokens must be a one-dimensional sequence") from exc


def _validate_request_id(request_id: str) -> None:
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("request_id must be a non-empty string")


__all__ = [
    "CapacityProtocol",
    "DFlash2Coordinator",
    "DFlash2FallbackPolicy",
    "DFlash2MetricsSnapshot",
    "DFlash2Outcome",
    "DFlash2Phase",
    "DFlash2ServingConfig",
    "DraftProtocol",
    "ReplayProtocol",
    "ServingMode",
    "SpeculativeStateTransactionProtocol",
    "TransactionFactoryProtocol",
    "VerificationResultProtocol",
    "VerifierProtocol",
]

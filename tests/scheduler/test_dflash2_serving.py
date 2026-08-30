from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch


def _api():
    from freetoken.scheduler.speculative import (
        DFlash2Coordinator,
        DFlash2FallbackPolicy,
        DFlash2Phase,
        DFlash2ServingConfig,
        ServingMode,
    )

    return SimpleNamespace(
        Coordinator=DFlash2Coordinator,
        Config=DFlash2ServingConfig,
        FallbackPolicy=DFlash2FallbackPolicy,
        Phase=DFlash2Phase,
        ServingMode=ServingMode,
    )


@dataclass(frozen=True)
class _Verification:
    accepted_tokens: int
    replay_required: bool
    replay_tokens: tuple[int, ...]
    publishable_tokens: tuple[int, ...]


class _Transaction:
    def __init__(
        self,
        request_id: str,
        candidates: tuple[int, ...],
        events: list[tuple],
    ) -> None:
        self.request_id = request_id
        self.candidates = candidates
        self.events = events
        self.abort_calls = 0
        self.result: _Verification | None = None

    def resolve(self, *, accepted_tokens: int) -> _Verification:
        self.events.append(("resolve", self.request_id, accepted_tokens))
        prefix = self.candidates[:accepted_tokens]
        replay_required = 0 < accepted_tokens < len(self.candidates)
        self.result = _Verification(
            accepted_tokens=accepted_tokens,
            replay_required=replay_required,
            replay_tokens=prefix if replay_required else (),
            publishable_tokens=(
                prefix if accepted_tokens == len(self.candidates) else ()
            ),
        )
        return self.result

    def commit_replay(self, *, replayed_tokens: int) -> _Verification:
        self.events.append(("commit_replay", self.request_id, replayed_tokens))
        assert self.result is not None
        assert replayed_tokens == self.result.accepted_tokens
        self.result = _Verification(
            accepted_tokens=replayed_tokens,
            replay_required=False,
            replay_tokens=(),
            publishable_tokens=self.candidates[:replayed_tokens],
        )
        return self.result

    def abort(self) -> None:
        self.events.append(("abort", self.request_id))
        self.abort_calls += 1


class _Transactions:
    def __init__(self, events: list[tuple]) -> None:
        self.events = events
        self.by_request: dict[str, _Transaction] = {}

    def begin(
        self, *, request_id: str, candidate_tokens: tuple[int, ...]
    ) -> _Transaction:
        self.events.append(("begin", request_id, candidate_tokens))
        transaction = _Transaction(request_id, candidate_tokens, self.events)
        self.by_request[request_id] = transaction
        return transaction


class _Draft:
    def __init__(
        self,
        proposals: dict[str, tuple[int, ...]],
        events: list[tuple],
        *,
        fail_request: str | None = None,
    ) -> None:
        self.proposals = proposals
        self.events = events
        self.fail_request = fail_request

    def propose(self, *, request_id: str, max_tokens: int) -> tuple[int, ...]:
        self.events.append(("draft", request_id, max_tokens))
        if request_id == self.fail_request:
            raise RuntimeError("draft model failed with private candidate data")
        return self.proposals[request_id]


class _Verifier:
    def __init__(
        self,
        accepted: dict[str, int],
        events: list[tuple],
        *,
        fail_request: str | None = None,
    ) -> None:
        self.accepted = accepted
        self.events = events
        self.fail_request = fail_request

    def verify(
        self, *, request_id: str, candidate_tokens: tuple[int, ...]
    ) -> int:
        self.events.append(("verify", request_id, candidate_tokens))
        if request_id == self.fail_request:
            raise RuntimeError("verifier failed with private target data")
        return self.accepted[request_id]


class _Replayer:
    def __init__(
        self,
        events: list[tuple],
        *,
        fail_request: str | None = None,
    ) -> None:
        self.events = events
        self.fail_request = fail_request

    def replay(self, *, request_id: str, replay_tokens: tuple[int, ...]) -> None:
        self.events.append(("replay", request_id, replay_tokens))
        if request_id == self.fail_request:
            raise RuntimeError("replay failed with private accepted data")


class _Capacity:
    def __init__(self, allowed: bool) -> None:
        self.allowed = allowed
        self.calls: list[tuple[str, int]] = []

    def has_capacity(self, *, request_id: str, reserve: int) -> bool:
        self.calls.append((request_id, reserve))
        return self.allowed


def _enabled(**overrides):
    api = _api()
    values = {
        "enabled": True,
        "algorithm": "dflash2",
        "draft_model_path": "Qwen/Qwen3.8-DFlash2",
        "draft_model_revision": "0123456789abcdef",
        "num_draft_tokens": 8,
        "fallback_policy": api.FallbackPolicy.TARGET_ONLY,
        "capacity_reserve": 2,
    }
    values.update(overrides)
    return api.Config(**values)


def _coordinator(
    *,
    proposals: dict[str, tuple[int, ...]],
    accepted: dict[str, int],
    config=None,
    fail_phase: str | None = None,
    fail_request: str = "r1",
    capacity=None,
):
    api = _api()
    events: list[tuple] = []
    transactions = _Transactions(events)
    coordinator = api.Coordinator(
        config=config or _enabled(),
        draft=_Draft(
            proposals,
            events,
            fail_request=fail_request if fail_phase == "draft" else None,
        ),
        verifier=_Verifier(
            accepted,
            events,
            fail_request=fail_request if fail_phase == "verify" else None,
        ),
        transactions=transactions,
        replayer=_Replayer(
            events,
            fail_request=fail_request if fail_phase == "replay" else None,
        ),
        capacity=capacity,
    )
    return coordinator, transactions, events


def _finish(coordinator, request_id: str):
    outcome = None
    for _ in range(8):
        outcome = coordinator.advance(request_id)
        if outcome is not None:
            return outcome
    raise AssertionError(f"request {request_id} did not reach a terminal outcome")


def test_config_is_default_off_and_disabled_mode_never_calls_draft():
    api = _api()
    config = api.Config()
    coordinator, _, events = _coordinator(
        proposals={"r1": (1,)},
        accepted={"r1": 1},
        config=config,
    )

    outcome = coordinator.start("r1")

    assert config.enabled is False
    assert outcome.mode is api.ServingMode.TARGET_ONLY
    assert outcome.fallback_reason is None
    assert outcome.publishable_tokens == ()
    assert events == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"algorithm": "medusa"}, "algorithm"),
        ({"draft_model_path": ""}, "draft_model_path"),
        ({"draft_model_revision": "   "}, "draft_model_revision"),
        ({"num_draft_tokens": 0}, "num_draft_tokens"),
        ({"num_draft_tokens": 9}, "num_draft_tokens"),
        ({"fallback_policy": "best_effort"}, "fallback_policy"),
        ({"capacity_reserve": -1}, "capacity_reserve"),
    ],
)
def test_config_rejects_invalid_production_values(overrides, message):
    with pytest.raises((TypeError, ValueError), match=message):
        _enabled(**overrides)


def test_full_accept_commits_before_publish_outcome_becomes_visible():
    api = _api()
    coordinator, transactions, events = _coordinator(
        proposals={"r1": tuple(range(100, 108))},
        accepted={"r1": 8},
    )

    assert coordinator.start("r1") is None
    assert coordinator.phase("r1") is api.Phase.DRAFT
    assert coordinator.advance("r1") is None
    assert coordinator.phase("r1") is api.Phase.VERIFY
    assert coordinator.advance("r1") is None
    assert coordinator.phase("r1") is api.Phase.PUBLISH

    outcome = coordinator.advance("r1")

    assert outcome.mode is api.ServingMode.SPECULATIVE
    assert outcome.publishable_tokens == tuple(range(100, 108))
    assert transactions.by_request["r1"].abort_calls == 0
    assert [event[0] for event in events] == [
        "draft",
        "begin",
        "verify",
        "resolve",
    ]


def test_partial_accept_replays_before_any_token_is_publishable():
    api = _api()
    coordinator, _, events = _coordinator(
        proposals={"r1": tuple(range(100, 108))},
        accepted={"r1": 3},
    )

    assert coordinator.start("r1") is None
    assert coordinator.advance("r1") is None
    assert coordinator.advance("r1") is None
    assert coordinator.phase("r1") is api.Phase.REPLAY
    assert coordinator.advance("r1") is None
    assert coordinator.phase("r1") is api.Phase.PUBLISH
    outcome = coordinator.advance("r1")

    assert outcome.publishable_tokens == (100, 101, 102)
    assert [event[0] for event in events] == [
        "draft",
        "begin",
        "verify",
        "resolve",
        "replay",
        "commit_replay",
    ]


def test_zero_accept_publishes_empty_committed_prefix_without_replay():
    api = _api()
    coordinator, _, events = _coordinator(
        proposals={"r1": tuple(range(100, 108))},
        accepted={"r1": 0},
    )

    assert coordinator.start("r1") is None
    outcome = _finish(coordinator, "r1")

    assert outcome.mode is api.ServingMode.SPECULATIVE
    assert outcome.publishable_tokens == ()
    assert "replay" not in [event[0] for event in events]


@pytest.mark.parametrize(
    ("expected_phase", "advances", "accepted", "expected_abort_calls"),
    [
        ("DRAFT", 0, 4, 0),
        ("VERIFY", 1, 4, 1),
        ("REPLAY", 2, 4, 1),
        ("PUBLISH", 3, 4, 1),
    ],
)
def test_cancel_at_every_phase_suppresses_publish_and_aborts_when_started(
    expected_phase, advances, accepted, expected_abort_calls
):
    api = _api()
    coordinator, transactions, _ = _coordinator(
        proposals={"r1": tuple(range(8))},
        accepted={"r1": accepted},
    )
    assert coordinator.start("r1") is None
    for _ in range(advances):
        assert coordinator.advance("r1") is None
    assert coordinator.phase("r1").name == expected_phase

    outcome = coordinator.cancel("r1")

    assert outcome.mode is api.ServingMode.CANCELLED
    assert outcome.publishable_tokens == ()
    assert coordinator.phase("r1") is None
    actual_abort_calls = transactions.by_request.get(
        "r1", SimpleNamespace(abort_calls=0)
    ).abort_calls
    assert actual_abort_calls == expected_abort_calls


@pytest.mark.parametrize(
    ("fail_phase", "accepted", "expected_reason", "expected_abort_calls"),
    [
        ("draft", 4, "draft_error", 0),
        ("verify", 4, "verify_error", 1),
        ("replay", 4, "replay_error", 1),
    ],
)
def test_phase_exceptions_abort_and_return_clean_target_only_continuation(
    fail_phase, accepted, expected_reason, expected_abort_calls
):
    api = _api()
    coordinator, transactions, _ = _coordinator(
        proposals={"r1": tuple(range(8))},
        accepted={"r1": accepted},
        fail_phase=fail_phase,
    )
    assert coordinator.start("r1") is None

    outcome = _finish(coordinator, "r1")

    assert outcome.request_id == "r1"
    assert outcome.mode is api.ServingMode.TARGET_ONLY
    assert outcome.fallback_reason == expected_reason
    assert outcome.publishable_tokens == ()
    assert coordinator.phase("r1") is None
    actual_abort_calls = transactions.by_request.get(
        "r1", SimpleNamespace(abort_calls=0)
    ).abort_calls
    assert actual_abort_calls == expected_abort_calls


def test_fallback_off_reraises_after_aborting_transaction():
    api = _api()
    coordinator, transactions, _ = _coordinator(
        proposals={"r1": tuple(range(8))},
        accepted={"r1": 4},
        config=_enabled(fallback_policy=api.FallbackPolicy.RAISE),
        fail_phase="verify",
    )
    assert coordinator.start("r1") is None
    assert coordinator.advance("r1") is None

    with pytest.raises(RuntimeError, match="verifier failed"):
        coordinator.advance("r1")

    assert transactions.by_request["r1"].abort_calls == 1
    assert coordinator.phase("r1") is None


def test_post_commit_contract_failure_never_returns_unsafe_target_only():
    api = _api()
    events: list[tuple] = []

    class _MalformedCommittedTransaction(_Transaction):
        def resolve(self, *, accepted_tokens: int) -> _Verification:
            super().resolve(accepted_tokens=accepted_tokens)
            return _Verification(accepted_tokens, False, (), ())

    class _MalformedTransactions(_Transactions):
        def begin(
            self, *, request_id: str, candidate_tokens: tuple[int, ...]
        ) -> _Transaction:
            transaction = _MalformedCommittedTransaction(
                request_id, candidate_tokens, self.events
            )
            self.by_request[request_id] = transaction
            return transaction

    transactions = _MalformedTransactions(events)
    coordinator = api.Coordinator(
        config=_enabled(),
        draft=_Draft({"r1": tuple(range(8))}, events),
        verifier=_Verifier({"r1": 8}, events),
        transactions=transactions,
        replayer=_Replayer(events),
    )
    assert coordinator.start("r1") is None
    assert coordinator.advance("r1") is None

    with pytest.raises(RuntimeError, match="target-only fallback is unsafe"):
        coordinator.advance("r1")

    assert transactions.by_request["r1"].abort_calls == 1
    assert coordinator.metrics_snapshot().fallback_count == 0


def test_capacity_reserve_failure_falls_back_before_drafting():
    api = _api()
    capacity = _Capacity(allowed=False)
    coordinator, _, events = _coordinator(
        proposals={"r1": tuple(range(8))},
        accepted={"r1": 8},
        capacity=capacity,
    )

    outcome = coordinator.start("r1")

    assert capacity.calls == [("r1", 2)]
    assert outcome.mode is api.ServingMode.TARGET_ONLY
    assert outcome.fallback_reason == "capacity_reserve"
    assert events == []


def test_c8_round_robin_interleaving_keeps_request_state_isolated():
    api = _api()
    request_ids = [f"r{i}" for i in range(8)]
    proposals = {
        request_id: tuple(range(index * 100, index * 100 + 8))
        for index, request_id in enumerate(request_ids)
    }
    accepted = {
        request_id: (index * 3) % 9
        for index, request_id in enumerate(request_ids)
    }
    coordinator, transactions, _ = _coordinator(
        proposals=proposals,
        accepted=accepted,
    )
    for request_id in request_ids:
        assert coordinator.start(request_id) is None

    outcomes = {}
    for _ in range(6):
        for request_id in request_ids:
            if coordinator.phase(request_id) is None:
                continue
            outcome = coordinator.advance(request_id)
            if outcome is not None:
                outcomes[request_id] = outcome
        if len(outcomes) == len(request_ids):
            break

    assert set(outcomes) == set(request_ids)
    for request_id in request_ids:
        assert (
            outcomes[request_id].publishable_tokens
            == proposals[request_id][: accepted[request_id]]
        )
        assert transactions.by_request[request_id].candidates == proposals[request_id]
    assert all(coordinator.phase(request_id) is None for request_id in request_ids)
    assert all(
        outcome.mode is api.ServingMode.SPECULATIVE
        for outcome in outcomes.values()
    )


def test_duplicate_active_request_id_is_rejected_without_state_replacement():
    coordinator, transactions, _ = _coordinator(
        proposals={"r1": tuple(range(8))},
        accepted={"r1": 8},
    )
    assert coordinator.start("r1") is None

    with pytest.raises(RuntimeError, match="r1.*active"):
        coordinator.start("r1")

    assert coordinator.advance("r1") is None
    assert transactions.by_request["r1"].candidates == tuple(range(8))


def test_metrics_snapshot_has_counts_and_categorical_reasons_but_no_raw_data():
    coordinator, _, _ = _coordinator(
        proposals={
            "full": tuple(range(8)),
            "zero": tuple(range(100, 108)),
            "failed": tuple(range(200, 208)),
        },
        accepted={"full": 8, "zero": 0, "failed": 4},
        fail_phase="draft",
        fail_request="failed",
    )
    for request_id in ("full", "zero", "failed"):
        assert coordinator.start(request_id) is None
        _finish(coordinator, request_id)

    snapshot = coordinator.metrics_snapshot()
    payload = snapshot.as_dict()

    assert snapshot.draft_cycles == 2
    assert snapshot.drafted_token_count == 16
    assert snapshot.accepted_token_count == 8
    assert snapshot.rejected_token_count == 8
    assert snapshot.acceptance_rate == 0.5
    assert snapshot.mean_accepted_length == 4.0
    assert snapshot.fallback_count == 1
    assert snapshot.fallback_reasons == {"draft_error": 1}
    assert snapshot.state_rollback_count == 1
    assert snapshot.replay_count == 0
    assert "request_id" not in payload
    assert "prompt" not in payload
    assert "tokens" not in payload
    assert "private candidate data" not in repr(payload)


def test_partial_accept_observability_counts_rollback_and_replay_once():
    coordinator, _, _ = _coordinator(
        proposals={"r1": tuple(range(8))},
        accepted={"r1": 3},
    )
    assert coordinator.start("r1") is None
    _finish(coordinator, "r1")

    snapshot = coordinator.metrics_snapshot()

    assert snapshot.drafted_token_count == 8
    assert snapshot.accepted_token_count == 3
    assert snapshot.rejected_token_count == 5
    assert snapshot.state_rollback_count == 1
    assert snapshot.replay_count == 1


def test_prefix_insert_and_rebuild_are_blocked_during_active_transaction():
    from freetoken.scheduler.cache import CacheManager

    table = torch.full((2, 64), -1, dtype=torch.int32)
    manager = CacheManager(32, 1, table, "naive")
    req = SimpleNamespace(table_idx=0)
    transaction = manager.begin_tentative_kv(
        req,
        start_len=4,
        token_count=8,
    )

    with pytest.raises(RuntimeError, match="active tentative KV"):
        manager.cache_req(req, finished=False)
    with pytest.raises(RuntimeError, match="active tentative KV"):
        manager.rebuild(manager.num_pages, table)

    manager.abort_tentative_kv(transaction)
    manager.rebuild(manager.num_pages, table)

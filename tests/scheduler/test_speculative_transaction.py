from __future__ import annotations

from dataclasses import dataclass, field

import torch

from freetoken.core import Req, SamplingParams
from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.models.config import LinearGatedDeltaGroupConfig
from freetoken.scheduler.cache import CacheManager


@dataclass
class _DraftKV:
    committed_prefixes: list[int] = field(default_factory=list)
    abort_calls: int = 0

    def commit_prefix(self, accepted_tokens: int) -> None:
        self.committed_prefixes.append(accepted_tokens)

    def abort(self) -> None:
        self.abort_calls += 1


def _pool() -> LinearStatePool:
    group = LinearGatedDeltaGroupConfig(
        name="linear",
        layer_ids=(0,),
        num_key_heads=1,
        num_value_heads=1,
        key_head_dim=4,
        value_head_dim=4,
        conv_kernel_dim=2,
        output_gate=True,
    )
    return LinearStatePool(
        group=group,
        num_slots=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
        tp_size=1,
    )


def _setup():
    from freetoken.scheduler.transaction import SpeculativeStateTransaction

    pool = _pool()
    live = pool.alloc(1)[0]
    pool.conv_states[:, live].fill_(1)
    pool.recurrent_states[:, live].fill_(2)
    table = torch.full((2, 64), -1, dtype=torch.int32)
    cache = CacheManager(32, 1, table, "naive")
    req = Req(
        input_ids=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        table_idx=0,
        cached_len=3,
        output_len=16,
        uid=1,
        sampling_params=SamplingParams(),
        cache_handle=None,
    )
    req.linear_slot_idx = live
    draft = _DraftKV()
    txn = SpeculativeStateTransaction.begin(
        req=req,
        candidate_tokens=torch.arange(100, 108, dtype=torch.int32),
        state_start_len=4,
        target_cache=cache,
        linear_state_pool=pool,
        draft_kv=draft,
    )
    return txn, req, cache, pool, live, draft


def test_partial_gdn_acceptance_restores_then_requires_prefix_replay():
    txn, req, cache, pool, live, draft = _setup()
    free_after_alloc = len(cache.free_slots)
    pool.conv_states[:, live].fill_(30)
    pool.recurrent_states[:, live].fill_(40)

    result = txn.resolve(accepted_tokens=4)

    assert result.replay_required
    assert result.replay_tokens.tolist() == [100, 101, 102, 103]
    assert result.publishable_tokens.numel() == 0
    assert req.committed_len == 4 and req.tentative_len == 12
    assert torch.all(pool.conv_states[:, live] == 1)
    assert torch.all(pool.recurrent_states[:, live] == 2)
    assert len(cache.free_slots) == free_after_alloc + 4
    assert draft.committed_prefixes == [4]

    # The scheduler/engine replays only the accepted prefix into live state before publishing.
    pool.conv_states[:, live].fill_(14)
    pool.recurrent_states[:, live].fill_(24)
    committed = txn.commit_replay(replayed_tokens=4)

    assert not committed.replay_required
    assert committed.publishable_tokens.tolist() == [100, 101, 102, 103]
    assert req.input_ids.tolist() == [10, 11, 12, 13, 100, 101, 102, 103]
    assert (req.cached_len, req.device_len) == (8, 9)
    assert torch.all(pool.conv_states[:, live] == 14)
    assert torch.all(pool.recurrent_states[:, live] == 24)


def test_full_accept_commits_without_replay_and_releases_snapshot():
    txn, req, _, pool, live, draft = _setup()
    free_with_snapshot = pool.num_free_slots
    pool.conv_states[:, live].fill_(18)
    pool.recurrent_states[:, live].fill_(28)

    result = txn.resolve(accepted_tokens=8)

    assert not result.replay_required
    assert result.publishable_tokens.tolist() == list(range(100, 108))
    assert req.committed_len == req.tentative_len == 12
    assert (req.cached_len, req.device_len) == (12, 13)
    assert torch.all(pool.conv_states[:, live] == 18)
    assert torch.all(pool.recurrent_states[:, live] == 28)
    assert pool.num_free_slots == free_with_snapshot + 1
    assert draft.committed_prefixes == [8]


def test_zero_accept_and_abort_align_all_transactional_resources():
    txn, req, cache, pool, live, draft = _setup()
    target_free_with_allocation = len(cache.free_slots)
    gdn_free_with_snapshot = pool.num_free_slots
    pool.conv_states[:, live].fill_(99)

    rejected = txn.resolve(accepted_tokens=0)
    txn.abort()  # idempotent after resolution

    assert not rejected.replay_required
    assert rejected.publishable_tokens.numel() == 0
    assert req.committed_len == req.tentative_len == 4
    assert len(cache.free_slots) == target_free_with_allocation + 8
    assert pool.num_free_slots == gdn_free_with_snapshot + 1
    assert torch.all(pool.conv_states[:, live] == 1)
    assert draft.abort_calls == 1


def test_abort_while_replay_pending_releases_retained_prefix():
    txn, req, cache, pool, live, draft = _setup()
    target_free_with_allocation = len(cache.free_slots)
    pool.conv_states[:, live].fill_(99)
    result = txn.resolve(accepted_tokens=4)
    assert result.replay_required

    txn.abort()
    txn.abort()

    assert req.committed_len == req.tentative_len == 4
    assert len(cache.free_slots) == target_free_with_allocation + 8
    assert torch.all(pool.conv_states[:, live] == 1)
    assert draft.committed_prefixes == [4]
    assert draft.abort_calls == 1

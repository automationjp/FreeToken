from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from freetoken.scheduler.cache import CacheManager


def _manager(*, page_size: int = 1, num_pages: int = 32):
    page_table = torch.full((2, 64), -1, dtype=torch.int32)
    manager = CacheManager(
        num_pages=num_pages,
        page_size=page_size,
        page_table=page_table,
        type="naive",
    )
    return manager, page_table


def test_tentative_kv_prefix_hit_keeps_accepted_prefix_and_frees_rejected_tail():
    manager, table = _manager()
    req = SimpleNamespace(table_idx=0)
    table[0, :4] = torch.tensor([100, 101, 102, 103], dtype=torch.int32)
    original_prefix = table[0, :4].clone()
    free_before = len(manager.free_slots)

    txn = manager.begin_tentative_kv(req, start_len=4, token_count=8)
    tentative_slots = table[0, 4:12].clone()
    assert len(set(tentative_slots.tolist())) == 8
    assert len(manager.free_slots) == free_before - 8

    result = manager.commit_tentative_kv(txn, accepted_tokens=4)

    assert result.accepted_tokens == 4
    assert result.retained_pages == 4
    assert result.released_pages == 4
    assert torch.equal(table[0, :4], original_prefix)
    assert torch.equal(table[0, 4:8], tentative_slots[:4])
    assert torch.all(table[0, 8:12] == -1)
    assert len(manager.free_slots) == free_before - 4


def test_tentative_kv_abort_and_double_release_preserve_resources():
    manager, table = _manager()
    req = SimpleNamespace(table_idx=0)
    free_before = len(manager.free_slots)
    txn = manager.begin_tentative_kv(req, start_len=3, token_count=8)

    first = manager.abort_tentative_kv(txn)
    second = manager.abort_tentative_kv(txn)

    assert first is second
    assert first.accepted_tokens == 0
    assert len(manager.free_slots) == free_before
    assert torch.all(table[0, 3:11] == -1)


def test_tentative_kv_retains_shared_page_for_partial_prefix():
    manager, _ = _manager(page_size=4, num_pages=8)
    req = SimpleNamespace(table_idx=0)
    free_before = len(manager.free_slots)

    txn = manager.begin_tentative_kv(req, start_len=4, token_count=8)
    result = manager.commit_tentative_kv(txn, accepted_tokens=1)

    # One accepted token pins its whole target-KV page; only the fully rejected page is free.
    assert result.retained_pages == 1
    assert result.released_pages == 1
    assert len(manager.free_slots) == free_before - 1


def test_cache_rebuild_rejects_active_tentative_kv_transaction():
    manager, table = _manager()
    req = SimpleNamespace(table_idx=0)
    txn = manager.begin_tentative_kv(req, start_len=4, token_count=8)

    with pytest.raises(RuntimeError, match="tentative KV"):
        manager.rebuild(manager.num_pages, table)

    manager.commit_tentative_kv(txn, accepted_tokens=4)
    with pytest.raises(RuntimeError, match="tentative KV"):
        manager.rebuild(manager.num_pages, table)

    manager.release_tentative_kv(txn)
    manager.rebuild(manager.num_pages, table)
    assert len(manager.free_slots) == manager.num_pages


def test_tentative_kv_rejects_invalid_acceptance_atomically():
    manager, table = _manager()
    req = SimpleNamespace(table_idx=0)
    txn = manager.begin_tentative_kv(req, start_len=4, token_count=8)
    before = table.clone()
    free_before = manager.free_slots.clone()

    with pytest.raises(ValueError, match="accepted"):
        manager.commit_tentative_kv(txn, accepted_tokens=9)

    assert torch.equal(table, before)
    assert torch.equal(manager.free_slots, free_before)
    manager.abort_tentative_kv(txn)


def test_tentative_kv_can_release_retained_prefix_if_replay_is_aborted():
    manager, table = _manager()
    req = SimpleNamespace(table_idx=0)
    free_before = len(manager.free_slots)
    txn = manager.begin_tentative_kv(req, start_len=4, token_count=8)
    manager.commit_tentative_kv(txn, accepted_tokens=4)

    manager.release_tentative_kv(txn)
    manager.release_tentative_kv(txn)

    assert len(manager.free_slots) == free_before
    assert torch.all(table[0, 4:12] == -1)

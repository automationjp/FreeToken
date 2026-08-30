"""P1 unit: LinearStatePool free-list allocator (alloc/free/clear_slots/copy_from).
CPU-only, fast — pure slot bookkeeping + state copy/zero, no kernels."""
from __future__ import annotations

import pytest
import torch

from freetoken.kvcache.linear_state_pool import LinearStatePool
from freetoken.models.config import LinearGatedDeltaGroupConfig


def _pool(num_slots=8, device="cpu"):
    group = LinearGatedDeltaGroupConfig(
        name="linear", layer_ids=(0, 1),
        num_key_heads=2, num_value_heads=4,
        key_head_dim=16, value_head_dim=16, conv_kernel_dim=4, output_gate=True,
    )
    return LinearStatePool(group=group, num_slots=num_slots, dtype=torch.bfloat16,
                           device=torch.device(device), tp_size=1)


def test_alloc_free_roundtrip():
    pool = _pool(num_slots=8)
    assert pool.num_free_slots == 7          # slots 1..7 (slot 0 = padding)
    a = pool.alloc(3)
    assert len(set(a)) == 3 and all(1 <= s <= 7 for s in a)
    assert pool.padding_slot not in a        # slot 0 never allocated
    assert pool.num_free_slots == 4
    pool.free(a)
    assert pool.num_free_slots == 7
    # int and tensor free forms
    s = pool.alloc(1)[0]
    pool.free(s)
    s2 = pool.alloc(2)
    pool.free(torch.tensor(s2, dtype=torch.long))
    assert pool.num_free_slots == 7


def test_alloc_exhaustion_raises():
    pool = _pool(num_slots=4)                # 3 allocatable
    pool.alloc(3)
    with pytest.raises(RuntimeError, match="exhausted"):
        pool.alloc(1)


def test_clear_slots_zeros_all_layers():
    pool = _pool(num_slots=6)
    s = pool.alloc(1)[0]
    pool.conv_states[:, s] = 1.5
    pool.recurrent_states[:, s] = 2.0
    pool.clear_slots([s])
    assert pool.conv_states[:, s].abs().sum() == 0
    assert pool.recurrent_states[:, s].abs().sum() == 0


def test_copy_from_snapshot():
    pool = _pool(num_slots=6)
    src, dst = pool.alloc(2)
    torch.manual_seed(0)
    pool.conv_states[:, src] = torch.randn_like(pool.conv_states[:, src])
    pool.recurrent_states[:, src] = torch.randn_like(pool.recurrent_states[:, src])
    pool.copy_from(src, dst)
    assert torch.equal(pool.conv_states[:, dst], pool.conv_states[:, src])
    assert torch.equal(pool.recurrent_states[:, dst], pool.recurrent_states[:, src])


@pytest.mark.parametrize(
    ("accepted", "replay_required"),
    [(1, True), (4, True), (8, False)],
)
def test_verification_transaction_accept_lengths_restore_or_commit(
    accepted: int, replay_required: bool
):
    pool = _pool(num_slots=8)
    live = pool.alloc(1)[0]
    pool.conv_states[:, live].fill_(1)
    pool.recurrent_states[:, live].fill_(2)
    free_before = pool.num_free_slots

    txn = pool.begin_transaction(live)
    assert txn.scratch_slot != live
    assert pool.num_free_slots == free_before - 1

    # The tentative target verify mutates live GDN state.
    pool.conv_states[:, live].fill_(10 + accepted)
    pool.recurrent_states[:, live].fill_(20 + accepted)
    result = pool.resolve_transaction(txn, accepted_tokens=accepted, verified_tokens=8)

    assert result.accepted_tokens == accepted
    assert result.replay_required is replay_required
    assert pool.num_free_slots == free_before
    if replay_required:
        assert torch.all(pool.conv_states[:, live] == 1)
        assert torch.all(pool.recurrent_states[:, live] == 2)
    else:
        assert torch.all(pool.conv_states[:, live] == 18)
        assert torch.all(pool.recurrent_states[:, live] == 28)


def test_verification_transaction_abort_and_release_are_idempotent():
    pool = _pool(num_slots=8)
    live = pool.alloc(1)[0]
    pool.conv_states[:, live].fill_(3)
    pool.recurrent_states[:, live].fill_(4)
    free_before = pool.num_free_slots
    txn = pool.begin_transaction(live)

    pool.conv_states[:, live].fill_(30)
    pool.recurrent_states[:, live].fill_(40)
    pool.abort_transaction(txn)
    assert torch.all(pool.conv_states[:, live] == 3)
    assert torch.all(pool.recurrent_states[:, live] == 4)
    assert pool.num_free_slots == free_before

    pool.release_transaction(txn)
    pool.abort_transaction(txn)
    assert pool.num_free_slots == free_before


def test_verification_transactions_allocate_distinct_per_request_scratch():
    pool = _pool(num_slots=8)
    live_a, live_b = pool.alloc(2)
    txn_a = pool.begin_transaction(live_a)
    txn_b = pool.begin_transaction(live_b)

    assert txn_a.scratch_slot != txn_b.scratch_slot
    assert {txn_a.live_slot, txn_b.live_slot} == {live_a, live_b}

    pool.release_transaction(txn_a)
    pool.release_transaction(txn_b)


def test_verification_snapshot_failure_returns_scratch(monkeypatch):
    pool = _pool(num_slots=8)
    live = pool.alloc(1)[0]
    free_before = pool.num_free_slots

    def fail_copy(_src, _dst):
        raise RuntimeError("copy failed")

    monkeypatch.setattr(pool, "copy_from", fail_copy)
    with pytest.raises(RuntimeError, match="copy failed"):
        pool.begin_transaction(live)

    assert pool.num_free_slots == free_before


if __name__ == "__main__":
    test_alloc_free_roundtrip()
    test_alloc_exhaustion_raises()
    test_clear_slots_zeros_all_layers()
    test_copy_from_snapshot()
    print("LinearStatePool allocator unit: PASS")

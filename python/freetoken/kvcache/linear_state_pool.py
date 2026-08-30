from __future__ import annotations

from dataclasses import dataclass

import torch
from freetoken.distributed import get_tp_info
from freetoken.env import ENV
from freetoken.models.config import LinearGatedDeltaGroupConfig
from freetoken.utils import div_even

_SSM_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


@dataclass
class LinearStateTransaction:
    """Scratch snapshot protecting one request's live GDN state during tentative verify."""

    transaction_id: int
    live_slot: int
    scratch_slot: int
    active: bool = True


@dataclass(frozen=True)
class LinearStateTransactionResult:
    accepted_tokens: int
    verified_tokens: int
    replay_required: bool


def ssm_state_dtype() -> torch.dtype:
    """Recurrent (SSM) state dtype, from FREETOKEN_MAMBA_SSM_DTYPE (default fp32)."""
    return _SSM_DTYPES.get(str(ENV.MAMBA_SSM_DTYPE).lower(), torch.float32)


def _linear_local_dims(
    group: LinearGatedDeltaGroupConfig, tp_size: int
) -> tuple[int, int, int]:
    """TP-local ``(n_layers, conv_dim, v_heads)`` for the GDN state tensors -- the single
    source of the sharding math shared by the pool allocation and the byte estimate."""
    local_k_heads = div_even(group.num_key_heads, tp_size, allow_replicate=True)
    local_v_heads = div_even(group.num_value_heads, tp_size, allow_replicate=True)
    local_conv_dim = 2 * local_k_heads * group.key_head_dim + local_v_heads * group.value_head_dim
    return len(group.layer_ids), local_conv_dim, local_v_heads


class LinearStatePool:
    """Per-request recurrent state (conv + SSM) for GatedDeltaNet layers.

    Indexed by ``Req.table_idx`` (0..max_running_req), the same per-request slot the
    page table uses, so the scheduler's existing admit/free of ``table_idx`` covers the
    state's lifetime. One fixed slot per running request; no paging, no eviction.
    """

    def __init__(
        self,
        group: LinearGatedDeltaGroupConfig,
        num_slots: int,
        dtype: torch.dtype,
        device: torch.device,
        tp_size: int | None = None,
    ) -> None:
        if tp_size is None:
            tp_size = get_tp_info().size

        self._group = group
        self._num_slots = num_slots
        self._device = device
        self._conv_dtype = dtype

        n_layers, local_conv_dim, local_v_heads = _linear_local_dims(group, tp_size)

        # conv left-context: the last (kernel-1) timesteps of the conv input stream.
        self.conv_states = torch.zeros(
            (n_layers, num_slots, local_conv_dim, group.conv_kernel_dim - 1),
            dtype=dtype,
            device=device,
        )
        # SSM recurrent state. fp32 by default (matches HF mamba_ssm_dtype); the dtype is
        # overridable via FREETOKEN_MAMBA_SSM_DTYPE (see ssm_state_dtype).
        self.recurrent_states = torch.zeros(
            (n_layers, num_slots, local_v_heads, group.key_head_dim, group.value_head_dim),
            dtype=ssm_state_dtype(),
            device=device,
        )
        self._local_index = {layer_id: i for i, layer_id in enumerate(group.layer_ids)}

        # Free-list allocator over slots 1..num_slots-1 (slot 0 reserved as a padding sink,
        # sglang MambaPool convention). Live working slots, ping-pong track slots, and
        # radix-tree-donated snapshots are all drawn from this single free-list, so memory
        # flows between them by demand. Unused by the op harness (which assigns slots by hand).
        self.padding_slot = 0
        self._free_slots: list[int] = list(range(1, num_slots))
        self._next_transaction_id = 1
        self._active_transactions: dict[int, LinearStateTransaction] = {}
        self._active_live_slots: set[int] = set()

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    def alloc(self, n: int = 1) -> list[int]:
        """Pop ``n`` free slot ids (LIFO). Raises if the pool is exhausted."""
        if n > len(self._free_slots):
            raise RuntimeError(
                f"LinearStatePool exhausted: need {n}, have {len(self._free_slots)}"
            )
        return [self._free_slots.pop() for _ in range(n)]

    def reclaim_all_slots(self) -> None:
        """Restore the free-list to all non-padding slots. Idle-only: the caller (e.g. a
        CacheManager rebuild that discards the tree owning donated snapshots) must guarantee no
        running request holds a slot, otherwise live state would be handed out twice."""
        if self._active_transactions:
            raise RuntimeError("cannot reclaim LinearStatePool with active transactions")
        self._free_slots = list(range(1, self._num_slots))

    def rebuild(self, num_slots: int) -> None:
        """Reallocate the conv + recurrent state tensors for ``num_slots`` slots IN PLACE.

        Geometry (layers, conv dim, head dims) and dtypes are taken from the existing
        tensors; only the slot count changes. Object identity is preserved so cached
        references (ctx.linear_state_pool) stay valid. Idle-only and destructive: every
        live/snapshot state is dropped, so the caller must guarantee no running request
        holds a slot and the radix tree owning donated snapshots is discarded too.
        """
        if self._active_transactions:
            raise RuntimeError("cannot rebuild LinearStatePool with active transactions")
        n_layers, _, local_conv_dim, km1 = self.conv_states.shape
        _, _, local_v_heads, key_head_dim, value_head_dim = self.recurrent_states.shape
        conv_dtype, rec_dtype = self.conv_states.dtype, self.recurrent_states.dtype
        device = self._device
        self.conv_states = None
        self.recurrent_states = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        self.conv_states = torch.zeros(
            (n_layers, num_slots, local_conv_dim, km1), dtype=conv_dtype, device=device
        )
        self.recurrent_states = torch.zeros(
            (n_layers, num_slots, local_v_heads, key_head_dim, value_head_dim),
            dtype=rec_dtype,
            device=device,
        )
        self._num_slots = num_slots
        self._free_slots = list(range(1, num_slots))

    def free(self, slots) -> None:
        """Return slot ids to the free-list. Accepts an int, list, or 1-D tensor."""
        if isinstance(slots, torch.Tensor):
            slots = slots.flatten().tolist()
        elif isinstance(slots, int):
            slots = [slots]
        self._free_slots.extend(int(s) for s in slots)

    def clear_slots(self, slots) -> None:
        """Zero conv + recurrent state at ``slots`` across all linear layers (fresh sequence)."""
        if isinstance(slots, (list, tuple)):
            slots = torch.as_tensor(slots, dtype=torch.long, device=self._device)
        self.conv_states[:, slots] = 0
        self.recurrent_states[:, slots] = 0

    def copy_from(self, src: int, dst: int) -> None:
        """Copy a whole-sequence snapshot (conv + recurrent, all layers) from slot ``src`` to
        ``dst``. Used for COW-on-restore (donated snapshot -> fresh live slot)."""
        self.conv_states[:, dst].copy_(self.conv_states[:, src])
        self.recurrent_states[:, dst].copy_(self.recurrent_states[:, src])

    def begin_transaction(self, live_slot: int) -> LinearStateTransaction:
        """Snapshot live conv + recurrent state before a tentative target verification.

        One scratch slot is allocated per in-flight request. The snapshot must precede every
        kernel that can mutate live state; on a partial accept we restore it and require replay
        of the accepted prefix rather than pretending that GDN supports per-token commit.
        """
        if live_slot == self.padding_slot or not 0 <= live_slot < self._num_slots:
            raise ValueError(f"invalid live GDN slot {live_slot}")
        if live_slot in self._active_live_slots:
            raise RuntimeError(f"live GDN slot {live_slot} already has an active transaction")
        scratch_slot = self.alloc(1)[0]
        transaction = LinearStateTransaction(
            transaction_id=self._next_transaction_id,
            live_slot=live_slot,
            scratch_slot=scratch_slot,
        )
        self._next_transaction_id += 1
        try:
            self.copy_from(live_slot, scratch_slot)
        except Exception:
            self.free(scratch_slot)
            raise
        self._active_transactions[transaction.transaction_id] = transaction
        self._active_live_slots.add(live_slot)
        return transaction

    def resolve_transaction(
        self,
        transaction: LinearStateTransaction,
        *,
        accepted_tokens: int,
        verified_tokens: int,
    ) -> LinearStateTransactionResult:
        """Commit a full accept or restore a partial/rejected verify.

        Partial acceptance is intentionally restore-and-replay. The returned flag is the
        scheduler contract that prevents token publication until accepted-prefix replay has
        rebuilt live GDN state.
        """
        self._require_active(transaction)
        if not 1 <= verified_tokens <= 8:
            raise ValueError(f"verified token count must be 1..8, got {verified_tokens}")
        if not 0 <= accepted_tokens <= verified_tokens:
            raise ValueError(
                f"accepted token count must be 0..{verified_tokens}, got {accepted_tokens}"
            )
        replay_required = 0 < accepted_tokens < verified_tokens
        if accepted_tokens < verified_tokens:
            self.copy_from(transaction.scratch_slot, transaction.live_slot)
        self.release_transaction(transaction)
        return LinearStateTransactionResult(
            accepted_tokens=accepted_tokens,
            verified_tokens=verified_tokens,
            replay_required=replay_required,
        )

    def abort_transaction(self, transaction: LinearStateTransaction) -> None:
        """Restore the snapshot and release scratch; safe after prior release/resolve."""
        if not transaction.active:
            return
        self._require_active(transaction)
        self.copy_from(transaction.scratch_slot, transaction.live_slot)
        self.release_transaction(transaction)

    def release_transaction(self, transaction: LinearStateTransaction) -> None:
        """Release scratch without changing live state. Idempotent for cleanup paths."""
        if not transaction.active:
            return
        self._require_active(transaction)
        self._active_transactions.pop(transaction.transaction_id)
        self._active_live_slots.remove(transaction.live_slot)
        self.free(transaction.scratch_slot)
        transaction.active = False

    def _require_active(self, transaction: LinearStateTransaction) -> None:
        if self._active_transactions.get(transaction.transaction_id) is not transaction:
            raise RuntimeError("LinearStateTransaction does not belong to this pool")

    def is_linear_layer(self, layer_id: int) -> bool:
        return layer_id in self._local_index

    def local_index(self, layer_id: int) -> int:
        return self._local_index[layer_id]

    def conv_state(self, layer_id: int, table_idx: int) -> torch.Tensor:
        return self.conv_states[self._local_index[layer_id], table_idx]

    def recurrent_state(self, layer_id: int, table_idx: int) -> torch.Tensor:
        return self.recurrent_states[self._local_index[layer_id], table_idx]

    def reset(self, table_idx: int) -> None:
        """Zero a slot across all linear layers (new request takes this table_idx)."""
        self.conv_states[:, table_idx].zero_()
        self.recurrent_states[:, table_idx].zero_()

    @property
    def num_linear_layers(self) -> int:
        return len(self._local_index)

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def device(self) -> torch.device:
        return self._device

    def bytes_per_slot(self) -> int:
        """Total state bytes for one request (all linear layers)."""
        per = (
            self.conv_states[:, 0].numel() * self.conv_states.element_size()
            + self.recurrent_states[:, 0].numel() * self.recurrent_states.element_size()
        )
        return int(per)


def linear_state_bytes_per_req(
    group: LinearGatedDeltaGroupConfig,
    tp_size: int,
    dtype: torch.dtype,
) -> int:
    """Linear-state bytes for one request across all linear layers (TP-local)."""
    n_layers, local_conv_dim, local_v_heads = _linear_local_dims(group, tp_size)

    conv_elems = local_conv_dim * (group.conv_kernel_dim - 1)
    rec_elems = local_v_heads * group.key_head_dim * group.value_head_dim
    conv_bytes = conv_elems * dtype.itemsize  # conv state in model dtype
    rec_bytes = rec_elems * ssm_state_dtype().itemsize  # recurrent state (default fp32)
    return int(n_layers * (conv_bytes + rec_bytes))


__all__ = [
    "LinearStatePool",
    "LinearStateTransaction",
    "LinearStateTransactionResult",
    "linear_state_bytes_per_req",
]


def state_pool_bytes(config, num_slots: int | None = None) -> int:
    """Total GDN state-pool bytes at ``num_slots`` PHYSICAL slots (default: the startup
    slot count). The engine adds this to the KV family's fixed cost when budgeting --
    the state pool is a sibling pool, not a KV tier."""
    linear_group = config.model_config.linear_attention_group()
    if linear_group is None:
        return 0
    slots = num_slots if num_slots is not None else _linear_pool_num_slots(config)
    return linear_state_bytes_per_req(linear_group, config.tp_info.size, config.dtype) * slots


def _linear_pool_num_slots(config) -> int:
    """LinearStatePool slot count. Hybrid-radix non-evictable peak is 4 slots per running request
    (1 live + 2 ping-pong + 1 committed snapshot locked through decode), plus a cross-request
    snapshot cache and a padding sink; naive GDN keeps the old (max_running_req + 1).

    Tentative verification borrows its short-lived scratch from the same free-list. Admission
    must defer a speculative block when no scratch is available; changing the standing floor
    would break the existing cache-budget contract.
    """
    mr = config.max_running_req
    if config.cache_type != "hybrid_radix":
        return mr + 1  # live + dummy/padding
    ratio = config.linear_state_cache_ratio
    n_cache = max(4, int(ratio * mr))
    return 4 * mr + n_cache + 1


def _linear_pool_min_slots(config) -> int:
    """Floor on LinearStatePool slots that still runs: the non-evictable working set with a
    zero snapshot cache. Hybrid-radix needs 4 per running request (1 live + 2 ping-pong + 1
    committed snapshot locked through decode) + the padding sink; naive needs 1 per request +
    padding. Below this, a full max_running_req batch can't get its slots and admission
    deadlocks -- so a runtime rebuild rejects a smaller request."""
    mr = config.max_running_req
    if config.cache_type != "hybrid_radix":
        return mr + 1
    return 4 * mr + 1

# SPDX-License-Identifier: Apache-2.0
"""FreeToken-style safetensors reader for DFlash2 draft checkpoints."""

from __future__ import annotations

from collections.abc import Iterator

import safetensors
import torch
from tqdm import tqdm

from freetoken.distributed import get_tp_info
from freetoken.models.loader import (
    MergeRule,
    iter_merged_tensors,
    iter_weight_files,
    shard_tensor,
)
from freetoken.utils import cached_load_hf_config

from .config import parse_config

_MERGE_RULES = {
    ".q_proj": MergeRule(".qkv_proj", "q", ("q", "k", "v")),
    ".k_proj": MergeRule(".qkv_proj", "k", ("q", "k", "v")),
    ".v_proj": MergeRule(".qkv_proj", "v", ("q", "k", "v")),
    ".gate_proj": MergeRule(".gate_up_proj", "gate", ("gate", "up")),
    ".up_proj": MergeRule(".gate_up_proj", "up", ("gate", "up")),
}

_ALIASES = {
    "encoder.fc.weight": "fc.weight",
    "encoder.output_norm_enc.weight": "hidden_norm.weight",
}


def _normalize_name(name: str) -> str:
    normalized = name.removeprefix("model.")
    return _ALIASES.get(normalized, normalized)


def iter_weights(
    model_path: str,
    device: torch.device,
    *,
    include_moe_experts: bool,
    include_non_moe: bool,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield TP-sharded, projection-fused tensors for the executable draft model."""

    del include_moe_experts
    if not include_non_moe:
        return

    config = parse_config(cached_load_hf_config(model_path))
    tp_info = get_tp_info()

    def sharded_tensors() -> Iterator[tuple[str, torch.Tensor]]:
        for file in tqdm(
            iter_weight_files(model_path),
            desc="Loading DFlash2 draft weights",
            disable=not tp_info.is_primary(),
        ):
            with safetensors.safe_open(file, framework="pt", device=str(device)) as handle:
                for raw_name in handle.keys():
                    name = _normalize_name(raw_name)
                    tensor = shard_tensor(
                        name,
                        handle.get_tensor(raw_name),
                        rank=tp_info.rank,
                        world_size=tp_info.size,
                        num_kv_heads=config.num_kv_heads,
                    )
                    yield name, tensor

    yield from iter_merged_tensors(
        sharded_tensors(),
        _MERGE_RULES,
        model_name="dflash2",
    )


__all__ = ["iter_weights"]

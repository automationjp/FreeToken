# SPDX-License-Identifier: Apache-2.0
"""Executable FreeToken DFlash2 draft model.

The checkpoint topology and math are pinned to SGLang
``6afb5e17712e2e90b60ba8456ca893e529316869`` and vLLM
``fe755c88995ad468882517b6c4bdd60138d46a3a``.  The explicit-attention path is
also the CPU reference fallback: target features are fused, projected to each
draft layer's context K/V, and attended together with the anchor/mask block.
An optimized serving adapter can pre-materialize the same K/V tensors in the
FreeToken cache without changing model semantics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from freetoken.distributed import DistributedCommunicator, try_get_tp_info
from freetoken.layers.base import BaseOP, OPList
from freetoken.models.blocks import BaseLLMModel
from freetoken.speculative.dflash2 import (
    grouped_dynamic_depthwise_conv,
    select_dflash2_candidates,
    validate_anchor_mask_inputs,
)

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


_RAW_STACKED_COMPONENTS = {
    "q_proj": ("qkv_proj", 0),
    "k_proj": ("qkv_proj", 1),
    "v_proj": ("qkv_proj", 2),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
}
_STACKED_ORDER = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}
_ALIASES = {
    "encoder.fc.weight": "fc.weight",
    "encoder.output_norm_enc.weight": "hidden_norm.weight",
}


def _with_prefix(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _rms_norm(
    hidden_states: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    compute = hidden_states.float()
    normalized = compute * torch.rsqrt(
        compute.square().mean(dim=-1, keepdim=True) + eps
    )
    return (normalized * weight.float()).to(hidden_states.dtype)


def _apply_neox_rope(
    states: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    base: float,
) -> torch.Tensor:
    """Pure-Torch Qwen3 RoPE matching the oracle's ``is_neox_style=True``."""

    half = head_dim // 2
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, head_dim, 2, device=states.device, dtype=torch.float32)
            / head_dim
        )
    )
    frequencies = positions.float().unsqueeze(-1) * inv_freq
    cos = frequencies.cos().unsqueeze(-2)
    sin = frequencies.sin().unsqueeze(-2)
    first, second = states.float().split(half, dim=-1)
    rotated = torch.cat(
        (first * cos - second * sin, second * cos + first * sin), dim=-1
    )
    return rotated.to(states.dtype)


class _Linear(BaseOP):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        local_input_size: int | None = None,
        local_output_size: int | None = None,
        reduce_output: bool = False,
    ) -> None:
        self.full_input_size = int(input_size)
        self.full_output_size = int(output_size)
        self.local_input_size = int(local_input_size or input_size)
        self.local_output_size = int(local_output_size or output_size)
        self.weight = torch.empty(
            self.local_output_size,
            self.local_input_size,
            dtype=torch.bfloat16,
        )
        self._reduce_output = bool(reduce_output)
        self._communicator = (
            DistributedCommunicator() if self._reduce_output else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = F.linear(hidden_states, self.weight)
        if self._communicator is not None:
            output = self._communicator.all_reduce(output)
        return output


class _RMSNorm(BaseOP):
    def __init__(self, hidden_size: int, eps: float) -> None:
        self.weight = torch.empty(hidden_size, dtype=torch.bfloat16)
        self._eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _rms_norm(hidden_states, self.weight, self._eps)


class DFlashGroupedConv(BaseOP):
    """Oracle-equivalent grouped dynamic depthwise convolution wrapper."""

    def __init__(
        self,
        *,
        hidden_size: int,
        block_size: int,
        taps: int,
        group_size: int,
    ) -> None:
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}"
            )
        self.block_size = int(block_size)
        self.taps = int(taps)
        self.group_size = int(group_size)
        self.num_groups = hidden_size // group_size
        self.base_kernel = torch.empty(
            2, self.taps, hidden_size, dtype=torch.bfloat16
        )
        self.kernel_projection = _Linear(
            hidden_size,
            2 * self.taps * self.num_groups,
        )

    def _convolve(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        side: int,
        trace_inputs: list[torch.Tensor] | None,
        trace_outputs: list[torch.Tensor] | None,
    ) -> torch.Tensor:
        output = grouped_dynamic_depthwise_conv(
            hidden_states,
            coefficients,
            self.base_kernel[side],
            group_size=self.group_size,
            block_size=self.block_size,
        )
        if trace_inputs is not None and trace_outputs is not None:
            trace_inputs.append(hidden_states)
            trace_outputs.append(output)
        return output

    def prepare(
        self,
        hidden_states: torch.Tensor,
        *,
        trace_inputs: list[torch.Tensor] | None = None,
        trace_outputs: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection.forward(hidden_states).reshape(
            hidden_states.shape[0],
            2,
            self.taps,
            self.num_groups,
        )
        return (
            self._convolve(
                hidden_states,
                coefficients[:, 0],
                side=0,
                trace_inputs=trace_inputs,
                trace_outputs=trace_outputs,
            ),
            coefficients[:, 1],
        )

    def finish(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        trace_inputs: list[torch.Tensor] | None = None,
        trace_outputs: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self._convolve(
            hidden_states,
            coefficients,
            side=1,
            trace_inputs=trace_inputs,
            trace_outputs=trace_outputs,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        side: int,
    ) -> torch.Tensor:
        return self._convolve(
            hidden_states,
            coefficients,
            side=side,
            trace_inputs=None,
            trace_outputs=None,
        )


class DFlashAttention(BaseOP):
    """Qwen3 GQA attention over fused target context and one query block."""

    def __init__(self, config: ModelConfig, *, world_size: int) -> None:
        if config.num_qo_heads % world_size:
            raise ValueError(
                f"num_attention_heads={config.num_qo_heads} must divide TP={world_size}"
            )
        if config.num_kv_heads >= world_size:
            if config.num_kv_heads % world_size:
                raise ValueError(
                    f"num_key_value_heads={config.num_kv_heads} must divide TP={world_size}"
                )
            local_kv_heads = config.num_kv_heads // world_size
        else:
            if world_size % config.num_kv_heads:
                raise ValueError(
                    f"TP={world_size} must divide by num_key_value_heads={config.num_kv_heads}"
                )
            local_kv_heads = 1

        self.num_heads = config.num_qo_heads // world_size
        self.num_kv_heads = local_kv_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = _Linear(
            config.hidden_size,
            self.q_size + 2 * self.kv_size,
        )
        self.o_proj = _Linear(
            config.num_qo_heads * self.head_dim,
            config.hidden_size,
            local_input_size=self.q_size,
            reduce_output=world_size > 1,
        )
        self.q_norm = _RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = _RMSNorm(self.head_dim, config.rms_norm_eps)
        self._rope_base = float(config.rotary_config.base)
        self._scale = self.head_dim**-0.5

    def _project(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = self.qkv_proj.forward(hidden_states)
        return qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)

    def context_kv(
        self,
        context_hidden: torch.Tensor,
        context_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, key, value = self._project(context_hidden)
        batch_size, num_context, _ = key.shape
        key = key.view(
            batch_size, num_context, self.num_kv_heads, self.head_dim
        )
        key = self.k_norm.forward(key)
        key = _apply_neox_rope(
            key,
            context_positions,
            head_dim=self.head_dim,
            base=self._rope_base,
        )
        value = value.view(
            batch_size, num_context, self.num_kv_heads, self.head_dim
        )
        return key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        context_hidden: torch.Tensor,
        context_positions: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, query_length, _ = hidden_states.shape
        query, query_key, query_value = self._project(hidden_states)
        query = query.view(
            batch_size, query_length, self.num_heads, self.head_dim
        )
        query_key = query_key.view(
            batch_size, query_length, self.num_kv_heads, self.head_dim
        )
        query_value = query_value.view(
            batch_size, query_length, self.num_kv_heads, self.head_dim
        )
        query = self.q_norm.forward(query)
        query_key = self.k_norm.forward(query_key)
        query = _apply_neox_rope(
            query, positions, head_dim=self.head_dim, base=self._rope_base
        )
        query_key = _apply_neox_rope(
            query_key,
            positions,
            head_dim=self.head_dim,
            base=self._rope_base,
        )

        context_key, context_value = self.context_kv(
            context_hidden, context_positions
        )
        key = torch.cat((context_key, query_key), dim=1)
        value = torch.cat((context_value, query_value), dim=1)
        if self.num_heads != self.num_kv_heads:
            repeats = self.num_heads // self.num_kv_heads
            key = key.repeat_interleave(repeats, dim=2)
            value = value.repeat_interleave(repeats, dim=2)

        scores = torch.einsum(
            "bqhd,bkhd->bhqk", query.float(), key.float()
        ) * self._scale
        probabilities = torch.softmax(scores, dim=-1)
        attended = torch.einsum(
            "bhqk,bkhd->bqhd", probabilities, value.float()
        ).to(hidden_states.dtype)
        return self.o_proj.forward(attended.flatten(-2))


class DFlashMLP(BaseOP):
    def __init__(self, config: ModelConfig, *, world_size: int) -> None:
        if config.intermediate_size % world_size:
            raise ValueError(
                f"intermediate_size={config.intermediate_size} must divide TP={world_size}"
            )
        local_intermediate = config.intermediate_size // world_size
        self.gate_up_proj = _Linear(
            config.hidden_size,
            2 * config.intermediate_size,
            local_output_size=2 * local_intermediate,
        )
        self.down_proj = _Linear(
            config.intermediate_size,
            config.hidden_size,
            local_input_size=local_intermediate,
            reduce_output=world_size > 1,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj.forward(hidden_states).chunk(2, dim=-1)
        return self.down_proj.forward(F.silu(gate) * up)


class DFlashDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, *, world_size: int) -> None:
        args = config.dflash2_args
        conv_args = {
            "hidden_size": config.hidden_size,
            "block_size": args.block_size,
            "taps": args.conv_kernel_size,
            "group_size": args.conv_group_size,
        }
        self.input_layernorm = _RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.self_attn = DFlashAttention(config, world_size=world_size)
        self.post_attention_layernorm = _RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.mlp = DFlashMLP(config, world_size=world_size)
        self.attention_conv = DFlashGroupedConv(**conv_args)
        self.mlp_conv = DFlashGroupedConv(**conv_args)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        context_hidden: torch.Tensor,
        context_positions: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        trace_inputs: list[torch.Tensor] | None = None,
        trace_outputs: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
        else:
            residual = residual + hidden_states
        hidden_states = self.input_layernorm.forward(residual)

        flat = hidden_states.flatten(0, 1)
        flat, coefficients = self.attention_conv.prepare(
            flat,
            trace_inputs=trace_inputs,
            trace_outputs=trace_outputs,
        )
        hidden_states = flat.view_as(hidden_states)
        hidden_states = self.self_attn.forward(
            hidden_states,
            positions=positions,
            context_hidden=context_hidden,
            context_positions=context_positions,
        )
        flat = self.attention_conv.finish(
            hidden_states.flatten(0, 1),
            coefficients,
            trace_inputs=trace_inputs,
            trace_outputs=trace_outputs,
        )
        hidden_states = flat.view_as(hidden_states)

        residual = residual + hidden_states
        hidden_states = self.post_attention_layernorm.forward(residual)
        flat = hidden_states.flatten(0, 1)
        flat, coefficients = self.mlp_conv.prepare(
            flat,
            trace_inputs=trace_inputs,
            trace_outputs=trace_outputs,
        )
        hidden_states = self.mlp.forward(flat.view_as(hidden_states))
        flat = self.mlp_conv.finish(
            hidden_states.flatten(0, 1),
            coefficients,
            trace_inputs=trace_inputs,
            trace_outputs=trace_outputs,
        )
        return flat.view_as(hidden_states), residual


class CandidateSelector(BaseOP):
    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
    ) -> None:
        self.predecessor_codebook = torch.empty(
            vocab_size, rank, dtype=torch.bfloat16
        )
        self.successor_codebook = torch.empty(
            vocab_size, rank, dtype=torch.bfloat16
        )
        self.hidden_projection = _Linear(hidden_size, rank)
        self.top_k = int(top_k)

    def forward(
        self,
        *,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        temperature: float | torch.Tensor,
        uniforms: torch.Tensor | None,
    ):
        return select_dflash2_candidates(
            unary_logits,
            hidden_states,
            self.predecessor_codebook,
            self.successor_codebook,
            anchor_token_ids,
            hidden_projection=self.hidden_projection.weight,
            top_k=self.top_k,
            temperature=temperature,
            uniforms=uniforms,
        )


@dataclass(frozen=True)
class DFlash2ForwardOutput:
    token_ids: torch.Tensor
    q: torch.Tensor
    candidate_ids: torch.Tensor
    selector_scores: torch.Tensor
    unary_logits: torch.Tensor
    hidden_states: torch.Tensor
    fused_target_hidden: torch.Tensor
    layer_hidden_states: tuple[torch.Tensor, ...] = ()
    conv_inputs: tuple[torch.Tensor, ...] = ()
    conv_outputs: tuple[torch.Tensor, ...] = ()


def _normalize_checkpoint_name(name: str, prefix: str) -> str:
    if prefix:
        expected_prefix = f"{prefix}."
        if not name.startswith(expected_prefix):
            return name
        name = name[len(expected_prefix) :]
    name = name.removeprefix("model.")
    return _ALIASES.get(name, name)


def _stack_raw_checkpoint(
    state_dict: dict[str, torch.Tensor],
    *,
    prefix: str,
) -> tuple[dict[str, torch.Tensor], set[str]]:
    direct: dict[str, torch.Tensor] = {}
    components: dict[str, dict[str, torch.Tensor]] = {}
    consumed: set[str] = set()
    for raw_name, tensor in state_dict.items():
        name = _normalize_checkpoint_name(raw_name, prefix)
        if name == raw_name and prefix and not raw_name.startswith(f"{prefix}."):
            continue
        consumed.add(raw_name)
        component_match = None
        for component, (stacked, _) in _RAW_STACKED_COMPONENTS.items():
            suffix = f".{component}.weight"
            if name.endswith(suffix):
                component_match = (component, stacked, name[: -len(suffix)])
                break
        if component_match is None:
            if name in direct:
                raise RuntimeError(f"duplicate DFlash2 checkpoint key {name}")
            direct[name] = tensor
            continue
        component, stacked, base = component_match
        stacked_name = f"{base}.{stacked}.weight"
        components.setdefault(stacked_name, {})[component] = tensor

    for stacked_name, parts in components.items():
        stacked_kind = stacked_name.rsplit(".", 2)[-2]
        order = _STACKED_ORDER[stacked_kind]
        missing = [name for name in order if name not in parts]
        if missing:
            raise RuntimeError(
                f"incomplete DFlash2 stacked weight {stacked_name}: missing={missing}"
            )
        if stacked_name in direct:
            raise RuntimeError(
                f"duplicate raw and fused DFlash2 weight {stacked_name}"
            )
        direct[stacked_name] = torch.cat([parts[name] for name in order], dim=0)
    return direct, consumed


class DFlash2DraftModel(BaseLLMModel):
    """Five-layer executable draft with dynamic conv and candidate selection."""

    supports_engine_execution = True

    def __init__(self, config: ModelConfig):
        if config.dflash2_args is None:
            raise ValueError("DFlash2DraftModel requires ModelConfig.dflash2_args")
        args = config.dflash2_args
        if config.num_layers != 5 or len(args.target_layer_ids) != 5:
            raise ValueError(
                "published DFlash2 checkpoint requires five draft and target feature layers"
            )
        if config.hidden_size % args.conv_group_size:
            raise ValueError(
                f"conv_group_size={args.conv_group_size} must divide hidden_size={config.hidden_size}"
            )
        tp = try_get_tp_info()
        world_size = tp.size if tp is not None else 1
        self.candidate_selector = CandidateSelector(
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            rank=args.selector_rank,
            top_k=args.selector_top_k,
        )
        self.fc = _Linear(
            len(args.target_layer_ids) * config.hidden_size,
            config.hidden_size,
        )
        self.hidden_norm = _RMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.layers = OPList(
            [
                DFlashDecoderLayer(config, world_size=world_size)
                for _ in range(config.num_layers)
            ]
        )
        self.norm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self._config = config
        self._weights_loaded = False
        super().__init__()

    @property
    def weights_loaded(self) -> bool:
        return self._weights_loaded

    def project_target_hidden(
        self,
        target_hidden_states: Sequence[torch.Tensor] | torch.Tensor,
    ) -> torch.Tensor:
        args = self._config.dflash2_args
        if isinstance(target_hidden_states, torch.Tensor):
            concatenated = target_hidden_states
        else:
            if len(target_hidden_states) != len(args.target_layer_ids):
                raise ValueError(
                    "DFlash2 requires target hidden states from layers "
                    f"{args.target_layer_ids}, got {len(target_hidden_states)} tensors"
                )
            first_shape = target_hidden_states[0].shape
            if any(tensor.shape != first_shape for tensor in target_hidden_states):
                raise ValueError("all DFlash2 target hidden tensors must share a shape")
            concatenated = torch.cat(tuple(target_hidden_states), dim=-1)

        expected = len(args.target_layer_ids) * self._config.hidden_size
        if concatenated.ndim != 3 or concatenated.shape[-1] != expected:
            raise ValueError(
                "DFlash2 target hidden shape mismatch: expected "
                f"[batch, context, {expected}], got {tuple(concatenated.shape)}"
            )
        projected = self.fc.forward(concatenated)
        return self.hidden_norm.forward(projected)

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        prefix: str = "",
        _internal: bool = False,
    ) -> None:
        expected = super().state_dict()
        provided, consumed = _stack_raw_checkpoint(state_dict, prefix=prefix)
        missing = sorted(set(expected) - set(provided))
        unexpected = sorted(set(provided) - set(expected))
        untouched = sorted(set(state_dict) - consumed)
        if missing or unexpected or (untouched and not _internal):
            raise RuntimeError(
                "DFlash2 checkpoint schema mismatch: "
                f"missing={missing}, unexpected={unexpected + untouched}"
            )
        for name, tensor in provided.items():
            expected_tensor = expected[name]
            if tuple(tensor.shape) != tuple(expected_tensor.shape):
                raise ValueError(
                    f"DFlash2 weight {name} shape mismatch: expected "
                    f"{tuple(expected_tensor.shape)}, got {tuple(tensor.shape)}"
                )
            if tensor.dtype != expected_tensor.dtype:
                raise ValueError(
                    f"DFlash2 weight {name} dtype mismatch: expected "
                    f"{expected_tensor.dtype}, got {tensor.dtype}"
                )

        loadable = dict(provided)
        super().load_state_dict(loadable)
        if loadable:
            raise RuntimeError(
                f"DFlash2 loader left unconsumed keys: {sorted(loadable)}"
            )
        for raw_name in consumed:
            state_dict.pop(raw_name)
        self._weights_loaded = True
        if not _internal and state_dict:
            raise RuntimeError(f"Unexpected keys in state_dict: {list(state_dict)}")

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        target_hidden_states: Sequence[torch.Tensor] | torch.Tensor,
        target_positions: torch.Tensor,
        embedding_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        temperature: float | torch.Tensor = 0.0,
        uniforms: torch.Tensor | None = None,
        return_intermediates: bool = False,
    ) -> DFlash2ForwardOutput:
        if not self._weights_loaded:
            raise RuntimeError("DFlash2 weights must be loaded before forward")
        args = self._config.dflash2_args
        validate_anchor_mask_inputs(
            input_ids,
            positions,
            block_size=args.block_size,
            mask_token_id=args.mask_token_id,
            vocab_size=self._config.vocab_size,
            max_position=args.max_position,
        )
        if embedding_weight.shape != (
            self._config.vocab_size,
            self._config.hidden_size,
        ):
            raise ValueError(
                "DFlash2 target embedding shape mismatch: "
                f"got {tuple(embedding_weight.shape)}"
            )
        if lm_head_weight.shape != embedding_weight.shape:
            raise ValueError(
                "DFlash2 target lm_head must match the target embedding shape"
            )
        if (
            embedding_weight.dtype != self.fc.weight.dtype
            or lm_head_weight.dtype != self.fc.weight.dtype
        ):
            raise ValueError("DFlash2 model, embedding, and lm_head dtypes must match")

        fused_target_hidden = self.project_target_hidden(target_hidden_states)
        batch_size, context_length, _ = fused_target_hidden.shape
        if target_positions.shape != (batch_size, context_length):
            raise ValueError(
                "DFlash2 target_positions shape mismatch: expected "
                f"{(batch_size, context_length)}, got {tuple(target_positions.shape)}"
            )
        if context_length > args.sliding_window:
            raise ValueError(
                "DFlash2 explicit context exceeds the trained sliding window: "
                f"{context_length} > {args.sliding_window}"
            )

        hidden_states = F.embedding(input_ids, embedding_weight)
        residual: torch.Tensor | None = None
        layer_outputs: list[torch.Tensor] | None = (
            [] if return_intermediates else None
        )
        conv_inputs: list[torch.Tensor] | None = (
            [] if return_intermediates else None
        )
        conv_outputs: list[torch.Tensor] | None = (
            [] if return_intermediates else None
        )
        for layer in self.layers.op_list:
            hidden_states, residual = layer.forward(
                positions,
                hidden_states,
                fused_target_hidden,
                target_positions,
                residual,
                trace_inputs=conv_inputs,
                trace_outputs=conv_outputs,
            )
            if layer_outputs is not None:
                layer_outputs.append(hidden_states)

        assert residual is not None
        hidden_states = self.norm.forward(residual + hidden_states)
        prediction_hidden = hidden_states[:, 1:, :]
        # SGLang's DFlash2 selector deliberately scores the target-head top-k
        # in fp32, even when draft/head weights are bf16.
        unary_logits = F.linear(prediction_hidden, lm_head_weight).float()
        selection = self.candidate_selector.forward(
            unary_logits=unary_logits,
            hidden_states=prediction_hidden,
            anchor_token_ids=input_ids[:, 0],
            temperature=temperature,
            uniforms=uniforms,
        )
        return DFlash2ForwardOutput(
            token_ids=selection.token_ids,
            q=selection.q,
            candidate_ids=selection.candidate_ids,
            selector_scores=selection.transition_scores,
            unary_logits=selection.unary_logits,
            hidden_states=hidden_states,
            fused_target_hidden=fused_target_hidden,
            layer_hidden_states=tuple(layer_outputs or ()),
            conv_inputs=tuple(conv_inputs or ()),
            conv_outputs=tuple(conv_outputs or ()),
        )


__all__ = [
    "CandidateSelector",
    "DFlash2DraftModel",
    "DFlash2ForwardOutput",
    "DFlashGroupedConv",
]

# SPDX-License-Identifier: Apache-2.0
"""Validated configuration for the published Qwen3.8-27B DFlash2 drafter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from freetoken.models.config import ModelConfig, RotaryConfig

_MISSING = object()
_TARGET_LAYER_IDS = (5, 19, 33, 47, 61)
_MASK_TOKEN_CONTENT = "<|audio_start|>"


def _get(value: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(value, Mapping):
        if default is _MISSING:
            return value[name]
        return value.get(name, default)
    if default is _MISSING:
        return getattr(value, name)
    return getattr(value, name, default)


def _expect(name: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise ValueError(
            f"DFlash2 {name} contract mismatch: expected {expected!r}, got {actual!r}"
        )


def _rope_contract(config: Any) -> tuple[float, str]:
    rope = _get(config, "rope_parameters", None) or _get(
        config, "rope_scaling", None
    ) or {}
    theta = _get(rope, "rope_theta", _get(config, "rope_theta", None))
    rope_type = _get(rope, "rope_type", "default")
    return float(theta), str(rope_type)


@dataclass(frozen=True)
class DFlash2Config:
    """Typed algorithm and checkpoint contract used by pure DFlash2 components."""

    target_layer_ids: tuple[int, ...]
    block_size: int
    num_draft_layers: int
    num_target_layers: int
    sliding_window: int
    mask_token_id: int
    conv_kernel_size: int
    conv_group_size: int
    selector_top_k: int
    selector_rank: int
    hidden_size: int
    vocab_size: int
    head_dim: int
    target_head_dim: int
    target_rotary_dim: int
    target_rope_interleaved: bool
    max_position: int
    rope_theta: float
    rope_type: str

    @classmethod
    def from_hf_config(
        cls,
        draft_hf_config: Any,
        *,
        target_hf_config: Any | None = None,
        tokenizer_config: Any | None = None,
    ) -> DFlash2Config:
        """Parse and reject any checkpoint pairing outside the published contract."""

        _expect(
            "architectures",
            list(_get(draft_hf_config, "architectures", [])),
            ["DFlash2DraftModel"],
        )
        _expect("model_type", _get(draft_hf_config, "model_type", None), "qwen3")
        _expect("is_causal", bool(_get(draft_hf_config, "is_causal", True)), False)
        _expect("hidden_size", int(_get(draft_hf_config, "hidden_size")), 5120)
        _expect("vocab_size", int(_get(draft_hf_config, "vocab_size")), 248320)
        _expect(
            "num_hidden_layers",
            int(_get(draft_hf_config, "num_hidden_layers")),
            5,
        )
        _expect(
            "num_target_layers",
            int(_get(draft_hf_config, "num_target_layers")),
            64,
        )
        _expect(
            "num_attention_heads",
            int(_get(draft_hf_config, "num_attention_heads")),
            32,
        )
        _expect(
            "num_key_value_heads",
            int(_get(draft_hf_config, "num_key_value_heads")),
            8,
        )
        _expect("head_dim", int(_get(draft_hf_config, "head_dim")), 128)
        _expect(
            "intermediate_size",
            int(_get(draft_hf_config, "intermediate_size")),
            17408,
        )
        _expect(
            "max_position_embeddings",
            int(_get(draft_hf_config, "max_position_embeddings")),
            262144,
        )
        _expect(
            "sliding_window",
            int(_get(draft_hf_config, "sliding_window")),
            2048,
        )

        rope_theta, rope_type = _rope_contract(draft_hf_config)
        _expect("rope_theta", rope_theta, 10_000_000.0)
        _expect("rope_type", rope_type, "default")

        algorithm = _get(draft_hf_config, "dflash_config")
        expected_algorithm = {
            "target_layer_ids": _TARGET_LAYER_IDS,
            "block_size": 8,
            "mask_token_id": 248070,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_top_k": 16,
            "selector_rank": 256,
        }
        for field, expected in expected_algorithm.items():
            actual = _get(algorithm, field, None)
            if field == "target_layer_ids" and actual is not None:
                actual = tuple(int(layer_id) for layer_id in actual)
            elif actual is not None:
                actual = int(actual)
            _expect(field, actual, expected)

        parsed = cls(
            target_layer_ids=_TARGET_LAYER_IDS,
            block_size=8,
            num_draft_layers=5,
            num_target_layers=64,
            sliding_window=2048,
            mask_token_id=248070,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_top_k=16,
            selector_rank=256,
            hidden_size=5120,
            vocab_size=248320,
            head_dim=128,
            target_head_dim=256,
            target_rotary_dim=64,
            target_rope_interleaved=True,
            max_position=262144,
            rope_theta=10_000_000.0,
            rope_type="default",
        )
        if target_hf_config is not None:
            parsed.validate_target(target_hf_config)
        if tokenizer_config is not None:
            parsed.validate_tokenizer(tokenizer_config)
        return parsed

    def validate_target(self, target_hf_config: Any) -> None:
        """Validate the Qwen3.8 target model fields shared with the draft."""

        _expect(
            "target architectures",
            list(_get(target_hf_config, "architectures", [])),
            ["Qwen3_5ForConditionalGeneration"],
        )
        _expect(
            "target model_type",
            _get(target_hf_config, "model_type", None),
            "qwen3_5",
        )
        text = _get(target_hf_config, "text_config", target_hf_config)
        _expect(
            "target text model_type",
            _get(text, "model_type", None),
            "qwen3_5_text",
        )
        _expect("target hidden_size", int(_get(text, "hidden_size")), self.hidden_size)
        _expect("target vocab_size", int(_get(text, "vocab_size")), self.vocab_size)
        _expect(
            "target num_hidden_layers",
            int(_get(text, "num_hidden_layers")),
            self.num_target_layers,
        )
        _expect(
            "target num_attention_heads",
            int(_get(text, "num_attention_heads")),
            24,
        )
        _expect(
            "target num_key_value_heads",
            int(_get(text, "num_key_value_heads")),
            4,
        )
        _expect(
            "target head_dim",
            int(_get(text, "head_dim")),
            self.target_head_dim,
        )
        _expect(
            "target max_position_embeddings",
            int(_get(text, "max_position_embeddings")),
            self.max_position,
        )
        theta, rope_type = _rope_contract(text)
        _expect("target rope_theta", theta, self.rope_theta)
        _expect("target rope_type", rope_type, self.rope_type)
        rope = _get(text, "rope_parameters", None) or {}
        partial = float(_get(rope, "partial_rotary_factor", 1.0))
        _expect("target partial_rotary_factor", partial, 0.25)
        _expect(
            "target rotary_dim",
            round(self.target_head_dim * partial),
            self.target_rotary_dim,
        )
        _expect(
            "target mrope_interleaved",
            bool(_get(rope, "mrope_interleaved", False)),
            self.target_rope_interleaved,
        )
        _expect(
            "target mrope_section",
            tuple(int(section) for section in _get(rope, "mrope_section", ())),
            (11, 11, 10),
        )
        if max(self.target_layer_ids) >= int(_get(text, "num_hidden_layers")):
            raise ValueError(
                "DFlash2 target_layer_ids reference a layer outside the target model"
            )

    def validate_tokenizer(self, tokenizer_config: Any) -> None:
        """Validate vocabulary extent, context extent, and the trained mask token."""

        tokenizer_vocab = _get(tokenizer_config, "vocab_size", None)
        if isinstance(tokenizer_config, Mapping):
            if tokenizer_vocab is not None:
                _expect("tokenizer vocab_size", int(tokenizer_vocab), self.vocab_size)
        else:
            try:
                effective_vocab = len(tokenizer_config)
            except TypeError:
                effective_vocab = tokenizer_vocab
            if effective_vocab is not None and int(effective_vocab) > self.vocab_size:
                raise ValueError(
                    "DFlash2 tokenizer effective vocab_size exceeds the model vocabulary: "
                    f"{effective_vocab} > {self.vocab_size}"
                )
            if tokenizer_vocab is not None and int(tokenizer_vocab) > self.vocab_size:
                raise ValueError(
                    "DFlash2 tokenizer base vocab_size exceeds the model vocabulary: "
                    f"{tokenizer_vocab} > {self.vocab_size}"
                )
        tokenizer_max = _get(tokenizer_config, "model_max_length", None)
        if tokenizer_max is not None:
            _expect(
                "tokenizer model_max_length",
                int(tokenizer_max),
                self.max_position,
            )
        decoder = _get(tokenizer_config, "added_tokens_decoder", None)
        if not isinstance(decoder, Mapping):
            raise ValueError(
                "DFlash2 tokenizer mask token contract requires added_tokens_decoder"
            )
        entry = decoder.get(str(self.mask_token_id), decoder.get(self.mask_token_id))
        content = _get(entry, "content", None) if entry is not None else None
        if content != _MASK_TOKEN_CONTENT:
            raise ValueError(
                "DFlash2 tokenizer mask token mismatch: "
                f"id {self.mask_token_id} must map to {_MASK_TOKEN_CONTENT!r}, got {content!r}"
            )


def parse_config(hf_config: Any) -> ModelConfig:
    """Build engine metadata for the executable DFlash2 draft model."""

    args = DFlash2Config.from_hf_config(hf_config)
    rotary = RotaryConfig(
        head_dim=args.head_dim,
        rotary_dim=args.head_dim,
        max_position=args.max_position,
        base=args.rope_theta,
        scaling=None,
    )
    return ModelConfig(
        num_layers=args.num_draft_layers,
        num_qo_heads=int(_get(hf_config, "num_attention_heads")),
        num_kv_heads=int(_get(hf_config, "num_key_value_heads")),
        head_dim=args.head_dim,
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
        intermediate_size=int(_get(hf_config, "intermediate_size")),
        rms_norm_eps=float(_get(hf_config, "rms_norm_eps")),
        rotary_config=rotary,
        hidden_act=str(_get(hf_config, "hidden_act")),
        tie_word_embeddings=bool(_get(hf_config, "tie_word_embeddings", False)),
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type=str(_get(hf_config, "model_type")),
        architectures=list(_get(hf_config, "architectures")),
        dflash2_args=args,
    )


__all__ = ["DFlash2Config", "parse_config"]

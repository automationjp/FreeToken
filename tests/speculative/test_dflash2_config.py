from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest


def draft_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        is_causal=False,
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=5,
        num_target_layers=64,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        intermediate_size=17408,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        max_position_embeddings=262144,
        sliding_window=2048,
        tie_word_embeddings=False,
        rope_parameters={"rope_theta": 10_000_000, "rope_type": "default"},
        dflash_config={
            "target_layer_ids": [5, 19, 33, 47, 61],
            "block_size": 8,
            "mask_token_id": 248070,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_top_k": 16,
            "selector_rank": 256,
        },
    )


def target_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["Qwen3_5ForConditionalGeneration"],
        model_type="qwen3_5",
        text_config=SimpleNamespace(
            model_type="qwen3_5_text",
            hidden_size=5120,
            vocab_size=248320,
            num_hidden_layers=64,
            num_attention_heads=24,
            num_key_value_heads=4,
            head_dim=256,
            max_position_embeddings=262144,
            rope_parameters={
                "rope_theta": 10_000_000,
                "rope_type": "default",
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        ),
    )


def tokenizer_config() -> dict:
    return {
        "vocab_size": 248320,
        "model_max_length": 262144,
        "added_tokens_decoder": {
            "248070": {"content": "<|audio_start|>", "special": True}
        },
    }


def test_parse_dflash2_config_pins_published_qwen38_contract():
    from freetoken.models.dflash2.config import DFlash2Config, parse_config

    args = DFlash2Config.from_hf_config(
        draft_hf_config(),
        target_hf_config=target_hf_config(),
        tokenizer_config=tokenizer_config(),
    )
    model_config = parse_config(draft_hf_config())

    assert args.target_layer_ids == (5, 19, 33, 47, 61)
    assert args.block_size == 8
    assert args.num_draft_layers == 5
    assert args.sliding_window == 2048
    assert args.mask_token_id == 248070
    assert (args.conv_kernel_size, args.conv_group_size) == (2, 16)
    assert (args.selector_top_k, args.selector_rank) == (16, 256)
    assert model_config.dflash2_args == args


def test_dflash2_accepts_target_tokenizer_with_added_vocabulary():
    from freetoken.models.dflash2.config import DFlash2Config

    class TargetTokenizer:
        vocab_size = 248044
        model_max_length = 262144
        added_tokens_decoder = {
            248070: SimpleNamespace(content="<|audio_start|>", special=True)
        }

        def __len__(self):
            # Qwen3.8 pads the model/logit vocabulary to 248320 while the
            # tokenizer's effective ID range ends at 248076.
            return 248077

    args = DFlash2Config.from_hf_config(
        draft_hf_config(),
        target_hf_config=target_hf_config(),
        tokenizer_config=TargetTokenizer(),
    )

    assert args.vocab_size == 248320
    assert args.mask_token_id == 248070


def test_dflash2_rejects_target_tokenizer_larger_than_model_vocabulary():
    from freetoken.models.dflash2.config import DFlash2Config

    class TargetTokenizer:
        vocab_size = 248044
        model_max_length = 262144
        added_tokens_decoder = {
            248070: SimpleNamespace(content="<|audio_start|>", special=True)
        }

        def __len__(self):
            return 248321

    with pytest.raises(ValueError, match="effective vocab_size exceeds"):
        DFlash2Config.from_hf_config(
            draft_hf_config(),
            target_hf_config=target_hf_config(),
            tokenizer_config=TargetTokenizer(),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("architectures", ["DFlashDraftModel"]),
        ("model_type", "qwen2"),
        ("is_causal", True),
        ("num_hidden_layers", 4),
        ("num_target_layers", 63),
        ("sliding_window", 4096),
    ],
)
def test_dflash2_rejects_mismatched_model_and_layer_contracts(field, value):
    from freetoken.models.dflash2.config import DFlash2Config

    draft = draft_hf_config()
    setattr(draft, field, value)

    with pytest.raises(ValueError, match=field):
        DFlash2Config.from_hf_config(draft)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target_layer_ids", [5, 19, 33, 47, 60]),
        ("block_size", 7),
        ("mask_token_id", 248071),
        ("conv_kernel_size", 3),
        ("conv_group_size", 8),
        ("selector_top_k", 8),
        ("selector_rank", 128),
    ],
)
def test_dflash2_rejects_mismatched_algorithm_geometry(field, value):
    from freetoken.models.dflash2.config import DFlash2Config

    draft = draft_hf_config()
    draft.dflash_config[field] = value

    with pytest.raises(ValueError, match=field):
        DFlash2Config.from_hf_config(draft)


def test_dflash2_rejects_target_vocab_rope_and_layer_mismatch():
    from freetoken.models.dflash2.config import DFlash2Config

    for field, value, message in (
        ("vocab_size", 248319, "vocab_size"),
        ("num_hidden_layers", 63, "num_hidden_layers"),
        ("max_position_embeddings", 131072, "max_position_embeddings"),
    ):
        target = target_hf_config()
        setattr(target.text_config, field, value)
        with pytest.raises(ValueError, match=message):
            DFlash2Config.from_hf_config(
                draft_hf_config(), target_hf_config=target
            )

    target = target_hf_config()
    target.text_config.rope_parameters["rope_theta"] = 1_000_000
    with pytest.raises(ValueError, match="rope_theta"):
        DFlash2Config.from_hf_config(draft_hf_config(), target_hf_config=target)

    target = target_hf_config()
    target.text_config.rope_parameters["mrope_interleaved"] = False
    with pytest.raises(ValueError, match="mrope_interleaved"):
        DFlash2Config.from_hf_config(draft_hf_config(), target_hf_config=target)


def test_dflash2_rejects_tokenizer_vocab_and_mask_token_mismatch():
    from freetoken.models.dflash2.config import DFlash2Config

    tokenizer = tokenizer_config()
    tokenizer["vocab_size"] = 248319
    with pytest.raises(ValueError, match="tokenizer.*vocab_size"):
        DFlash2Config.from_hf_config(
            draft_hf_config(),
            target_hf_config=target_hf_config(),
            tokenizer_config=tokenizer,
        )

    tokenizer = deepcopy(tokenizer_config())
    tokenizer["added_tokens_decoder"]["248070"]["content"] = "<wrong>"
    with pytest.raises(ValueError, match="mask token"):
        DFlash2Config.from_hf_config(
            draft_hf_config(),
            target_hf_config=target_hf_config(),
            tokenizer_config=tokenizer,
        )

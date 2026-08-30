from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file


def _draft_hf_config() -> SimpleNamespace:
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


def test_dflash2_registry_exports_load_scaffolding():
    from freetoken.models.register import get_model_spec

    spec = get_model_spec("DFlash2DraftModel")

    assert spec.module == "freetoken.models.dflash2"
    assert spec.model_cls == "DFlash2DraftModel"


def _published_raw_state(
    fused_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    raw: dict[str, torch.Tensor] = {}
    for name, tensor in fused_state.items():
        if name.endswith(".self_attn.qkv_proj.weight"):
            prefix = name.removesuffix("qkv_proj.weight")
            q, k, v = tensor.split((4096, 1024, 1024), dim=0)
            raw[f"{prefix}q_proj.weight"] = q
            raw[f"{prefix}k_proj.weight"] = k
            raw[f"{prefix}v_proj.weight"] = v
        elif name.endswith(".mlp.gate_up_proj.weight"):
            prefix = name.removesuffix("gate_up_proj.weight")
            gate, up = tensor.split((17408, 17408), dim=0)
            raw[f"{prefix}gate_proj.weight"] = gate
            raw[f"{prefix}up_proj.weight"] = up
        else:
            raw[name] = tensor
    return raw


def test_dflash2_model_accepts_all_81_published_checkpoint_tensors():
    from freetoken.models.dflash2 import DFlash2DraftModel, parse_config

    with torch.device("meta"):
        model = DFlash2DraftModel(parse_config(_draft_hf_config()))
    state = model.state_dict()

    assert state["candidate_selector.predecessor_codebook"].shape == (248320, 256)
    assert state["candidate_selector.hidden_projection.weight"].shape == (256, 5120)
    assert state["fc.weight"].shape == (5120, 5 * 5120)
    assert state["layers.4.attention_conv.base_kernel"].shape == (2, 2, 5120)
    assert state["layers.4.mlp_conv.kernel_projection.weight"].shape == (1280, 5120)
    assert state["layers.4.self_attn.qkv_proj.weight"].shape == (6144, 5120)
    assert state["layers.4.mlp.gate_up_proj.weight"].shape == (34816, 5120)

    to_load = _published_raw_state(state)
    assert len(to_load) == 81
    assert to_load["layers.0.self_attn.q_proj.weight"].shape == (4096, 5120)
    assert to_load["layers.0.self_attn.k_proj.weight"].shape == (1024, 5120)
    assert to_load["layers.0.mlp.gate_proj.weight"].shape == (17408, 5120)
    model.load_state_dict(to_load)

    assert not to_load
    assert model.weights_loaded
    assert model.supports_engine_execution is True


def test_dflash2_checkpoint_loader_fails_fast_on_missing_and_unknown_keys():
    from freetoken.models.dflash2 import DFlash2DraftModel, parse_config

    with torch.device("meta"):
        model = DFlash2DraftModel(parse_config(_draft_hf_config()))
    state = _published_raw_state(model.state_dict())
    state.pop("norm.weight")
    state["unknown.weight"] = torch.empty(1, device="meta", dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="missing=.*norm.weight.*unexpected=.*unknown"):
        model.load_state_dict(state)


def test_dflash2_weight_iterator_uses_freetoken_fused_names(tmp_path, monkeypatch):
    import freetoken.models.dflash2.weight as weight_module

    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            "candidate_selector.hidden_projection.weight": torch.ones(2, 2),
            "layers.0.self_attn.q_proj.weight": torch.full((2, 2), 1.0),
            "layers.0.self_attn.k_proj.weight": torch.full((1, 2), 2.0),
            "layers.0.self_attn.v_proj.weight": torch.full((1, 2), 3.0),
            "layers.0.mlp.gate_proj.weight": torch.full((2, 2), 4.0),
            "layers.0.mlp.up_proj.weight": torch.full((2, 2), 5.0),
        },
        str(checkpoint),
    )
    monkeypatch.setattr(weight_module, "iter_weight_files", lambda _path: [str(checkpoint)])
    monkeypatch.setattr(
        weight_module, "cached_load_hf_config", lambda _path: _draft_hf_config()
    )
    monkeypatch.setattr(
        weight_module,
        "get_tp_info",
        lambda: SimpleNamespace(rank=0, size=1, is_primary=lambda: True),
    )

    weights = dict(
        weight_module.iter_weights(
            "unused",
            torch.device("cpu"),
            include_moe_experts=False,
            include_non_moe=True,
        )
    )

    assert "layers.0.self_attn.qkv_proj.weight" in weights
    assert weights["layers.0.self_attn.qkv_proj.weight"][:, 0].tolist() == [
        1.0,
        1.0,
        2.0,
        3.0,
    ]
    assert "layers.0.mlp.gate_up_proj.weight" in weights
    assert "candidate_selector.hidden_projection.weight" in weights


def test_dflash2_semantic_references_are_immutable_and_attributed():
    from freetoken.speculative.dflash2 import SEMANTIC_REFERENCE_REVISIONS

    assert SEMANTIC_REFERENCE_REVISIONS == (
        ("SGLang", "6afb5e17712e2e90b60ba8456ca893e529316869"),
        ("vLLM", "fe755c88995ad468882517b6c4bdd60138d46a3a"),
    )

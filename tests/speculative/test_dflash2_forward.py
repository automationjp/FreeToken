from __future__ import annotations

from types import SimpleNamespace

import torch


def _tiny_model_config():
    from freetoken.models.config import ModelConfig, RotaryConfig
    from freetoken.models.dflash2 import DFlash2Config

    dflash = DFlash2Config(
        target_layer_ids=(5, 19, 33, 47, 61),
        block_size=4,
        num_draft_layers=5,
        num_target_layers=64,
        sliding_window=16,
        mask_token_id=31,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_top_k=3,
        selector_rank=4,
        hidden_size=64,
        vocab_size=32,
        head_dim=64,
        target_head_dim=64,
        target_rotary_dim=64,
        target_rope_interleaved=False,
        max_position=64,
        rope_theta=10_000.0,
        rope_type="default",
    )
    return ModelConfig(
        num_layers=5,
        num_qo_heads=1,
        num_kv_heads=1,
        head_dim=64,
        hidden_size=64,
        vocab_size=32,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        rotary_config=RotaryConfig(
            head_dim=64,
            rotary_dim=64,
            max_position=64,
            base=10_000.0,
            scaling=None,
        ),
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        norm_topk_prob=False,
        model_type="qwen3",
        architectures=["DFlash2DraftModel"],
        dflash2_args=dflash,
    )


def _deterministic_weights(model) -> dict[str, torch.Tensor]:
    state = {
        name: torch.zeros(tensor.shape, dtype=torch.bfloat16)
        for name, tensor in model.state_dict().items()
    }
    hidden = 64
    eye = torch.eye(hidden, dtype=torch.bfloat16)
    for name, tensor in state.items():
        if name.endswith("norm.weight"):
            tensor.fill_(1)
        elif name.endswith("base_kernel"):
            tensor[:, 0].fill_(1)
            tensor[:, 1].fill_(0.125)
        elif name.endswith("kernel_projection.weight"):
            tensor.copy_(
                torch.linspace(-0.01, 0.01, tensor.numel()).reshape_as(tensor)
            )
        elif name.endswith("qkv_proj.weight"):
            tensor[:hidden].copy_(eye)
            tensor[hidden : 2 * hidden].copy_(eye)
            tensor[2 * hidden :].copy_(eye)
        elif name.endswith("o_proj.weight"):
            tensor.copy_(eye)
        elif name.endswith("gate_up_proj.weight"):
            tensor[:128].copy_(eye.repeat(2, 1))
            tensor[128:].copy_(eye.repeat(2, 1))
        elif name.endswith("down_proj.weight"):
            tensor.copy_(torch.cat((eye, eye), dim=1) * 0.25)

    state["fc.weight"].copy_(torch.cat([eye / 5] * 5, dim=1))
    state["candidate_selector.hidden_projection.weight"].copy_(eye[:4])
    codebook = torch.linspace(-0.25, 0.25, 32 * 4).reshape(32, 4)
    state["candidate_selector.predecessor_codebook"].copy_(codebook)
    state["candidate_selector.successor_codebook"].copy_(codebook.flip(0))
    return state


def test_dflash2_forward_runs_fusion_five_layers_conv_and_selector():
    from freetoken.models.dflash2 import DFlash2DraftModel

    model = DFlash2DraftModel(_tiny_model_config())
    weights = _deterministic_weights(model)
    fc_weight = weights["fc.weight"].float()
    model.load_state_dict(weights)

    input_ids = torch.tensor([[2, 31, 31, 31]])
    positions = torch.tensor([[5, 6, 7, 8]])
    target_positions = torch.tensor([[0, 1, 2, 3, 4]])
    target_hidden_states = tuple(
        (
            torch.arange(5 * 64, dtype=torch.float32).reshape(1, 5, 64)
            / (1000 + layer_id)
        ).to(torch.bfloat16)
        for layer_id in (5, 19, 33, 47, 61)
    )
    embedding_weight = (
        torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64) / 2048
    ).to(torch.bfloat16)
    lm_head_weight = embedding_weight.flip(0).contiguous()

    result = model.forward(
        input_ids,
        positions,
        target_hidden_states=target_hidden_states,
        target_positions=target_positions,
        embedding_weight=embedding_weight,
        lm_head_weight=lm_head_weight,
        temperature=0.0,
        return_intermediates=True,
    )

    concatenated = torch.cat(target_hidden_states, dim=-1)
    projected = torch.nn.functional.linear(concatenated.float(), fc_weight)
    expected_fused = projected * torch.rsqrt(
        projected.square().mean(dim=-1, keepdim=True) + 1e-6
    )

    assert result.token_ids.shape == (1, 3)
    assert result.q.shape == (1, 3, 3)
    assert result.candidate_ids.shape == (1, 3, 3)
    assert result.selector_scores.shape == (1, 3, 3, 3)
    assert result.unary_logits.dtype == torch.float32
    torch.testing.assert_close(result.q.sum(dim=-1), torch.ones(1, 3))
    torch.testing.assert_close(
        result.fused_target_hidden.float(), expected_fused, atol=2e-2, rtol=2e-2
    )
    assert len(result.layer_hidden_states) == 5
    assert len(result.conv_outputs) == 20
    assert all(torch.isfinite(tensor).all() for tensor in result.conv_outputs)
    assert any(
        not torch.equal(before, after)
        for before, after in zip(result.conv_inputs, result.conv_outputs)
    )


class _AddLayer:
    def __init__(self, value: float):
        self.value = value

    def forward(self, hidden: torch.Tensor, residual: torch.Tensor | None):
        if residual is None:
            residual = hidden
        else:
            residual = residual + hidden
        return torch.full_like(hidden, self.value), residual


class _IdentityEmbedding:
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids[:, None].to(torch.float32).expand(-1, 2)


class _IdentityNorm:
    def forward_add_residual(
        self, hidden: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return hidden + residual, residual


def test_qwen35_hidden_capture_is_opt_in_and_uses_layer_output_ids():
    from freetoken.models.qwen3_5_moe.model import Qwen3_5Model

    model = Qwen3_5Model.__new__(Qwen3_5Model)
    model.embed_tokens = _IdentityEmbedding()
    model.layers = SimpleNamespace(
        op_list=[_AddLayer(float(index + 1)) for index in range(64)]
    )
    model.norm = _IdentityNorm()
    input_ids = torch.tensor([3, 4])

    normal = model.forward(input_ids)
    captured_output, captured = model.forward_with_hidden_capture(
        input_ids,
        layer_ids=(5, 19, 33, 47, 61),
    )

    torch.testing.assert_close(captured_output, normal)
    assert len(captured) == 5
    # SGLang turns target id N into capture-at-input-of-layer N+1. In FreeToken's
    # residual-stream form that is exactly hidden + residual after layer N.
    expected = []
    hidden = _IdentityEmbedding().forward(input_ids)
    residual = None
    for layer_id in range(64):
        hidden, residual = _AddLayer(float(layer_id + 1)).forward(hidden, residual)
        if layer_id in (5, 19, 33, 47, 61):
            expected.append(hidden + residual)
    for actual, oracle in zip(captured, expected):
        torch.testing.assert_close(actual, oracle)

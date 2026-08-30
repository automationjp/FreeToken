# DFlash2 model integration audit

## Result

- PASS: executable draft forward, target hidden capture, dynamic convolution,
  candidate selector, checkpoint coverage, and CPU oracle gates pass.
- Branch/HEAD: `feature/dflash2-qwen38` /
  `9db1a39455a3fb107f3db83e381d10ceadfe5d99`.
- No commit or push was performed.

## Immutable evidence

- SGLang revision: `6afb5e17712e2e90b60ba8456ca893e529316869`
  (`project_memory/runlogs/2026-08-30-dflash2-oracle-revisions.log`).
- vLLM revision: `fe755c88995ad468882517b6c4bdd60138d46a3a`
  (`project_memory/runlogs/2026-08-30-dflash2-vllm-revision.log`).
- Public draft revision:
  `dedf8df68adfb1afeaf7b7480c0a0243108177b4`.
- Safetensors range-read found 81 BF16 tensors and recorded every name/shape:
  `project_memory/runlogs/2026-08-30-dflash2-checkpoint-header.log`.
- Direct meta-device load from that live header consumed all 81 keys with zero
  remaining:
  `project_memory/runlogs/2026-08-30-dflash2-public-checkpoint-load.log`.

Representative exact shapes:

- `fc.weight`: `[5120, 25600]`
- `candidate_selector.predecessor_codebook`: `[248320, 256]`
- `candidate_selector.successor_codebook`: `[248320, 256]`
- `candidate_selector.hidden_projection.weight`: `[256, 5120]`
- `layers.N.self_attn.q_proj.weight`: `[4096, 5120]`
- `layers.N.self_attn.k_proj.weight`: `[1024, 5120]`
- `layers.N.self_attn.v_proj.weight`: `[1024, 5120]`
- `layers.N.attention_conv.base_kernel`: `[2, 2, 5120]`
- `layers.N.attention_conv.kernel_projection.weight`: `[1280, 5120]`
- `layers.N.mlp_conv.base_kernel`: `[2, 2, 5120]`
- `layers.N.mlp_conv.kernel_projection.weight`: `[1280, 5120]`
- `layers.N.mlp.gate_proj.weight`: `[17408, 5120]`
- `layers.N.mlp.up_proj.weight`: `[17408, 5120]`
- `layers.N.mlp.down_proj.weight`: `[5120, 17408]`

## RED

Command:

`$env:PYTHONPATH='python'; py -3.11 -m pytest -q tests/speculative/test_dflash2_forward.py`

Result: 2 failed for the intended missing APIs:
`DFlash2DraftModel.forward(target_hidden_states=...)` and target hidden capture.

Evidence:
`project_memory/runlogs/2026-08-30-dflash2-forward-red.log`.

The separate zero-overhead capture entry point was also RED before implementation:
`project_memory/runlogs/2026-08-30-dflash2-zero-overhead-capture-red.log`.

## GREEN and audits

- `$env:PYTHONPATH='python'; py -3.11 -m pytest -q tests/speculative`
  -> 59 passed.
  Evidence:
  `project_memory/runlogs/2026-08-30-dflash2-speculative-final-green.log`.
- `$env:PYTHONPATH='python'; py -3.11 -m pytest -q tests/models/test_models_registry.py`
  -> 1 passed.
  Evidence:
  `project_memory/runlogs/2026-08-30-dflash2-registry-green.log`.
- `py -3.11 -m compileall -q python/freetoken` -> PASS.
  Evidence:
  `project_memory/runlogs/2026-08-30-dflash2-final-compileall.log`.
- `git diff --check` -> PASS.
  Evidence:
  `project_memory/runlogs/2026-08-30-dflash2-final-diff-check.log`.
- Oracle checks pin candidate IDs exactly, selector scores to
  `atol=rtol=1e-5`, and BF16 dynamic-conv outputs to `atol=rtol=2e-2`.

## Hidden-capture numbering

SGLang's Qwen3.5 integration calls
`set_dflash_layers_to_capture([val + 1 for val in layer_ids])` and captures the
resolved residual at the input of that successor layer. FreeToken therefore
captures `hidden + residual` immediately after requested 0-based layers
5/19/33/47/61. Capture uses a separate forward entry point, leaving the normal
target hot loop unchanged.

## Remaining GPU integration blockers

- No optimized insertion of fused target context K/V into FreeToken paged/SWA
  draft caches yet; the implemented explicit attention is the semantic CPU
  reference.
- No CUDA-graph/paged-attention adapter for the rectangular anchor/mask draft
  block.
- TP target-head top-k gathering and global candidate merge are not wired.
- Production scheduler/CLI adapters still need to invoke hidden capture, stage
  draft KV, call this model, and publish only transaction-verified output.

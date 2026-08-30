# worklog (LDD)

- 2026-08-30: loop 1 started for transactional speculative-state infrastructure.
- Scope guard: do not edit `python/freetoken/speculative`, `python/freetoken/models/dflash2`,
  `tests/speculative`, `python/freetoken/models/register.py`, Docker, docs, or local orchestrator.
- Observed branch `feature/dflash2-qwen38` at `9db1a39455a3fb107f3db83e381d10ceadfe5d99`.
- Initial status contained only concurrent-agent untracked files under `tests/speculative/`.
- Goal: add tests first, record a valid RED, implement narrow engine transaction interfaces,
  then run targeted scheduler/KV tests and compileall. No commit or push.
- Invalid environment attempts: default Python 3.12 lacked Torch/FreeToken; Python 3.11 initially
  lacked pyzmq, flashlib, partial-json-parser, and apache-tvm-ffi. These were not counted as RED.
- Valid RED: 25 failed / 9 passed, all failures caused by the requested interfaces being absent.
  Evidence: `project_memory/runlogs/2026-08-30-transactional-state-red.md`.
- Implemented request token transactions, GDN scratch snapshots, generic target-KV transactions,
  coordinated restore-and-replay results, and draft/verify/replay batch phases.
- Targeted GREEN: 37 passed. Existing scheduler/KV: 357 passed, 1 skipped, 1 deselected.
- compileall and diff whitespace audit passed; IDE diagnostics reported no errors.
- Unresolved external issue: the deselected BSA JIT test requires a CUDA toolkit matching the
  installed Torch CUDA major (local toolkit 13.1 vs Torch CUDA 12.8).
- No commit or push was performed.

- 2026-08-30: loop 2 started for the independent DFlash2 production-serving control plane.
- Scope: add `python/freetoken/scheduler/speculative.py` and scheduler-focused protocol/fake
  tests; do not edit model, lossless verifier, or concurrent speculative implementation paths.
- Valid RED: focused tests reported 25 failures caused by the missing control module and missing
  prefix-insert guard. Evidence:
  `project_memory/runlogs/2026-08-30-dflash2-serving-red.log`.
- Implemented default-off validated configuration; request-ID-isolated draft/verify/replay/publish
  coordination; abort and target-only fallback; aggregate no-raw-data metrics; committed-only
  publishing; and a capacity-reserve admission protocol.
- Added the only shared-file connection change: `CacheManager.cache_req` checks the existing
  active tentative-KV table-row set before all prefix insertion variants.
- A second RED exposed unsafe target-only fallback after a malformed post-commit result. The
  coordinator now fails closed after commit instead of claiming rollback. Evidence:
  `project_memory/runlogs/2026-08-30-dflash2-post-commit-red.log`.
- Focused GREEN: 26 passed. Combined serving/transaction/cache regression: 58 passed.
- `compileall`, `git diff --check`, audit-registry JSON validation, and IDE diagnostics passed.
- Coverage-only pytest-cov was non-gating: local Torch failed during instrumented import with a
  duplicate-docstring runtime error; ordinary focused/regression tests remained green.
- Audit report:
  `project_memory/audit/reports/2026-08-30-dflash2-serving-control-audit.md`.
- Remaining production connection points: CLI/config population, request-ID adapters for draft,
  verifier, `SpeculativeStateTransaction.begin`, replay batch execution, outcome-to-stream handoff,
  and capacity telemetry. No commit or push was performed.

- 2026-08-30: loop 3 started for executable DFlash2 model integration and target hidden capture.
- Verified immutable oracle revisions: SGLang `6afb5e17712e2e90b60ba8456ca893e529316869`
  and vLLM `fe755c88995ad468882517b6c4bdd60138d46a3a`.
- Read the public draft safetensors header at revision
  `dedf8df68adfb1afeaf7b7480c0a0243108177b4`: 81 BF16 tensors. Key evidence includes
  `fc.weight=[5120,25600]`, selector codebooks `[248320,256]`, selector projection
  `[256,5120]`, per-layer q/k/v `[4096|1024|1024,5120]`, dynamic-conv base
  `[2,2,5120]` and projection `[1280,5120]`.
- Valid RED: the new forward/capture tests ran and failed only because
  `DFlash2DraftModel.forward(target_hidden_states=...)` and
  `Qwen3_5Model.forward_with_hidden_capture(...)` did not exist. Evidence:
  `project_memory/runlogs/2026-08-30-dflash2-forward-red.log` and
  `project_memory/runlogs/2026-08-30-dflash2-zero-overhead-capture-red.log`.
- Implemented five-layer executable draft forward with anchor/mask validation, target-feature
  fusion, explicit CPU-reference context attention, grouped dynamic conv around attention/MLP,
  fp32 unary logits, and predecessor-conditioned candidate selection returning token IDs and q.
- Target hidden capture is a separate opt-in entry point; ordinary target forward retains its
  original loop. SGLang's `[val + 1 for val in layer_ids]` convention is represented by capturing
  FreeToken's reconstructed residual-stream output immediately after layers 5/19/33/47/61.
- Loader accepts and consumes all 81 published raw checkpoint keys (or FreeToken-fused equivalents),
  validates exact shape/dtype, and fails fast on missing or unknown keys.
- Focused DFlash2 GREEN reached 35 passed. Final gates passed: all `tests/speculative`
  59 passed, model-registry regression 1 passed, compileall passed, and `git diff --check`
  passed. Live public-header loading consumed all 81 keys with zero remaining.
- Audit report:
  `project_memory/audit/reports/2026-08-30-dflash2-model-integration-audit.md`.
- Remaining work: optimized GPU KV insertion/paged-SWA attention, TP global target-head top-k,
  CUDA graph adapter, and production scheduler/CLI connection. No commit or push was performed.

## 2026-08-30 — loop 4 DFlash2 eager serving vertical slice
- INIT command: PowerShell environment, `git status --short`, repository/branch/HEAD, and
  ancestry of `33dba60` were checked. HEAD is exactly
  `33dba608490daca73e63dc65ce940806dfe54cb2` on `feature/dflash2-qwen38`; the worktree was
  clean before this loop. Log:
  `project_memory/runlogs/2026-08-30-dflash2-vertical-init.log`.
- do_not_touch was loaded before editing. Existing DFlash2 model/reference/verification files
  remain protected; this loop will consume them through production engine/scheduler adapters.
- Integration RED added at `tests/scheduler/test_dflash2_vertical_integration.py` and executed
  with `$env:PYTHONPATH='python'; py -3.11 -m pytest -q
  tests/scheduler/test_dflash2_vertical_integration.py`.
- RED result: 1 failed for the intended missing production connection:
  `ft serve` rejected `--speculative-algorithm`, draft model/revision, block size, fallback,
  and capacity-reserve arguments as unrecognized. Log:
  `project_memory/runlogs/2026-08-30-dflash2-vertical-red.log`.
- Completion target: connect a default-off, eager DFlash2 path through ServerArgs → Engine →
  Scheduler → Detokenize/OpenAI, with anchor+7 off-by-one coverage, concrete request-local
  context transactions, safe fallback/fail-closed behavior, and aggregate metrics.
- Planned validation: focused DFlash2 unit/integration tests; existing engine/scheduler/server
  regressions; non-slow/non-weight pytest where locally viable; compileall; `git diff --check`.
- TODO: implement the minimum production adapters, then execute GREEN and audits. Do not commit
  or push.

## 2026-08-30 — loop 4 DFlash2 vertical slice GREEN/audit
- Implemented default-off CLI/config propagation and enabled-only draft checkpoint loading.
  Startup requires block size 8, TP=1, BF16, an immutable 40-character draft SHA, and the
  existing draft/target/tokenizer checkpoint contract. Draft allocation is measured before
  KV sizing; disabled serving has no DFlash2 runtime import/model allocation.
- Connected prefill hidden capture to a concrete request-local last-2048 context resource.
  Decode now executes sequential eager DRAFT -> VERIFY -> optional restore/replay -> PUBLISH,
  with target KV out-locations owned by the same transaction that the target forward writes.
- Added explicit speculative request commit semantics: the published block contains accepted
  proposals plus the verifier replacement/bonus while target state ends at that final token's
  predecessor. The scheduler emits each committed token as a separate DetokenizeMsg, preserving
  existing OpenAI stream/non-stream usage, EOS, stop, and max-token accounting.
- Added capacity/runtime target-only fallback, cancellation cleanup, active transaction cache
  guards, post-adoption fail-closed behavior, DFlash2-only overlap/graph serialization, and
  aggregate `/v1/stats` metrics without request IDs/prompts/token values.
- Focused/compatibility GREEN command (FreeToken Docker image with ephemeral pytest):
  `python -m pytest tests/scheduler/test_dflash2_vertical_integration.py
  tests/scheduler/test_abort_inflight_prefill.py tests/scheduler/test_cache_rebuild.py -q`.
  Result: 24 passed. Log:
  `project_memory/runlogs/2026-08-30-dflash2-focused-green-freetoken-image.txt`.
- Environment observation: host Python had no Torch, and the SGLang oracle image lacked the
  FreeToken `flashlib` dependency; those failed setup attempts are retained in
  `project_memory/runlogs/2026-08-30-dflash2-focused-green.txt` and
  `project_memory/runlogs/2026-08-30-dflash2-focused-green-docker.txt`. The FreeToken image
  supplied Torch/flashlib and was used for authoritative GREEN runs.
- DFlash2/model/server regression command: `python -m pytest tests/speculative
  tests/scheduler/test_dflash2_serving.py tests/scheduler/test_speculative_transaction.py
  tests/scheduler/test_transactional_req.py tests/scheduler/test_dflash2_vertical_integration.py
  tests/server/test_message_wire.py tests/server/test_openai_api.py -q`.
  Result: 146 passed. Log:
  `project_memory/runlogs/2026-08-30-dflash2-regression-green.txt`.
- Full requested marker run initially found eight compatibility failures fixed in this loop plus
  two unrelated MuseGlimmer `sgl_kernel` failures caused by the non-GPU container. Re-run with
  only that GPU-only file excluded: 1208 passed, 162 skipped, 13 deselected. Logs:
  `project_memory/runlogs/2026-08-30-dflash2-nonslow-regression.txt` and
  `project_memory/runlogs/2026-08-30-dflash2-nonslow-regression-no-gpu-only.txt`.
- Transaction audit: 48 passed. Compileall: PASS. `git diff --check`: PASS. Evidence:
  `project_memory/runlogs/2026-08-30-dflash2-transaction-audit.txt`,
  `project_memory/runlogs/2026-08-30-dflash2-compileall.txt`,
  `project_memory/runlogs/2026-08-30-dflash2-vertical-diff-check.txt`.
- Audit report: `project_memory/audit/reports/2026-08-30-dflash2-vertical-runtime-audit.md`.
- TODO/blockers: run real target+draft checkpoint startup in an image containing this patch;
  observe draft VRAM/KV budget; validate generated output and acceptance metrics on GPU. TP>1
  target-head candidate scoring and optimized paged draft context remain out of this eager slice.
- Commit/push: not performed.

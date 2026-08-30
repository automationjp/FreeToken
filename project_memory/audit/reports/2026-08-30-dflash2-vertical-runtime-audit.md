# DFlash2 eager vertical runtime audit

- Result: **PASS with GPU-startup blockers recorded**
- Branch/base: `feature/dflash2-qwen38` / `33dba608490daca73e63dc65ce940806dfe54cb2`
- Commit/push: not performed

## Required runtime contracts

- PASS: public CLI is default-off and propagates the fixed DFlash2 controls.
- PASS: enabled Engine resolves a pinned 40-character draft revision, validates the
  published draft/target/tokenizer contract, loads separate weights, and prices their
  memory before KV sizing.
- PASS: block size 8 is enforced as one anchor plus seven proposals.
- PASS: request-local last-2048 hidden context has a concrete tentative resource with
  commit, finalize, abort, cancellation, and cache-rebuild guards.
- PASS: Scheduler runs eager DRAFT -> VERIFY -> optional GDN REPLAY -> PUBLISH and
  serializes only DFlash2-enabled serving.
- PASS: accepted proposals and replacement/bonus are committed as one variable-length
  block, then emitted as individual Detokenize messages for existing OpenAI stream,
  non-stream, usage, EOS, and length accounting.
- PASS: capacity/runtime failure before publication falls back safely; an adopted
  target-KV transaction makes later failure fail closed.
- PASS: aggregate acceptance/fallback/rollback/replay metrics reach `/v1/stats` without
  request IDs, prompts, or token values.

## Evidence

- Initial integration RED (missing CLI/runtime connection):
  `project_memory/runlogs/2026-08-30-dflash2-vertical-red.log`
- Focused GREEN plus scheduler compatibility: 24 passed:
  `project_memory/runlogs/2026-08-30-dflash2-focused-green-freetoken-image.txt`
- DFlash2/model/server regression: 146 passed:
  `project_memory/runlogs/2026-08-30-dflash2-regression-green.txt`
- Transaction audit: 48 passed:
  `project_memory/runlogs/2026-08-30-dflash2-transaction-audit.txt`
- Non-slow/non-weight suite in the available non-GPU container: 1208 passed,
  162 skipped, 13 deselected:
  `project_memory/runlogs/2026-08-30-dflash2-nonslow-regression-no-gpu-only.txt`
- Compile audit: PASS:
  `project_memory/runlogs/2026-08-30-dflash2-compileall.txt`
- Whitespace audit: PASS:
  `project_memory/runlogs/2026-08-30-dflash2-vertical-diff-check.txt`

## Remaining blockers before real GPU startup

1. The available FreeToken image predates this patch, so actual target+draft checkpoint
   startup and VRAM-budget observation have not run.
2. This eager slice deliberately supports TP=1 and BF16 dense target embedding/lm-head
   weights only; TP sharded target-head candidate scoring remains unsupported.
3. DFlash2 draft context/KV is explicit eager last-2048 storage, not an optimized paged
   GPU draft cache; performance acceptance requires real-weight GPU profiling.
4. Two unrelated MuseGlimmer tests require a visible CUDA driver/`sgl_kernel`; the
   container-only full run otherwise passes after excluding that GPU-only file.

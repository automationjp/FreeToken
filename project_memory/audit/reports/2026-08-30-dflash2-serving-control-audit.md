# DFlash2 production serving control audit

- Result: **PASS**
- Branch: `feature/dflash2-qwen38`
- HEAD at start: `9db1a39455a3fb107f3db83e381d10ceadfe5d99`
- Commit/push: not performed

## RED evidence

- Command: `$env:PYTHONPATH='python'; py -3.11 -m pytest -q tests/scheduler/test_dflash2_serving.py`
- Result: `25 failed`, exit code `1`.
- Intended causes: missing `freetoken.scheduler.speculative` control module and missing active-transaction prefix-insert guard.
- Evidence: `project_memory/runlogs/2026-08-30-dflash2-serving-red.log`
- Additional invariant RED: malformed post-commit result incorrectly permitted target-only fallback; `1 failed`, exit code `1`.
- Evidence: `project_memory/runlogs/2026-08-30-dflash2-post-commit-red.log`

## GREEN and regression evidence

- Focused command: `$env:PYTHONPATH='python'; py -3.11 -m pytest -q tests/scheduler/test_dflash2_serving.py`
- Result: `26 passed`, exit code `0`.
- Evidence: `project_memory/runlogs/2026-08-30-dflash2-serving-green.log`
- Transaction/cache regression command: `$env:PYTHONPATH='python'; py -3.11 -m pytest -q tests/scheduler/test_dflash2_serving.py tests/scheduler/test_speculative_transaction.py tests/scheduler/test_tentative_kv.py tests/scheduler/test_transactional_req.py tests/scheduler/test_batch_phases.py tests/scheduler/test_cache_rebuild.py`
- Result: `58 passed`, exit code `0`.
- Evidence: `project_memory/runlogs/2026-08-30-dflash2-serving-regression.log`
- Compile command: `$env:PYTHONPATH='python'; py -3.11 -m compileall -q python/freetoken`
- Result: PASS, exit code `0`.
- Evidence: `project_memory/runlogs/2026-08-30-dflash2-serving-compileall.log`
- Whitespace command: `git diff --check`
- Result: PASS, exit code `0`.
- Evidence: `project_memory/runlogs/2026-08-30-dflash2-serving-diff-check.log`
- IDE diagnostics: PASS, no errors in the new module, focused tests, or cache guard.

## Invariants audited

- DFlash2 is default-off and disabled mode never calls draft/verify/transaction adapters.
- Every request ID owns an independent phase, proposal, transaction, and publish result.
- Tokens are returned only by the `PUBLISH` phase from a transaction's committed
  `publishable_tokens`; replay-pending tokens remain invisible.
- Partial/zero acceptance and every pre-commit cancel/error path call transaction abort or use
  the transaction's rollback result before returning target-only.
- A post-commit contract failure fails closed; it never returns an unsafe target-only result.
- Prefix-cache insertion and cache rebuild reject active tentative KV transactions.
- Metrics retain aggregate counts and categorical fallback reasons only, not prompts, request IDs,
  exception messages, or raw token values.

## Scope

- Added independent control module: `python/freetoken/scheduler/speculative.py`.
- Added protocol/fake tests: `tests/scheduler/test_dflash2_serving.py`.
- Minimal shared-file connection: `CacheManager.cache_req` now checks the existing
  `_tentative_kv_table_idxs` guard before any prefix-cache insertion path.
- Did not edit `python/freetoken/models/dflash2/**`,
  `python/freetoken/speculative/verification.py`, or other concurrent-agent-owned files.

## Non-blocking environment note

- A coverage-only attempt was not a valid quality-gate run because importing Torch under the
  local pytest-cov instrumentation failed during collection with Torch's duplicate-docstring
  runtime error. Normal focused and regression pytest runs are green.
- Evidence: `project_memory/runlogs/2026-08-30-dflash2-serving-coverage.log`

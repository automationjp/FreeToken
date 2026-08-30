# Transactional-state milestone audit

- Result: PASS with one unrelated environment-specific test excluded from the final green run.
- New targeted tests: PASS, 37/37.
- Existing scheduler/KV-cache tests: PASS, 357 passed / 1 skipped / 1 deselected.
- compileall: PASS.
- IDE diagnostics: PASS, no errors.
- `git diff --check`: PASS.
- Scope guard: PASS. This task did not edit the concurrent agent's DFlash2 paths,
  `models/register.py`, Docker, docs, or local orchestrator.
- Safety invariant:
  - tentative tokens remain private;
  - target KV and optional draft KV resolve before request token publication;
  - partial GDN acceptance restores the pre-verify snapshot and returns replay-required;
  - replay completion is explicit before publishable tokens are returned;
  - active/unadopted target-KV transactions block cache rebuild;
  - cleanup paths are idempotent.
- Blocker outside this patch: the local CUDA 13.1 toolkit cannot JIT-build
  `test_bsa_pool.py::test_store_and_views` against Torch CUDA 12.8. No mismatch override was used.

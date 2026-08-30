# DFlash2 lossless verification audit

- Scope: `python/freetoken/speculative/verification.py`,
  `tests/speculative/test_verification.py`
- Oracle: vLLM `fe755c88995ad468882517b6c4bdd60138d46a3a`;
  SGLang `6afb5e17712e2e90b60ba8456ca893e529316869`

## RED

- Command: `$env:PYTHONPATH='python'; py -3.11 -m pytest -q
  tests/speculative/test_verification.py`
- Result: expected fail, 24 failed because
  `freetoken.speculative.verification` did not exist.
- Evidence: `project_memory/runlogs/2026-08-30-verification-red.log`

## GREEN and audits

- Owned CPU tests: 34 passed.
  Evidence: `project_memory/runlogs/2026-08-30-verification-green.log`
- Complete speculative suite: 57 passed.
  Evidence: `project_memory/runlogs/2026-08-30-speculative-green.log`
- Compileall: pass.
  Evidence: `project_memory/runlogs/2026-08-30-verification-compileall.log`
- `git diff --check`: pass; both untracked new files produced no
  `--no-index --check` diagnostics.
  Evidence: `project_memory/runlogs/2026-08-30-verification-diff-check.log`
- CUDA smoke: pass on NVIDIA RTX PRO 6000 Blackwell Max-Q.
  Evidence: `project_memory/runlogs/2026-08-30-verification-cuda-smoke.log`
- Narrow-vocabulary shared-Gumbel regression: 200,000 trials, vocabulary 16,
  chi-square threshold 69.772. Independent domains scored 23.014; intentional
  shared noise scored 558.636.
  Evidence: `project_memory/runlogs/2026-08-30-verification-statistical.log`

## Result

- PASS: greedy prefix verification, stochastic lossless rejection sampling,
  sparse/full proposal handling, stateless RNG domain separation, stop
  boundaries, and numerical fail-fast checks are covered.
- Remaining blockers: none in the assigned scope.
- No commit or push was performed.

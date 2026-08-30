# Transactional-state RED

- Command: `$env:PYTHONPATH='python'; py -3.11 -m pytest -q tests/scheduler/test_transactional_req.py tests/kvcache/test_linear_state_pool_alloc.py tests/scheduler/test_tentative_kv.py tests/scheduler/test_speculative_transaction.py tests/scheduler/test_batch_phases.py`
- Exit code: `1`
- Result: valid RED (`25 failed, 9 passed in 12.76s`)
- Intended failures:
  - `Req` lacks tentative token state and commit methods.
  - `LinearStatePool` lacks transaction snapshots.
  - `CacheManager` lacks tentative target-KV bookkeeping.
  - `freetoken.scheduler.transaction` does not exist.
  - `Batch` lacks draft/verify/replay phase flags.
- Environment setup attempts using Python 3.12 and Python 3.11 before installing runtime
  prerequisites were rejected as invalid RED because collection failed before exercising the
  requested behavior.

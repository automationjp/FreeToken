# Transactional-state GREEN

- Command: `$env:PYTHONPATH='python'; py -3.11 -m pytest -q tests/scheduler/test_transactional_req.py tests/kvcache/test_linear_state_pool_alloc.py tests/scheduler/test_tentative_kv.py tests/scheduler/test_speculative_transaction.py tests/scheduler/test_batch_phases.py`
- Exit code: `0`
- Result: `37 passed in 10.93s`
- Covered:
  - atomic Req acceptance lengths 1, 4, and 8;
  - legacy complete_one/append_host behavior;
  - GDN full accept, restore/replay, abort, double release, and snapshot failure cleanup;
  - target-KV prefix retention, tail release, abort, rebuild guard, and page granularity;
  - coordinated no-publish-before-commit behavior;
  - draft/verify/replay batch phases and decode-only CUDA graphs.

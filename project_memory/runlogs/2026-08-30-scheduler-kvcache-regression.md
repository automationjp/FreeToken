# Scheduler/KV-cache regression

- Full command: `$env:PYTHONPATH='python'; $env:_CL_='/std:c++20'; py -3.11 -m pytest -q tests/scheduler tests/kvcache`
- Full result: `357 passed, 1 skipped, 1 failed in 17.67s`
- Unrelated failure: `tests/kvcache/test_bsa_pool.py::test_store_and_views`
  - Local CUDA toolkit is 13.1.
  - Installed Torch is 2.9.1+cu128 (CUDA 12.8).
  - FreeToken correctly rejected the mismatched JIT build before executing the kernel.
- Green command: `$env:PYTHONPATH='python'; $env:_CL_='/std:c++20'; py -3.11 -m pytest -q tests/scheduler tests/kvcache -k "not test_store_and_views"`
- Green result: `357 passed, 1 skipped, 1 deselected in 17.32s`
- Windows note: `_CL_=/std:c++20` is needed because the existing AOT helper passes the
  POSIX spelling `-std=c++20`, which MSVC ignores.

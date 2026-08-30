# project_spec (minimal)

- Transactional state must keep request token lengths, target KV, optional draft KV, and GDN
  state aligned before generated tokens become publishable.
- Partial GDN acceptance uses restore-and-replay correctness; per-token state commit is not
  implemented by this milestone.
- CUDA graphs remain decode-only.

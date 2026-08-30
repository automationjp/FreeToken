# Third-Party Notices

## DFlash2 semantic references

FreeToken's DFlash2 implementation is an independent Apache-2.0 adaptation informed by:

- SGLang, commit `6afb5e17712e2e90b60ba8456ca893e529316869`
  - Repository: https://github.com/sgl-project/sglang
  - License: Apache License 2.0
  - Used as the model, dynamic-convolution, hidden-capture, and serving-state semantic reference.
- vLLM, commit `fe755c88995ad468882517b6c4bdd60138d46a3a`
  - Repository: https://github.com/vllm-project/vllm
  - License: Apache License 2.0
  - Used as the candidate-selector, lossless rejection-sampling, and independent-RNG semantic reference.

No third-party model weights are redistributed by this repository. Operators download target
and draft checkpoints under their respective licenses.

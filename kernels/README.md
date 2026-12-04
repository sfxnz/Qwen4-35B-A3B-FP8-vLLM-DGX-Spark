# Qwen4-35B-A3B-FP8 Custom sm_121 Kernels (`kernels/`)

This directory holds validated, standalone, MIT-licensed CUDA/Triton kernels targeting NVIDIA GB10 (`sm_121`, 48 SMs, 219.0 GB/s empirical D2D BW, 96.40 TFLOPS BF16 / ~193 TFLOPS FP8) for Qwen4-35B-A3B-FP8 + DFlash2 + vLLM.

## Rules
- Every kernel must pass `compute-sanitizer --tool memcheck` and `--tool synccheck` with 0 errors before handoff to `@bringup-stack`.
- Every kernel must report numerical parity (`max_abs`, `rel_rms`, and bit-exactness where applicable) against the stock BF16/FP8 reference.
- MIT / Apache-2.0 / original code only; zero AGPL-3.0 code.
- No arbitrary M/batch/context limits: fall back cleanly outside specialized tile regimes.

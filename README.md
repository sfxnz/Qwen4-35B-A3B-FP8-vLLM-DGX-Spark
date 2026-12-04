# Qwen4-35B-A3B-FP8 + DFlash2 + vLLM on 1x NVIDIA DGX Spark (GB10)

Optimization workspace for serving `Qwen/Qwen4-35B-A3B-FP8` on a single NVIDIA DGX Spark (`GB10`, `sm_121`, 128 GB unified LPDDR5X, TP=1) with vLLM and DFlash2 speculative decoding.

> Work in progress (branch `opt/bringup-tier1`). Baseline and Tier 1/Tier 2 receipts will be published once all qualification and licensing gates pass.

## Quick Start

Build the bring-up image (pins `vllm/vllm-openai:qwen4-arm64-cu132` by digest and applies Apache-2.0 upstream patches `0001..0003`):

```bash
docker build -t qwen4-35b-a3b-fp8-vllm-1x-spark:b0 .
```

Launch plain FP8 baseline:

```bash
IMAGE=vllm/vllm-openai:qwen4-arm64-cu132 SPEC_MODE=none ./run.sh
```

Launch FP8 + DFlash2 (internal benchmark configuration):

```bash
IMAGE=qwen4-35b-a3b-fp8-vllm-1x-spark:b0 SPEC_MODE=dflash2 ./run.sh
```

Stop gracefully:

```bash
./stop.sh
```

## Benchmark

Run the 6-metric benchmark suite:

```bash
python3 bench/bench_qwen4.py --name b0-plain --mode full
```

## Licenses and Credits

See [NOTICE](NOTICE) for full pinned commit SHAs, upstream pull requests, and SPDX licenses:

- **Target weights:** [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (rev `4d35041fcd017a5608bd83bb65388757919d029c`, Apache-2.0).
- **Serving engine:** [vLLM](https://github.com/vllm-project/vllm) `vllm/vllm-openai:qwen4-arm64-cu132` (`sha256:d835af2c76ac...`, Apache-2.0).
- **Upstream vLLM PRs:** `#71659` (`gau-nernst`, Apache-2.0), `#66787` (`mercant1982` / `Harry-2546` / `Lucky-Lodhi2004`, Apache-2.0), `#71874` (`askliar`, Apache-2.0), `#71743` (`yeh-sudo`, Apache-2.0), `#71367` (`positive666`, Apache-2.0), `#71760` (`kihan-lee`, Apache-2.0).
- **Drafter license notice:** `Piggy12/Qwen4-35B-A3B-dmtp` (`dfa64aae`) is Apache-2.0. `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21`) currently has no declared license on Hugging Face (Discussion #1 unanswered) and is used for internal benchmarking only until licensed or approved.

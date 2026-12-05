# Qwen4-35B-A3B-FP8 on 1x NVIDIA DGX Spark (vLLM)

High-speed, 100% Apache-2.0 / MIT serving recipe for `Qwen/Qwen4-35B-A3B-FP8` on a single **NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory, TP=1)**.

Includes full native **1M context**, **4.04M-4.61M FP8 KV capacity**, **Vision**, **Tool Calling**, **Thinking on/off**, **Structured JSON**, and custom Blackwell `sm_121` kernels with zero external draft checkpoints required.

---

## Quick Start

```bash
git clone https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark.git
cd Qwen4-35B-A3B-FP8-vLLM-DGX-Spark
./run.sh
```

That's it. On first launch, `./run.sh` automatically builds the pinned Docker image (`qwen4-35b-a3b-fp8-vllm-1x-spark:t2`), downloads `Qwen/Qwen4-35B-A3B-FP8` into `~/.cache/huggingface` if not already cached, warms persistent JIT/CuTeDSL caches, and exposes an OpenAI-compatible API at `http://localhost:8000/v1`.

To stop cleanly:

```bash
./stop.sh
```

> **Note:** On subsequent boots, persistent Triton/FlashInfer/CuTeDSL AOT caches bring startup down to **~46 s** (zero boot swap). Pass `OFFLINE_HF=1 ./run.sh` once weights are cached if you want fully offline starts.

---

## Measured Performance (1x DGX Spark, 2,200 MHz Clock Lock)

All numbers measured on 1x NVIDIA DGX Spark (`sm_121`, driver `580.178.04`, `pswpout_delta = 0`, `22+ GiB` free host memory headroom):

| Metric | Stock vLLM FP8 (Baseline) | **Default: Apache-2.0 Native MTP `k=1`** | **Plain FP8 (`SPEC_MODE=none`)** | **Opt-In DFlash2 (Internal Track\*)** |
|---|---:|---:|---:|---:|
| **C1 Greedy Prose** | `29.05 tok/s` | **`66.63 tok/s`** (pk `70.18`) | `53.37 tok/s` | `58.27 tok/s` (pk `73.4`) |
| **C1 Sampled Prose (Think Off / On)** | `29.63 / 29.94` | **`64.09 / 60.70 tok/s`** | - | `57.33 / 51.90 tok/s` |
| **C1 Code / Structured JSON** | `25.02 / 30.06` | `70.95 / 73.95 tok/s` | `53.38 / -` | **`100.44 / 139.89 tok/s`** (pk `137 / 151`) |
| **C4 Aggregate Decode** | `64.09 tok/s` | **`138.13 tok/s`** (`135.2` samp) | `106.45 tok/s` | `128.78 - 135.52 tok/s` |
| **C8 Aggregate Decode** | `91.11 tok/s` | **`195.82 tok/s`** (`200.2` inner) | `147.54 tok/s` | `191.04 - 193.6 tok/s` |
| **C16 Aggregate Decode** | `119.86 tok/s` | **`294.26 tok/s`** (`299.3` dec) | `221.04 tok/s` | `271.40 - 273.3 tok/s` |
| **Cold Prefill (`cached=0`, 4K / 16K / 64K)** | `4,384 / 4,218 / 3,824` | `6,028 / 5,984 / 6,109 tok/s` | `5,937 / 6,140 / 6,095` | **`6,177 / 6,127 / 6,261 tok/s`** (`4,046` @ 982K) |
| **Short-Prompt TTFT (`cached=0`)** | `198.2 ms` | **`106.5 ms`** | `119.4 ms` | `114.7 - 118.2 ms` |
| **KV Cache Capacity (`GPU_MEM_UTIL=0.75`)** | `1.33M` (`1.27x` 1M) | `4.04M` (`3.85x` 1M) | **`4.61M`** (`4.40x` 1M) | `4.11M` (`3.92x` 1M) |
| **Warm Startup (Ready / 1st Token)** | `236.1 s` (cold) | `46.08 / 46.32 s` | `~42 s` | **`40.95 / 41.22 s`** |

*\*Licensing Note:* The default `./run.sh` configuration (`SPEC_MODE=mtp`, `NUM_SPEC_TOKENS=1`) uses only the built-in Apache-2.0 MTP layer inside `Qwen/Qwen4-35B-A3B-FP8` with zero external draft checkpoints and zero AGPL-3.0 code. `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b218715`) currently has **no license declared upstream on Hugging Face** and is strictly opt-in for internal benchmarking until licensed upstream.

---

## Optional Launch Modes

### Maximum KV Capacity (`4.61M` tokens, Plain FP8, 100% Apache-2.0)

```bash
SPEC_MODE=none ./run.sh
```

### Opt-In DFlash2 (Peak Code & JSON Throughput, Explicit Drafter Required)

```bash
SPEC_MODE=dflash2 NUM_SPEC_TOKENS=7 \
DRAFT_MODEL="RadixArk/Qwen4-35B-A3B-Dflash2" \
DRAFT_LM_HEAD_QUANT=nvfp4 \
SPEC_TOKENS_PER_BATCH_JSON='[[1,2,7],[3,4,3],[5,8,2],[9,1024,1]]' \
./run.sh
```

### Run the Built-In Benchmark Suite

```bash
python3 bench/bench_qwen4.py --name qwen4-bench --mode full --reps 6 --concurrency 4,8,16 --prefill 4096,16384,65536
```

---

## What's Under the Hood

1. **Triton Block-FP8 MoE + Deterministic Blackwell `sm_121` FP8 TC Prefill MoE (`T2-2 v3`):** Replaces stock DeepGEMM E8M0 scale conversion with native FP32 block-128 Triton decode + a custom deterministic `sm_121` FP8 Tensor Core prefill MoE kernel (`compute-sanitizer` `memcheck`/`synccheck`/`initcheck` 0 errors, `rms=0.000000` repeatability) and `--max-num-batched-tokens 8192`.
2. **Single-Copy Hybrid Online MXFP8 Dense + FP8 `lm_head` (`T2-1`):** Converts 160 BF16 dense projections (`shared_expert`, `gdn`, `qsa`) + target `lm_head` online (`-1.71 GiB` UMA), routing `M<=4` to custom `sm_121` W8A16 GEMV, `5..127` to FlashInfer `b12x`, and `>=128` to cuDNN MXFP8. Also populates missing `2048`-width SM121 skinny GEMM plans and enables `hc_up_gate_mix_triton` on `sm_121`.
3. **Async Layer-0 512B `O_DIRECT` Linux AIO PLE Offload (`T2-3`):** Replaces vLLM's Python `preadv` loop for the 20.48 GB N-gram PLE table with a 4-thread C11 512B `O_DIRECT` Linux AIO engine overlapped behind Layer 0, reclaiming **20.48 GiB** of unified memory (`+3M` KV tokens) with zero page-cache bloat.
4. **Fast Startup Pipeline:** Double-buffered `O_DIRECT` safetensors loader (`~5 s`), `--skip-mm-profiling` (keeps live on-demand Vision with zero resolution caps), FP8 KV + FP8 indexer KV (`11,520 B/tok`), FP16 GDN SSM state, targeted `FULL_AND_PIECEWISE` CUDA graphs (zero concurrency caps), and an AOT CuTeDSL `.o` disk cache (`hits=52/52` to `53/53`, `-15.6 s` warm boot).

---

## Verification & Quality Gates

- **Determinism:** `rms = 0.0, max = 0.0` back-to-back eager repeatability (`pt=364, 430, 1705`).
- **24,917-Token Multi-Domain NLL:** Default Apache-2.0 MTP `k=1` `delta = -0.002144` nats/tok vs. BF16-dense Triton (strictly lower NLL) and `+0.000021` vs. paired plain FP8 (`rank1 = 99.84%`). Opt-in DFlash2 `delta = -0.001900` vs. BF16-dense.
- **Functional Smoke (`7/7` PASS):** Chat, `reasoning_effort` thinking on/off, 2-turn tool calling, strict JSON schema, multilingual SSE (ko/ja/zh `0` `U+FFFD`), and live Vision (red/blue) both pre- and post-soak with `--skip-mm-profiling`.
- **Long-Context Needles & Resident Soak:** `9/9` exact (`16K / 128K / 256K`) on both tracks, `15/15` exact up to **`982,501` tokens (~1M @ `4,046 tok/s`)**, and `4x64K` (`267K` concurrent tokens) resident soak `4/4` PASS (`min MemAvailable = 22.16 GiB`, `pswpout_delta = 0`).
- **Greedy Caveat:** Paired `plain` vs. `drafted` greedy output matches 1/4 bit-exact (`code` exact, `reasoning` 4/4, `math` exact final answer) with 3 near-tie (`0.0-0.375` nat) flips across `M=1` vs. `M>1` verify under `VLLM_BATCH_INVARIANT=0` (same behavior as stock vLLM).

---

## Licenses and Credits

See [NOTICE](NOTICE) and [LICENSE](LICENSE) for full pinned revisions, upstream pull requests, copyright notices, and SPDX licenses:

- **Target weights:** [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (rev `4d35041fcd017a5608bd83bb65388757919d029c`, Apache-2.0).
- **Serving engine:** [vLLM](https://github.com/vllm-project/vllm) `vllm/vllm-openai:qwen4-arm64-cu132` (`sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67`, vLLM `0.1.dev26393+gf247de72b`, Apache-2.0).
- **Upstream vLLM PRs (all Apache-2.0):**
  - `#71659` (`gau-nernst`, head `90d317c06a31`, merged `937ab3837e9b`)
  - `#66787` (`mercant1982`, integrating `Harry-2546` and `Lucky-Lodhi2004` `#56295`, sha `1f302c195e1e`)
  - `#71874` (`askliar`, sha `c76f021ca565`)
  - `#71743` (`yeh-sudo`, sha `663f7aae7250`)
  - `#54912` (`jschmied`, sha `83eb5568c0d8`)
  - `#71367` (`positive666`, sha `d0da5f848a81`)
  - `#66791` (`positive666`, head `c9ad4977adbc`, merged `e1dceabda959`, Qwen4Exp SM121 skinny GEMM)
  - `#71906` (`LDD19`, head `291214116c05`, Qwen4Exp HC `up_gate_mix` Triton fusion)
  - `#71760` (`kihan-lee`, head `e407200c8abc`, merged `2d97547718d5`, DGX Spark FP8 KV & timeout inspiration)
- **MIT-licensed recipe infrastructure and kernels:** Adapted in part from `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark` (commit `98341aa4`, MIT); FlashInfer `mm_mxfp8` / `mxfp8_quantize` (Apache-2.0).
- **Drafter license status:**
  - Built-in native MTP (`SPEC_MODE=mtp`): included inside `Qwen/Qwen4-35B-A3B-FP8` (**Apache-2.0**).
  - `Piggy12/Qwen4-35B-A3B-dmtp` (`dfa64aaed366`, **Apache-2.0**; upstream vLLM PR `#71185` `dba1f1c68827` staged in `patches/upstream/`).
  - `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b218715`, **UNLICENSED UPSTREAM**; opt-in internal benchmark only).

Zero AGPL-3.0 code is included in this repository.

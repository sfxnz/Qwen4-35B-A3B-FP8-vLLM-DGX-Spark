# Qwen4-35B-A3B-FP8 on 1x NVIDIA DGX Spark (GB10, vLLM)

Production serving recipe and optimization stack for `Qwen/Qwen4-35B-A3B-FP8` on a single NVIDIA DGX Spark (`GB10`, `sm_121`, 48 SMs, 128 GB unified LPDDR5X, `TP=1`, driver `580.178.04` / CUDA 13.0, steady `2,200 MHz` clock lock).

> **Licensing Notice (Dual-Track Policy):**
> - **100% Apache-2.0 Publishable Track (Recommended Default):** `Qwen/Qwen4-35B-A3B-FP8` (Apache-2.0) running with built-in native `SPEC_MODE=mtp` (`NUM_SPEC_TOKENS=1` or `2`) or `SPEC_MODE=none` (plain FP8). Requires zero external drafter checkpoints and contains zero AGPL-3.0 code.
> - **Internal Benchmark Track (`SPEC_MODE=dflash2`):** `RadixArk/Qwen4-35B-A3B-Dflash2` (rev `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`) currently has **UNLICENSED UPSTREAM** status on Hugging Face (no license declared as of 2026-12-04; HF Discussion #1 unanswered). Treat `SPEC_MODE=dflash2` as internal benchmark only unless RadixArk declares a compatible license or you obtain explicit approval.

---

## Measured Results on 1x NVIDIA DGX Spark (`spark1`, 2,200 MHz)

Empirical Hardware SOL anchors measured on `spark1`: `218.99 GB/s` D2D copy BW, `54.07 GB/s` H2D copy BW, `96.40 TFLOPS` BF16 cuBLAS (`~192.8 TFLOPS` FP8 TC), `11.6 GB/s` raw NVMe `O_DIRECT`.

| Metric | B0a Stock Plain FP8 (`auto` DeepGEMM) | B0b Stock DFlash2 (`auto` DeepGEMM) | **100% Apache-2.0 Plain FP8 (`:t2`)** | **100% Apache-2.0 Native MTP `k=1` (`:t2`)** | **Internal DFlash2 (`:t2`, UNLICENSED UPSTREAM)** | Gain vs B0a / B0b |
|---|---:|---:|---:|---:|---:|---|
| **C1 Greedy Prose** | `29.05 tok/s` (`34.4 ms`) | `41.53 tok/s` (`62.7 ms`) | `53.37 tok/s` (`18.7 ms`, **87.5%** FP8-dense SOL) | **`66.63 tok/s`** (`26.2 ms`, pk `70.2`, **~100%** B2b SOL) | `58.27 tok/s` (`40.4 ms`, pk `72.8`) | **`2.29x` B0a / `+60.4%` B0b** |
| **C1 Sampled Think-Off / Think-On** | `29.63 / 29.94` | `38.65 / 33.69` | - | **`64.09 / 60.70`** (pk `68.0 / 65.5`) | `57.05 / 51.47` (`54.21` S2) | **`2.16x / 2.03x` B0a** |
| **C1 Greedy Code** | `25.02 tok/s` | `64.56 tok/s` | `53.38 tok/s` | `70.95 tok/s` (`88.7%` acc, `71.62` inner) | **`99.75 tok/s`** (`100.44` RC, pk **`137.0`**, **100%** B2b SOL) | **`4.01x` B0a / `+55.6%` B0b** |
| **C1 Greedy Structured JSON** | `30.06 tok/s` | `88.13 tok/s` | - | `73.95 tok/s` (`98.2%` acc; `77.37` `k=2`) | **`138.79 tok/s`** (`139.89` RC, pk **`151.4`**) | **`4.65x` B0a / `+58.7%` B0b** |
| **C4 Aggregate Decode** | `64.09 tok/s` | `71.51 tok/s` | `106.45 tok/s` | **`138.13 tok/s`** (`139.5` dec, `135.2` samp) | `128.78 tok/s` (`135.5` RC, `128.9` samp) | **`2.16x` B0a / `+93.2%` B0b** |
| **C8 Aggregate Decode** | `91.11 tok/s` | `96.18 tok/s` | `147.54 tok/s` | **`195.82 tok/s`** (`198.9` dec; `200.2` inner) | `191.04 tok/s` (`193.6` S2) | **`2.15x` B0a / `+103.6%` B0b** |
| **C16 Aggregate Decode** | `119.86 tok/s` | `111.87 tok/s` | `221.04 tok/s` | **`294.26 tok/s`** (`299.3` dec, `94.0 ms/brnd`) | `271.40 tok/s` (`273.3` S2) | **`2.46x` B0a / `2.63x` B0b** |
| **Cold Prefill (`cached=0`, 4K/16K/64K)** | `4,384 / 4,218 / 3,824` (`20-23%` SOL) | `4,358 / 4,205 / 4,230` | `5,937 / 6,140 / 6,095` | `6,028 / 5,984 / 6,109` (`6,337` @ 16K `k=2`) | **`6,177 / 6,127 / 6,261`** (`6,531` on `prefill_ab`, **34-35%** Mixed SOL) | **`+41% / +45% / +64%` B0a** |
| **Short-Prompt TTFT (`54` tok, `cached=0`)** | `198.2 ms` | `186.6 ms` | `119.4 ms` | **`106.5 ms`** (`105.5 ms` inner, `95%` Zipf BW floor) | `118.2 ms` (`114.7 ms` RC) | **`-46.3%` B0a / `-42.9%` B0b** |
| **KV Cache Capacity (`GPU_MEM_UTIL=0.75`)** | `1,334,364` (`1.27x` @ 1M) | `709,800` (`0.68x` @ 1M) | **`4,613,949`** (`4.40x` @ 1M) | `4,037,177` (`3.85x` @ 1M) | `4,109,315` (`3.92x` @ 1M) | **`3.46x` B0a / `5.79x` B0b** |
| **Warm Startup (ready / 1st tok)** | `236.1 s` (cold) | `133.3 / 133.7 s` (`198.6 s` cold) | `~42 s` (warm) | **`46.08 / 46.32 s`** (`CuTeDSL hits=52/52`) | **`40.95 / 41.22 s`** (repeat `41.52 / 41.80 s`, `hits=53/53`) | **`4.82x` faster than B0b cold** |
| **Host Stability (`pswpout_delta`, `MemAvail`)** | `0`, `22.2 GiB` | `0`, `23.6 GiB` | `0`, `21.7 GiB` | `0`, `22.1 GiB` | `0`, `23.0 GiB` | Zero swap, `flags=[]` |

---

## Key Optimizations Included

1. **Upstream Apache-2.0 vLLM Fixes (`patches/bringup/`, `patches/tier1/`):**
   - `0001`: PR `#66787` Qwen4Exp auxiliary hidden state capture (`QWEN4_DFLASH_AUX_MODE=post_mix` verified `+34%` code AL over `hc_mean`).
   - `0002`: PR `#71874` DFlash context-limit KV slot guard.
   - `0003`: PR `#71743` NVFP4 quantized draft `lm_head` (`DRAFT_LM_HEAD_QUANT=nvfp4`, `-3.0 ms/rnd`).
   - `0004`: PR `#54912` QSA raw-key ring widening (unlocks `k=5..7` without divisibility assertion).
   - `0005`: PR `#71367` prefer GB10-tuned Triton block-FP8 MoE on SM120/SM121 (`-10 ms/rnd` vs DeepGEMM, no E8M0 scale rounding).
   - `0006`: SM121 `2048`-width skinny GEMM plans + `ParallelLMHead` match + HC `small_m`/`triton` guards (`#66791` / `#71906`).
2. **Tier 1 Serving Architecture:**
   - `--kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8` (`11,520 B/tok`, `-16.7%` KV footprint vs BF16 indexer).
   - `--mamba-ssm-cache-dtype float16` (halves GDN recurrent state traffic across C1-C16).
   - `--max-num-batched-tokens 8192` (breaks the `1,120`-tok 69-chunk spec-decode prefill stall).
   - Targeted `FULL_AND_PIECEWISE` CUDA graphs (`prefill=[1..256]`, `decode=[1,2,4,8,16]`; clean eager fallback for larger batches with zero concurrency caps).
   - Adaptive batch-size spec schedule for DFlash2 (`[[1,2,7],[3,4,3],[5,8,2],[9,1024,1]]`).
   - `--skip-mm-profiling` (`-15.5 s` warm startup while preserving full on-demand Vision support with zero resolution caps).
3. **Tier 2 Custom Blackwell `sm_121` Kernels & System Hooks (`kernels/`, `patches/tier1/`, all opt-in via env vars):**
   - **`QWEN4_T21_HYBRID_DENSE=lm_head,shared_expert,gdn,qsa`:** Post-load regime-split MXFP8 dense (`M<=4` custom `sm_121` W8A16 GEMV, `5..127` FlashInfer `b12x`, `>=128` 128-aligned cuDNN MXFP8) + per-channel FP8 `lm_head`. Frees `1.711 GiB` VRAM, cuts `-7.5 ms/rnd` on decode, improves 24,917-token NLL (`delta_nll = -0.002096` vs BF16-dense Triton).
   - **`QWEN4_T22_PREFILL_MOE=1` (`QWEN4_T22_MIN_M=256`):** Deterministic FP32 Blackwell `sm_121` FP8 Tensor Core prefill MoE kernel (`T2-2 v3`, `0` `compute-sanitizer` errors, `rms=0.000000` back-to-back repeatability, native raw FP8 layout with zero weight duplication).
   - **`QWEN4_PLE_AIO=1` + `QWEN4_PLE_AIO_ASYNC=1` (`--engram-config '{"disk_offload": true}'`):** 512B `O_DIRECT` Linux AIO PLE gather overlapped asynchronously behind Layer 0 on prefill chunks. Reclaims `20.48 GiB` UMA (`+3.1M` KV tokens), bitwise self-check PASS.
   - **`QWEN4_ODIRECT_LOAD=1`:** Double-buffered 128 MiB pinned `O_DIRECT` target loader (`4.8 s` @ `8.0 GB/s`, zero boot page-cache bloat, skips 9 pure-PLE shards and 1,565 unused MTP tensors on DFlash2).
   - **`QWEN4_CUTEDSL_DISK_CACHE=1`:** AOT ELF `.o` disk cache (`export_to_c` / `cute.runtime.load_module`) persisting all 53 CuTeDSL warmup kernels across restarts (`hits=53, misses=0, errors=0`, `-15.6 s` warm startup).

---

## Quick Start

### 1. Build the Image

```bash
docker build -t qwen4-35b-a3b-fp8-vllm-1x-spark:t2 .
```

### 2. Launch 100% Apache-2.0 Native MTP `k=1` (Default Publishable Track)

Best overall prose (`66.63 tok/s`), think-off/think-on (`64.09 / 60.70`), C4/C8/C16 (`138 / 196 / 294 tok/s`), and short TTFT (`106.5 ms`) with zero external checkpoints (`./run.sh` defaults directly to this qualified configuration):

```bash
./run.sh
```

### 3. Launch 100% Apache-2.0 Plain FP8 (Maximum KV Capacity: `4.61M` tokens / `4.40x` @ 1M)

```bash
SPEC_MODE="none" ./run.sh
```

### 4. Launch DFlash2 Internal Benchmark Track (`UNLICENSED UPSTREAM` Drafter)

Highest code (`100.4 tok/s`, peak `137`) and structured JSON (`139.9 tok/s`, peak `151`) throughput (internal benchmark only while `RadixArk/Qwen4-35B-A3B-Dflash2` remains unlicensed):

```bash
SPEC_MODE="dflash2" NUM_SPEC_TOKENS="7" \
DRAFT_MODEL="RadixArk/Qwen4-35B-A3B-Dflash2" \
DRAFT_LM_HEAD_QUANT="nvfp4" \
SPEC_TOKENS_PER_BATCH_JSON='[[1,2,7],[3,4,3],[5,8,2],[9,1024,1]]' \
./run.sh
```

### 5. Stop Gracefully

```bash
./stop.sh
```

---

## Benchmark

Run the full 6-metric benchmark suite against the live server:

```bash
python3 bench/bench_qwen4.py --name qwen4-bench --mode full --reps 6 --concurrency 4,8,16 --prefill 4096,16384,65536
```

---

## Verification & Quality Gates

- **100% Apache-2.0 Publishable Champion (`t2-s2-final-apache2-mtp-k1`, `da1d8ac72844`, `verify/sprint2_apache_mtp/`):**
  - **Determinism:** PASS (`pt=364`, `cached=[0,0]`, `rms=0.0, max=0.0`; `430`-tok & `1,705`-tok repeat `rms=0.000000`).
  - **Functional smoke:** `7/7` PASS (`pswpout_delta=0`), including live Vision red/blue pre-soak (`0.240s/0.180s`) and post-soak (`0.162s/0.172s`) with `--skip-mm-profiling`, thinking on/off, 2-turn tool calling, structured JSON, and multilingual SSE (ko/ja/zh).
  - **24,917-token multi-domain NLL:** `mean_nll=1.301397` (`delta=-0.002144` vs BF16-dense Triton `1.303542`, strictly better; `delta=+0.000021` vs paired `:t2` plain `1.301376`, `CI95 [-0.001014, +0.000982]`, `rank1=99.84%`, `prose=0.0`, `multilingual=0.0`).
  - **Long-context needle (16K..256K):** `9/9` exact PASS (`16K` 3.33s, `128K` 23.54s, `256K` 49.15s, `cached=0`, `pswpout_delta=0`).
  - **Concurrent 4x64K soak (`267,463` tok):** `4/4` PASS (`12/12` needles in `46.53 s` = `5,749 tok/s` agg, `min_avail=22.16 GiB`, `pswpout_delta=0`).
- **DFlash2 Internal Benchmark Track (`t2-s2-final-dflash2`, `da1d8ac72844`, `verify/sprint2_dflash2/` + `verify/t2_v3_rc/`):**
  - **Determinism & Smoke:** `rms=0.0, max=0.0`, `7/7` PASS including live Vision red/blue pre-soak (`0.181s/0.178s`) and post-soak (`0.158s/0.180s`).
  - **24,917-token NLL:** `mean_nll=1.301642` (`delta=-0.001900` vs BF16-dense Triton; `delta=+0.000266` vs paired plain `:t2`, `rank1=99.82%`; `delta=-0.000259` vs prior `t2_v3_rc`, `rank1=99.84%`). Note: greedy plain vs drafted matches 1/4 exact (`code` exact, `reasoning` 4/4 exact) with the remaining 3 flipping `0.0-0.375 nat` logit ties across `M=1` vs `M>1` verify under `VLLM_BATCH_INVARIANT=0` (same behavior on native MTP and stock B0b).
  - **Long-context needle (16K..~1M):** `9/9` exact (`16K..256K` on `da1d8ac72844`) and `15/15` exact (`16K..982,501` tok [94% of 1M] 3/3 exact in `242.83 s` = `4,046 tok/s` on `t2_v3_rc`).
  - **Concurrent 4x64K soak (`267,456` tok):** `4/4` PASS (`12/12` needles in `45.71 s` = `5,851 tok/s` agg, `min_avail=22.81 GiB`, `pswpout_delta=0`).

---

## Licenses and Credits

See [NOTICE](NOTICE) for full pinned revisions, upstream pull requests, copyright notices, and SPDX licenses:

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
  - `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b218715`, **UNLICENSED UPSTREAM**; internal benchmark only).

Zero AGPL-3.0 code is included in this repository.

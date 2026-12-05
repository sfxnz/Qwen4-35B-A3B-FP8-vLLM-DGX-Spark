#!/usr/bin/env bash
# Launch Qwen4-35B-A3B-FP8 on 1x NVIDIA DGX Spark (GB10, sm_121) with vLLM.
# Uses image-ID-keyed persistent JIT caches, graceful stop, and host telemetry tagging.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IMAGE="${IMAGE:-qwen4-35b-a3b-fp8-vllm-1x-spark:t2}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-vllm}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

MODEL="${MODEL:-Qwen/Qwen4-35B-A3B-FP8}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen4-35B-A3B-FP8}"
HF_HOME_HOST="${HF_HOME_HOST:-$HOME/.cache/huggingface}"

# Speculative decoding mode: mtp (100% Apache-2.0 built-in default) | none | dflash2 (opt-in)
# Note: SPEC_MODE=dflash2 requires passing an explicit DRAFT_MODEL.
SPEC_MODE="${SPEC_MODE:-mtp}"
DRAFT_MODEL="${DRAFT_MODEL:-}"
NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-1}"
DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
DRAFT_LM_HEAD_QUANT="${DRAFT_LM_HEAD_QUANT:-}"
DRAFT_QUANT="${DRAFT_QUANT:-}"
SPEC_TOKENS_PER_BATCH_JSON="${SPEC_TOKENS_PER_BATCH_JSON:-}"
ENABLE_ADAPTIVE_VERIFICATION="${ENABLE_ADAPTIVE_VERIFICATION:-0}"
DRAFT_ATTN_BACKEND="${DRAFT_ATTN_BACKEND:-}"
QWEN4_DFLASH_AUX_MODE="${QWEN4_DFLASH_AUX_MODE:-post_mix}"

# Core serving knobs (no arbitrary limits; max-model-len defaults to auto)
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-auto}"
MOE_BACKEND="${MOE_BACKEND:-triton}"
ENGRAM_CONFIG="${ENGRAM_CONFIG:-{\"disk_offload\": true}}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
SKIP_MM_PROFILING="${SKIP_MM_PROFILING:-1}"
DISABLE_FI_AUTOTUNE="${DISABLE_FI_AUTOTUNE:-1}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ENABLE_TOOL_CALLING="${ENABLE_TOOL_CALLING:-1}"
ENABLE_REASONING="${ENABLE_REASONING:-1}"
QUANTIZATION_CONFIG="${QUANTIZATION_CONFIG:-}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE:-float16}"
COMPILATION_CONFIG="${COMPILATION_CONFIG:-{\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"prefill_cudagraph_capture_token_sizes\":[1,2,4,8,16,32,64,128,256],\"decode_cudagraph_capture_request_sizes\":[1,2,4,8,16]}}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"
EXTRA_DOCKER_ENV="${EXTRA_DOCKER_ENV:-}"

# Qualified Tier 1 / Tier 2 runtime hooks (set to 0 / empty to disable for A/B)
QWEN4_PLE_AIO="${QWEN4_PLE_AIO:-1}"
QWEN4_PLE_AIO_ASYNC="${QWEN4_PLE_AIO_ASYNC:-1}"
QWEN4_PLE_AIO_ASYNC_MIN_TOKENS="${QWEN4_PLE_AIO_ASYNC_MIN_TOKENS:-257}"
QWEN4_PLE_AIO_THREADS="${QWEN4_PLE_AIO_THREADS:-4}"
QWEN4_PLE_AIO_QD="${QWEN4_PLE_AIO_QD:-64}"
QWEN4_CUTEDSL_DISK_CACHE="${QWEN4_CUTEDSL_DISK_CACHE:-1}"
QWEN4_ODIRECT_LOAD="${QWEN4_ODIRECT_LOAD:-1}"
QWEN4_STARTUP_ZYGOTE="${QWEN4_STARTUP_ZYGOTE:-0}"
QWEN4_T22_PREFILL_MOE="${QWEN4_T22_PREFILL_MOE:-1}"
QWEN4_T22_MIN_M="${QWEN4_T22_MIN_M:-256}"
QWEN4_T22_BM_MODE="${QWEN4_T22_BM_MODE:-0}"
QWEN4_T21_HYBRID_DENSE="${QWEN4_T21_HYBRID_DENSE:-lm_head,shared_expert,gdn,qsa}"
QWEN4_T21_SMALL_M_MAX="${QWEN4_T21_SMALL_M_MAX:-4}"
QWEN4_T21_PREFILL_MIN_M="${QWEN4_T21_PREFILL_MIN_M:-128}"
QWEN4_T21_LM_HEAD_W8A16_MAX_M="${QWEN4_T21_LM_HEAD_W8A16_MAX_M:-4}"
QWEN4_T21_PREWARM_BUCKETS="${QWEN4_T21_PREWARM_BUCKETS:-4096,8192}"

READY_TIMEOUT_S="${READY_TIMEOUT_S:-1800}"
WAIT_READY="${WAIT_READY:-1}"
WARMUP="${WARMUP:-0}"
OFFLINE_HF="${OFFLINE_HF:-0}"
AUTO_BUILD="${AUTO_BUILD:-1}"

# Stop any prior instance of this container gracefully
CONTAINER_NAME="$CONTAINER_NAME" PORT="$PORT" "$SCRIPT_DIR/stop.sh"

# Resolve 12-char Docker image ID for persistent JIT caches (auto-build on first run)
IMAGE_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null | sed 's/^sha256://' | cut -c1-12 || true)"
if [ -z "$IMAGE_ID" ]; then
  if [ "$AUTO_BUILD" = "1" ]; then
    echo "[run.sh] Docker image '$IMAGE' not found locally; building from $SCRIPT_DIR ..."
    docker build -t "$IMAGE" "$SCRIPT_DIR"
    IMAGE_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE" | sed 's/^sha256://' | cut -c1-12)"
  else
    echo "[run.sh] ERROR: Docker image '$IMAGE' not found locally (run: docker build -t $IMAGE .)" >&2
    exit 1
  fi
fi

JIT_ROOT="${JIT_ROOT:-$HOME/.cache/qwen4-vllm-jit/${IMAGE_ID}}"
mkdir -p \
  "$JIT_ROOT/triton" \
  "$JIT_ROOT/vllm" \
  "$JIT_ROOT/flashinfer" \
  "$JIT_ROOT/inductor" \
  "$JIT_ROOT/cuda" \
  "$JIT_ROOT/deepgemm" \
  "$JIT_ROOT/torch_extensions" \
  "$JIT_ROOT/cutedsl" \
  "$JIT_ROOT/b12x" \
  "$JIT_ROOT/xdg" \
  "$SCRIPT_DIR/.run-state"

# Build vllm serve command args
VLLM_ARGS=(
  "$MODEL"
  --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --trust-remote-code
  --tensor-parallel-size 1
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
)

if [ "$ENABLE_PREFIX_CACHING" = "1" ]; then
  VLLM_ARGS+=(--enable-prefix-caching)
else
  VLLM_ARGS+=(--no-enable-prefix-caching)
fi

if [ "$DISABLE_FI_AUTOTUNE" = "1" ]; then
  VLLM_ARGS+=(--disable-flashinfer-autotune)
fi

if [ "$MOE_BACKEND" != "auto" ]; then
  VLLM_ARGS+=(--moe-backend "$MOE_BACKEND")
fi

if [ "$LANGUAGE_MODEL_ONLY" = "1" ]; then
  VLLM_ARGS+=(--language-model-only)
fi

if [ "$SKIP_MM_PROFILING" = "1" ]; then
  VLLM_ARGS+=(--skip-mm-profiling)
fi

if [ "$ENABLE_TOOL_CALLING" = "1" ]; then
  VLLM_ARGS+=(--enable-auto-tool-choice --tool-call-parser qwen4)
fi

if [ "$ENABLE_REASONING" = "1" ]; then
  VLLM_ARGS+=(--reasoning-parser qwen4)
fi

if [ -n "$ENGRAM_CONFIG" ]; then
  VLLM_ARGS+=(--engram-config "$ENGRAM_CONFIG")
fi

if [ -n "$QUANTIZATION_CONFIG" ]; then
  VLLM_ARGS+=(--quantization-config "$QUANTIZATION_CONFIG")
fi

if [ -n "$MAX_NUM_SEQS" ]; then
  VLLM_ARGS+=(--max-num-seqs "$MAX_NUM_SEQS")
fi

if [ -n "$MAX_NUM_BATCHED_TOKENS" ]; then
  VLLM_ARGS+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi

if [ -n "$MAMBA_SSM_CACHE_DTYPE" ]; then
  VLLM_ARGS+=(--mamba-ssm-cache-dtype "$MAMBA_SSM_CACHE_DTYPE")
fi

if [ -n "$COMPILATION_CONFIG" ]; then
  VLLM_ARGS+=(--compilation-config "$COMPILATION_CONFIG")
fi

if [ "$SPEC_MODE" = "dflash2" ]; then
  if [ -z "$DRAFT_MODEL" ]; then
    echo "[run.sh] ERROR: SPEC_MODE=dflash2 requires explicit DRAFT_MODEL=<hf-repo-or-path>." >&2
    exit 1
  fi
  SPEC_JSON="$(python3 - "$DRAFT_MODEL" "$NUM_SPEC_TOKENS" "$DRAFT_KV_DTYPE" "$DRAFT_LM_HEAD_QUANT" "$DRAFT_QUANT" "$SPEC_TOKENS_PER_BATCH_JSON" "$DRAFT_ATTN_BACKEND" "$ENABLE_ADAPTIVE_VERIFICATION" <<'PY'
import json, sys
model, nspec, kv_dt, lm_q, d_q, batch_sched, attn_be, adapt_v = sys.argv[1:9]
d = {
    "method": "dflash",
    "model": model,
    "num_speculative_tokens": int(nspec),
}
if kv_dt:
    d["kv_cache_dtype"] = kv_dt
if lm_q:
    d["draft_lm_head_quantization"] = lm_q
if d_q:
    d["quantization"] = d_q
if batch_sched:
    d["num_speculative_tokens_per_batch_size"] = json.loads(batch_sched)
if attn_be:
    d["attention_backend"] = attn_be
if adapt_v == "1":
    d["enable_adaptive_verification"] = True
print(json.dumps(d))
PY
)"
  VLLM_ARGS+=(--speculative-config "$SPEC_JSON")
elif [ "$SPEC_MODE" = "mtp" ]; then
  SPEC_JSON="$(python3 - "$NUM_SPEC_TOKENS" "$DRAFT_LM_HEAD_QUANT" <<'PY'
import json, sys
nspec, lm_q = sys.argv[1:3]
d = {
    "method": "mtp",
    "num_speculative_tokens": int(nspec),
    "index_share_for_mtp_iteration": True,
}
if lm_q:
    d["draft_lm_head_quantization"] = lm_q
print(json.dumps(d))
PY
)"
  VLLM_ARGS+=(--speculative-config "$SPEC_JSON")
elif [ "$SPEC_MODE" != "none" ]; then
  echo "[run.sh] ERROR: Unknown SPEC_MODE='$SPEC_MODE' (expected none|dflash2|mtp)" >&2
  exit 1
fi

if [ -n "$EXTRA_VLLM_ARGS" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($EXTRA_VLLM_ARGS)
  VLLM_ARGS+=("${EXTRA_ARR[@]}")
fi

# Capture host telemetry before launch
CLOCK_LOCK_STATE="$(systemctl is-active nvidia-lock-clocks.service 2>/dev/null || echo unknown)"
GPU_CLK_PRE="$(nvidia-smi --query-gpu=clocks.gr --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
MEM_AVAIL_PRE_KB="$(awk '/MemAvailable:/{print $2}' /proc/meminfo)"
PSWPOUT_PRE="$(awk '/^pswpout /{print $2}' /proc/vmstat)"
LOAD_PRE="$(awk '{print $1","$2","$3}' /proc/loadavg)"

echo "[run.sh] Launching container='$CONTAINER_NAME' image='$IMAGE' ($IMAGE_ID) spec='$SPEC_MODE' aux_mode='$QWEN4_DFLASH_AUX_MODE'"
echo "[run.sh] Host pre-launch: lock_svc=$CLOCK_LOCK_STATE gpu_clk=${GPU_CLK_PRE}MHz load=$LOAD_PRE mem_avail=$((MEM_AVAIL_PRE_KB/1024))MiB pswpout=$PSWPOUT_PRE"
echo "[run.sh] JIT cache: $JIT_ROOT"

DOCKER_ENV_ARGS=(
  -e "HF_HOME=/root/.cache/huggingface"
  -e "VLLM_ENGINE_READY_TIMEOUT_S=${READY_TIMEOUT_S}"
  -e "TRITON_CACHE_DIR=/cache/jit/triton"
  -e "VLLM_CACHE_ROOT=/cache/jit/vllm"
  -e "FLASHINFER_WORKSPACE_BASE=/cache/jit/flashinfer"
  -e "TORCHINDUCTOR_CACHE_DIR=/cache/jit/inductor"
  -e "CUDA_CACHE_PATH=/cache/jit/cuda"
  -e "DG_JIT_CACHE_DIR=/cache/jit/deepgemm"
  -e "TORCH_EXTENSIONS_DIR=/cache/jit/torch_extensions"
  -e "CUTE_DSL_CACHE_DIR=/cache/jit/cutedsl"
  -e "B12X_COMPILE_CACHE_DIR=/cache/jit/b12x"
  -e "XDG_CACHE_HOME=/cache/jit/xdg"
  -e "QWEN4_DFLASH_AUX_MODE=${QWEN4_DFLASH_AUX_MODE}"
  -e "QWEN4_PLE_AIO=${QWEN4_PLE_AIO}"
  -e "QWEN4_PLE_AIO_ASYNC=${QWEN4_PLE_AIO_ASYNC}"
  -e "QWEN4_PLE_AIO_ASYNC_MIN_TOKENS=${QWEN4_PLE_AIO_ASYNC_MIN_TOKENS}"
  -e "QWEN4_PLE_AIO_THREADS=${QWEN4_PLE_AIO_THREADS}"
  -e "QWEN4_PLE_AIO_QD=${QWEN4_PLE_AIO_QD}"
  -e "QWEN4_CUTEDSL_DISK_CACHE=${QWEN4_CUTEDSL_DISK_CACHE}"
  -e "QWEN4_ODIRECT_LOAD=${QWEN4_ODIRECT_LOAD}"
  -e "QWEN4_STARTUP_ZYGOTE=${QWEN4_STARTUP_ZYGOTE}"
  -e "QWEN4_T22_PREFILL_MOE=${QWEN4_T22_PREFILL_MOE}"
  -e "QWEN4_T22_MIN_M=${QWEN4_T22_MIN_M}"
  -e "QWEN4_T22_BM_MODE=${QWEN4_T22_BM_MODE}"
  -e "QWEN4_T21_HYBRID_DENSE=${QWEN4_T21_HYBRID_DENSE}"
  -e "QWEN4_T21_SMALL_M_MAX=${QWEN4_T21_SMALL_M_MAX}"
  -e "QWEN4_T21_PREFILL_MIN_M=${QWEN4_T21_PREFILL_MIN_M}"
  -e "QWEN4_T21_LM_HEAD_W8A16_MAX_M=${QWEN4_T21_LM_HEAD_W8A16_MAX_M}"
  -e "QWEN4_T21_PREWARM_BUCKETS=${QWEN4_T21_PREWARM_BUCKETS}"
)

if [ "$OFFLINE_HF" = "1" ]; then
  DOCKER_ENV_ARGS+=(-e "HF_HUB_OFFLINE=1" -e "TRANSFORMERS_OFFLINE=1")
fi

if [ -n "${HF_TOKEN:-}" ]; then
  DOCKER_ENV_ARGS+=(-e "HF_TOKEN=${HF_TOKEN}")
fi

if [ -n "$EXTRA_DOCKER_ENV" ]; then
  for kv in $EXTRA_DOCKER_ENV; do
    DOCKER_ENV_ARGS+=(-e "$kv")
  done
fi

T0_NS="$(date +%s%N)"

docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --network host \
  --ipc host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "${HF_HOME_HOST}:/root/.cache/huggingface" \
  -v "${JIT_ROOT}:/cache/jit" \
  "${DOCKER_ENV_ARGS[@]}" \
  "$IMAGE" \
  "${VLLM_ARGS[@]}" >/dev/null

if [ "$WAIT_READY" != "1" ]; then
  echo "[run.sh] Started '$CONTAINER_NAME' (WAIT_READY=0)."
  exit 0
fi

DEADLINE=$(( $(date +%s) + READY_TIMEOUT_S ))
READY=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  state="$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)"
  if [ "$state" != "true" ]; then
    echo "[run.sh] ERROR: Container '$CONTAINER_NAME' exited before becoming ready. Last 60 log lines:" >&2
    docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
    exit 1
  fi
  if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.5
done

if [ "$READY" != "1" ]; then
  echo "[run.sh] ERROR: Timed out after ${READY_TIMEOUT_S}s waiting for /v1/models." >&2
  docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
  exit 1
fi

T_READY_NS="$(date +%s%N)"
READY_S="$(python3 -c "print(f'{($T_READY_NS - $T0_NS)/1e9:.2f}')")"

# Measure time to first actual generated token (honest cold startup completion)
FIRST_TOK_STATUS="$(python3 - "$PORT" "$SERVED_MODEL_NAME" <<'PY'
import json, sys, urllib.request
port, model = sys.argv[1], sys.argv[2]
body = {
    "model": model,
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 4,
    "temperature": 0.0,
    "reasoning_effort": "none",
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=180) as r:
    resp = json.loads(r.read())
txt = resp["choices"][0]["message"].get("content", "")
print(json.dumps({"ok": True, "text": txt[:60], "usage": resp.get("usage", {})}))
PY
)"
T_FIRST_NS="$(date +%s%N)"
FIRST_TOK_S="$(python3 -c "print(f'{($T_FIRST_NS - $T0_NS)/1e9:.2f}')")"

MEM_AVAIL_POST_KB="$(awk '/MemAvailable:/{print $2}' /proc/meminfo)"
PSWPOUT_POST="$(awk '/^pswpout /{print $2}' /proc/vmstat)"
PSWPOUT_DELTA=$((PSWPOUT_POST - PSWPOUT_PRE))
GPU_CLK_POST="$(nvidia-smi --query-gpu=clocks.gr --format=csv,noheader,nounits | head -n1 | tr -d ' ')"

KV_LINE="$(docker logs "$CONTAINER_NAME" 2>&1 | grep -E "GPU KV cache size:|Maximum concurrency for" | tail -n 4 || true)"

cat > "$SCRIPT_DIR/.run-state/last_launch.json" <<EOF
{
  "container": "$CONTAINER_NAME",
  "image": "$IMAGE",
  "image_id": "$IMAGE_ID",
  "spec_mode": "$SPEC_MODE",
  "draft_model": "$DRAFT_MODEL",
  "num_spec_tokens": $NUM_SPEC_TOKENS,
  "aux_mode": "$QWEN4_DFLASH_AUX_MODE",
  "kv_cache_dtype": "$KV_CACHE_DTYPE",
  "indexer_kv_dtype": "$INDEXER_KV_DTYPE",
  "gpu_mem_util": $GPU_MEM_UTIL,
  "moe_backend": "$MOE_BACKEND",
  "max_num_batched_tokens": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$MAX_NUM_BATCHED_TOKENS"),
  "draft_lm_head_quant": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$DRAFT_LM_HEAD_QUANT"),
  "draft_quant": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$DRAFT_QUANT"),
  "spec_tokens_per_batch": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$SPEC_TOKENS_PER_BATCH_JSON"),
  "enable_adaptive_verification": "$ENABLE_ADAPTIVE_VERIFICATION",
  "mamba_ssm_cache_dtype": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$MAMBA_SSM_CACHE_DTYPE"),
  "compilation_config": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$COMPILATION_CONFIG"),
  "engram_config": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$ENGRAM_CONFIG"),
  "ple_aio": "$QWEN4_PLE_AIO",
  "ple_aio_async": "$QWEN4_PLE_AIO_ASYNC",
  "cutedsl_disk_cache": "$QWEN4_CUTEDSL_DISK_CACHE",
  "skip_mm_profiling": "$SKIP_MM_PROFILING",
  "odirect_load": "$QWEN4_ODIRECT_LOAD",
  "startup_zygote": "$QWEN4_STARTUP_ZYGOTE",
  "t22_prefill_moe": "$QWEN4_T22_PREFILL_MOE",
  "t21_hybrid_dense": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$QWEN4_T21_HYBRID_DENSE"),
  "ready_s": $READY_S,
  "first_token_s": $FIRST_TOK_S,
  "mem_avail_pre_gib": $(python3 -c "print(round($MEM_AVAIL_PRE_KB / 1048576, 3))"),
  "mem_avail_post_gib": $(python3 -c "print(round($MEM_AVAIL_POST_KB / 1048576, 3))"),
  "pswpout_delta": $PSWPOUT_DELTA,
  "gpu_clk_pre_mhz": $GPU_CLK_PRE,
  "gpu_clk_post_mhz": $GPU_CLK_POST,
  "clock_lock_service": "$CLOCK_LOCK_STATE"
}
EOF

echo "[run.sh] READY: /v1/models=${READY_S}s | first_token=${FIRST_TOK_S}s | first_resp=${FIRST_TOK_STATUS}"
echo "[run.sh] Host post-launch: gpu_clk=${GPU_CLK_POST}MHz mem_avail=$((MEM_AVAIL_POST_KB/1024))MiB pswpout_delta=${PSWPOUT_DELTA}"
if [ -n "$KV_LINE" ]; then
  echo "[run.sh] KV summary:"
  echo "$KV_LINE"
fi

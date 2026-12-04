#!/usr/bin/env bash
# Run Qwen4-35B-A3B-FP8 Fast-Falsification Microbenchmarks (F1-F5) under flock /tmp/inference-hillclimb.lock.
#
# Usage:
#   IMAGE=vllm/vllm-openai:qwen4-arm64-cu132 ./run_all.sh [f1 f2 f3 f4 f5]
#
# Saves JSON + Markdown reports under:
#   /home/sfxnz/projects/ai-lab/recipe-home/runs/qwen4-35b-a3b-fp8-vllm-1x-spark/profiles/microbench/

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_HOME="/home/sfxnz/projects/ai-lab/recipe-home"
WORKSPACE_HOST="${RECIPE_HOME}/workspaces/qwen4-35b-a3b-fp8-vllm-1x-spark"
OUT_HOST="${RECIPE_HOME}/runs/qwen4-35b-a3b-fp8-vllm-1x-spark/profiles/microbench"
LOCK_FILE="/tmp/inference-hillclimb.lock"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4-arm64-cu132}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"

if [[ "${QWEN4_FLOCK_HELD:-0}" != "1" ]]; then
    export QWEN4_FLOCK_HELD=1
    exec flock "${LOCK_FILE}" "$0" "$@"
fi

mkdir -p "${OUT_HOST}"

TARGETS=("$@")
if [[ ${#TARGETS[@]} -eq 0 ]]; then
    TARGETS=(f1 f2 f3 f4 f5)
fi

IMG_ID="$(docker image inspect -f '{{.Id}}' "${IMAGE}" | sed 's/sha256://' | cut -c1-12)"
JIT_CACHE_DIR="${JIT_CACHE_DIR:-$HOME/.cache/qwen4-jit/${IMG_ID}}"
mkdir -p "${JIT_CACHE_DIR}"/{triton,vllm,flashinfer,inductor,cuda,deepgemm,torch_ext}

run_in_container() {
    local script="$1"
    local out_json="$2"
    shift 2
    echo "================================================================"
    echo "[microbench] Running ${script} inside ${IMAGE} (${IMG_ID})"
    echo "================================================================"
    docker run --rm \
        --gpus all \
        --ipc host \
        --shm-size 16g \
        --cap-add IPC_LOCK \
        --ulimit memlock=-1:-1 \
        -v "${WORKSPACE_HOST}:/workspace" \
        -v "${OUT_HOST}:/out/microbench" \
        -v "${HF_CACHE}:/root/.cache/huggingface:ro" \
        -v "${JIT_CACHE_DIR}:/cache/jit" \
        -e TRITON_CACHE_DIR=/cache/jit/triton \
        -e VLLM_CACHE_ROOT=/cache/jit/vllm \
        -e FLASHINFER_WORKSPACE_BASE=/cache/jit/flashinfer \
        -e TORCHINDUCTOR_CACHE_DIR=/cache/jit/inductor \
        -e CUDA_CACHE_PATH=/cache/jit/cuda \
        -e DG_JIT_CACHE_DIR=/cache/jit/deepgemm \
        -e TORCH_EXTENSIONS_DIR=/cache/jit/torch_ext \
        --entrypoint python3 \
        "${IMAGE}" \
        "/workspace/microbench/${script}" \
        --out "/out/microbench/${out_json}" \
        "$@"
}

for tgt in "${TARGETS[@]}"; do
    case "${tgt}" in
        f1) run_in_container f1_moe_fp8.py f1_moe_fp8.json ;;
        f2) run_in_container f2_lm_head.py f2_lm_head.json ;;
        f3) run_in_container f3_dense_fp8.py f3_dense_fp8.json ;;
        f4)
            echo "================================================================"
            echo "[microbench] Running F4 (PLE 512B O_DIRECT Linux AIO) on host NVMe"
            echo "================================================================"
            python3 "${SCRIPT_DIR}/f4_ple_aio.py" --out "${OUT_HOST}/f4_ple_aio.json"
            ;;
        f5) run_in_container f5_hc_rmsnorm.py f5_hc_rmsnorm.json ;;
        *)
            echo "Unknown target: ${tgt} (expected f1, f2, f3, f4, or f5)" >&2
            exit 2
            ;;
    esac
done

echo "[microbench] Completed targets: ${TARGETS[*]} -> ${OUT_HOST}"

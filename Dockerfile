# SPDX-License-Identifier: Apache-2.0
# Qwen4-35B-A3B-FP8 + DFlash2 on 1x NVIDIA DGX Spark (GB10, sm_121)
# Pinned base image: vllm/vllm-openai:qwen4-arm64-cu132 (vLLM 0.1.dev26393+gf247de72b)
FROM vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67

COPY patches/bringup/ /tmp/bringup_patches/
COPY patches/tier1/*.patch /tmp/tier1_patches/
COPY patches/tier1/qwen4_odirect_loader.py patches/tier1/qwen4_startup_zygote.py patches/tier1/qwen4_site_hooks.py /opt/qwen4/hooks/
COPY kernels/ /opt/qwen4/kernels/
COPY microbench/common.py /opt/qwen4/microbench/common.py

RUN set -eu \
    && if ! command -v patch >/dev/null 2>&1; then \
         apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*; \
       fi \
    && VLLM_PKG_PARENT="$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" \
    && SITE_DIR="$(python3 -c 'import site; print(site.getsitepackages()[0])')" \
    && cd "$VLLM_PKG_PARENT" \
    && for p in /tmp/bringup_patches/*.patch /tmp/tier1_patches/*.patch; do \
         echo "Applying $p ..." && patch -p1 --batch --forward -i "$p"; \
       done \
    && rm -rf /tmp/bringup_patches /tmp/tier1_patches \
    && gcc -O3 -std=c11 -pthread -shared -fPIC \
         /opt/qwen4/kernels/ple_aio_native.c -o /opt/qwen4/kernels/ple_aio_native.so \
    && printf '/opt/qwen4/hooks\nimport qwen4_site_hooks; qwen4_site_hooks.bootstrap()\n' \
         > "${SITE_DIR}/qwen4_site_hooks.pth" \
    && python3 -c '\
import vllm, qwen4_site_hooks, qwen4_odirect_loader; \
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel, Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration; \
from vllm.models.qwen4_exp.nvidia.low_latency_gemm import QWEN4_EXP_SM121_GEMM_PLANS; \
from vllm.model_executor.models.interfaces import supports_eagle3, EagleModelMixin; \
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig; \
assert issubclass(Qwen4ExpModel, EagleModelMixin), "Qwen4ExpModel must inherit EagleModelMixin"; \
assert supports_eagle3(Qwen4ExpForCausalLM), "Qwen4ExpForCausalLM must support eagle3"; \
assert supports_eagle3(Qwen4ExpForConditionalGeneration), "Qwen4ExpForConditionalGeneration must support eagle3"; \
assert "draft_lm_head_quantization" in DFlash2SpeculatorConfig.supported_options; \
assert (248320, 2048) in QWEN4_EXP_SM121_GEMM_PLANS, "2048-width SM121 skinny GEMM plan missing"; \
assert (12288, 2048) in QWEN4_EXP_SM121_GEMM_PLANS, "GDN QKVZ SM121 skinny GEMM plan missing"; \
qwen4_site_hooks._register_t21_custom_ops(); \
print("Tier 1 + Tier 2 opt-in image verification PASSED:", vllm.__version__)'

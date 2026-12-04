# SPDX-License-Identifier: Apache-2.0
# Qwen4-35B-A3B-FP8 + DFlash2 on 1x NVIDIA DGX Spark (GB10, sm_121)
# Pinned base image: vllm/vllm-openai:qwen4-arm64-cu132 (vLLM 0.1.dev26393+gf247de72b)
FROM vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67

COPY patches/bringup/ /tmp/bringup_patches/

RUN set -eu \
    && if ! command -v patch >/dev/null 2>&1; then \
         apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*; \
       fi \
    && VLLM_PKG_PARENT="$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" \
    && cd "$VLLM_PKG_PARENT" \
    && for p in /tmp/bringup_patches/*.patch; do \
         echo "Applying $p ..." && patch -p1 --batch --forward -i "$p"; \
       done \
    && rm -rf /tmp/bringup_patches \
    && python3 -c '\
import vllm; \
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel, Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration; \
from vllm.model_executor.models.interfaces import supports_eagle3, EagleModelMixin; \
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig; \
assert issubclass(Qwen4ExpModel, EagleModelMixin), "Qwen4ExpModel must inherit EagleModelMixin"; \
assert supports_eagle3(Qwen4ExpForCausalLM), "Qwen4ExpForCausalLM must support eagle3"; \
assert supports_eagle3(Qwen4ExpForConditionalGeneration), "Qwen4ExpForConditionalGeneration must support eagle3"; \
assert "draft_lm_head_quantization" in DFlash2SpeculatorConfig.supported_options; \
print("Bringup patch verification PASSED:", vllm.__version__)'

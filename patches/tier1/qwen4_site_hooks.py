# SPDX-License-Identifier: MIT
# Copyright (c) 2026 sfxnz
"""Zero-overhead Python startup import hook dispatcher for Qwen4-35B-A3B-FP8 on 1x DGX Spark.

Loaded via `/usr/local/lib/python3.14/dist-packages/qwen4_site_hooks.pth` using ONLY
Python stdlib at top level. Installs a lightweight `sys.meta_path` post-import watcher
that never imports `torch` or `vllm` eagerly (0 MB overhead for helper processes or CLI
commands) and fires opt-in hooks strictly when the corresponding vLLM module loads.

All optimization toggles default to OFF (`0` / empty) so every lever is independently
A/B-testable without rebuilding the Docker image:
  - `QWEN4_PLE_AIO=1`                : T2-3 512B O_DIRECT Linux AIO for PLE disk offload
      * `QWEN4_PLE_AIO_ASYNC=1`      : async Layer-0 overlap for prefill PLE AIO
  - `QWEN4_CUTEDSL_DISK_CACHE=1`     : AOT ELF `.o` disk cache for CuTeDSL warmup kernels
  - `QWEN4_ODIRECT_LOAD=1`           : T1-6 single-node pinned O_DIRECT safetensors loader
  - `QWEN4_T22_PREFILL_MOE=1`        : T2-2 v3 deterministic Blackwell sm_121 FP8 TC prefill MoE (M >= min_m)
      * `QWEN4_T22_MIN_M=256`        : min token count to route prefill MoE to T2-2 v3
      * `QWEN4_T22_BM_MODE=0`        : 0=auto, 64=BM64, 128=BM128
  - `QWEN4_T21_HYBRID_DENSE=<csv>`   : T2-1 hybrid regime-split MXFP8 dense / FP8 target lm_head
      * Comma-separated groups: `lm_head`, `gdn`, `qsa`, `shared_expert`, `hyper_connection`
      * `QWEN4_T21_SMALL_M_MAX=4`    : max M for W8A16 sm_121 GEMV (5..127 -> b12x, >=128 -> cuDNN)
      * `QWEN4_T21_PREFILL_MIN_M=128`: min M for 128-aligned bucketed cuDNN MXFP8
      * `QWEN4_T21_LM_HEAD_W8A16_MAX_M=4` : max M for target lm_head per-ch FP8 W8A16 GEMV
      * `QWEN4_T21_PREWARM_BUCKETS=128,256,512,1024,2048,4096,8192`
"""
from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import os
import sys
from pathlib import Path
from typing import Callable, Optional

_INSTALLED = False
_T22_SCRATCH: dict[str, object] = {}
_T22_LOGGED = False
_T22_WARNED = False
_T21_OPS_REGISTERED = False


def _is_mp_helper() -> bool:
    """Skip multiprocessing utility helpers so they keep a minimal footprint."""
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 == "-c" and len(sys.argv) > 1:
        code = sys.argv[1]
        if "multiprocessing.resource_tracker" in code or "multiprocessing.forkserver" in code:
            return True
    return False


def _any_hook_requested() -> bool:
    return (
        os.environ.get("QWEN4_PLE_AIO", "0") == "1"
        or os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") == "1"
        or os.environ.get("QWEN4_ODIRECT_LOAD", "0") == "1"
        or os.environ.get("QWEN4_STARTUP_ZYGOTE", "0") == "1"
        or os.environ.get("QWEN4_T22_PREFILL_MOE", "0") == "1"
        or bool((os.environ.get("QWEN4_T21_HYBRID_DENSE", "") or "").strip())
    )


def _ensure_paths() -> None:
    """Ensure /opt/qwen4/hooks and /opt/qwen4/kernels (or local paths) are importable."""
    for cand in (
        "/opt/qwen4/hooks",
        "/opt/qwen4/kernels",
        str(Path(__file__).resolve().parent),
        str(Path(__file__).resolve().parent.parent.parent / "kernels"),
    ):
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)


def _hook_ple_aio(_module) -> None:
    if os.environ.get("QWEN4_PLE_AIO", "0") != "1":
        return
    _ensure_paths()
    import ple_aio_offload

    ple_aio_offload.install()


def _hook_cutedsl_hc(module) -> None:
    if os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") != "1":
        return
    _ensure_paths()
    import cutedsl_disk_cache

    cutedsl_disk_cache.install_hc_down_silu(module)


def _hook_cutedsl_skinny(module) -> None:
    if os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") != "1":
        return
    _ensure_paths()
    import cutedsl_disk_cache

    cutedsl_disk_cache.install_skinny_gemm(module)


def _hook_cutedsl_warmup(module) -> None:
    if os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") != "1":
        return
    _ensure_paths()
    import cutedsl_disk_cache

    cutedsl_disk_cache.install_warmup_summary(module)


def _hook_odirect_load(_module) -> None:
    if os.environ.get("QWEN4_ODIRECT_LOAD", "0") != "1":
        return
    _ensure_paths()
    import qwen4_odirect_loader

    qwen4_odirect_loader.install()


def _hook_startup_zygote_su(_module) -> None:
    if os.environ.get("QWEN4_STARTUP_ZYGOTE", "0") != "1":
        return
    _ensure_paths()
    import qwen4_startup_zygote

    qwen4_startup_zygote.install_mp_context_hook()


def _hook_startup_zygote_eu(_module) -> None:
    if os.environ.get("QWEN4_STARTUP_ZYGOTE", "0") != "1":
        return
    _ensure_paths()
    import qwen4_startup_zygote

    qwen4_startup_zygote.install_engine_utils_hook()


def _hook_t22_prefill_moe(fp8_mod) -> None:
    """Wrap Fp8MoEMethod.apply to dispatch large-M prefill MoE to T2-2 v3 on sm_121."""
    if os.environ.get("QWEN4_T22_PREFILL_MOE", "0") != "1":
        return
    cls = getattr(fp8_mod, "Fp8MoEMethod", None)
    if cls is None or getattr(cls.apply, "_qwen4_t22", False):
        return

    _ensure_paths()
    min_m = int(os.environ.get("QWEN4_T22_MIN_M", "256") or "256")
    bm_mode = int(os.environ.get("QWEN4_T22_BM_MODE", "0") or "0")

    import torch
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend

    orig_apply = cls.apply

    @functools.wraps(orig_apply)
    def wrapped_apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input,
    ):
        global _T22_LOGGED, _T22_WARNED
        if (
            self.fp8_backend == Fp8MoeBackend.TRITON
            and self.block_quant
            and not layer.apply_router_weight_on_input
            and shared_experts is None
            and layer.expert_map is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.shape[0] >= min_m
            and not torch.cuda.is_current_stream_capturing()
            and layer.w13_weight.shape == (256, 1024, 2048)
            and layer.w2_weight.shape == (256, 2048, 512)
        ):
            try:
                import moe_fp8_prefill_sm121 as t22

                w13_scale = getattr(layer, f"w13_{self.weight_scale_name}")
                w2_scale = getattr(layer, f"w2_{self.weight_scale_name}")
                if w13_scale.shape == (256, 8, 16) and w2_scale.shape == (256, 16, 4):
                    out = t22.run_moe_fp8_prefill_sm121(
                        x,
                        layer.w13_weight,
                        w13_scale,
                        layer.w2_weight,
                        w2_scale,
                        topk_ids,
                        topk_weights,
                        scratch=_T22_SCRATCH,
                        bm_mode=bm_mode,
                    )
                    if not _T22_LOGGED:
                        _T22_LOGGED = True
                        print(
                            f"qwen4: T2-2 v3 sm_121 FP8 TC prefill MoE active "
                            f"(first M={x.shape[0]}, min_m={min_m}, bm_mode={bm_mode})",
                            flush=True,
                        )
                    return out
            except Exception as exc:
                if not _T22_WARNED:
                    _T22_WARNED = True
                    print(
                        f"qwen4: T2-2 v3 prefill MoE fallback -> Triton ({exc!r})",
                        flush=True,
                    )
        return orig_apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        )

    wrapped_apply._qwen4_t22 = True
    cls.apply = wrapped_apply
    print(
        f"qwen4: T2-2 v3 sm_121 FP8 TC prefill MoE hook armed (min_m={min_m}, bm_mode={bm_mode})",
        flush=True,
    )


def _register_t21_custom_ops() -> None:
    """Register torch.compile / CUDA-graph safe custom ops for T2-1 hybrid dense + lm_head."""
    global _T21_OPS_REGISTERED
    if _T21_OPS_REGISTERED:
        return
    _ensure_paths()
    import torch
    import hybrid_fp8_dense as t21
    from vllm.utils.torch_utils import direct_register_custom_op

    # Expose torch/Optional in module globals so torch._library.infer_schema
    # can resolve stringified PEP 563 annotations on direct_register_custom_op.
    globals()["torch"] = torch
    globals()["Optional"] = Optional

    _fi_cache: dict[str, object] = {}

    def _get_fi():
        if "fi" not in _fi_cache:
            try:
                import flashinfer  # type: ignore

                if hasattr(flashinfer, "mm_mxfp8") and hasattr(flashinfer, "mxfp8_quantize"):
                    _fi_cache["fi"] = flashinfer
                else:
                    _fi_cache["fi"] = None
            except Exception:
                _fi_cache["fi"] = None
        return _fi_cache["fi"]

    def _t21_mxfp8_linear(
        x: torch.Tensor,
        w_q_u8: torch.Tensor,
        w_sf_lin: torch.Tensor,
        w_sf_swiz: torch.Tensor,
        bias: Optional[torch.Tensor],
        small_m_max: int,
        prefill_min_m: int,
        can_cudnn: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n, k = int(w_q_u8.shape[0]), int(w_q_u8.shape[1])
        x2d = x.reshape(-1, k).contiguous()
        m = int(x2d.shape[0])
        fi = _get_fi() if can_cudnn else None

        if m <= small_m_max:
            ext = t21.load_hybrid_fp8_ext()
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)
            tmp_f32 = torch.empty((m, n), dtype=torch.float32, device=x2d.device)
            ext.mxfp8_w8a16_sm121(x2d, w_q_u8, w_sf_lin, out, tmp_f32)
        elif fi is not None:
            w_q_fp8 = w_q_u8.view(torch.float8_e4m3fn)
            if m >= prefill_min_m:
                m_bkt = t21.select_cudnn_bucket(m)
                if m_bkt > m:
                    x_pad = torch.zeros((m_bkt, k), dtype=torch.bfloat16, device=x2d.device)
                    x_pad[:m].copy_(x2d)
                else:
                    x_pad = x2d
                x_mx, x_sf = fi.mxfp8_quantize(x_pad, is_sf_swizzled_layout=True)
                out_pad = fi.mm_mxfp8(
                    x_mx, w_q_fp8.T, x_sf, w_sf_swiz, out_dtype=torch.bfloat16, backend="cudnn"
                )
                out = out_pad[:m].contiguous() if m_bkt > m else out_pad
            else:
                x_mx, x_sf = fi.mxfp8_quantize(x2d, is_sf_swizzled_layout=True)
                out = fi.mm_mxfp8(
                    x_mx, w_q_fp8.T, x_sf, w_sf_swiz, out_dtype=torch.bfloat16, backend="b12x"
                )
        else:
            wf = w_q_u8.view(torch.float8_e4m3fn).float().view(n, k // 32, 32)
            sc = torch.pow(2.0, w_sf_lin.float() - 127.0)
            w_bf = (wf * sc.unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)
            out = torch.nn.functional.linear(x2d, w_bf)

        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], n)

    def _t21_mxfp8_linear_fake(
        x: torch.Tensor,
        w_q_u8: torch.Tensor,
        w_sf_lin: torch.Tensor,
        w_sf_swiz: torch.Tensor,
        bias: Optional[torch.Tensor],
        small_m_max: int,
        prefill_min_m: int,
        can_cudnn: bool,
    ) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], w_q_u8.shape[0]), dtype=torch.bfloat16)

    def _t21_fp8_lm_head(
        x: torch.Tensor,
        w_q_u8: torch.Tensor,
        row_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        w8a16_max_m: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        vocab, hidden = int(w_q_u8.shape[0]), int(w_q_u8.shape[1])
        x2d = x.reshape(-1, hidden).contiguous()
        m = int(x2d.shape[0])
        if m <= w8a16_max_m:
            ext = t21.load_hybrid_fp8_ext()
            out = torch.empty((m, vocab), dtype=torch.bfloat16, device=x2d.device)
            tmp_f32 = torch.empty((m, vocab), dtype=torch.float32, device=x2d.device)
            ext.fp8_perch_w8a16_sm121(x2d, w_q_u8, row_scale, out, tmp_f32)
        else:
            xs = x2d.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
            xq = (x2d.float() / xs).to(torch.float8_e4m3fn)
            out = torch._scaled_mm(
                xq,
                w_q_u8.view(torch.float8_e4m3fn).T,
                scale_a=xs,
                scale_b=row_scale.view(1, vocab),
                out_dtype=torch.bfloat16,
            )
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], vocab)

    def _t21_fp8_lm_head_fake(
        x: torch.Tensor,
        w_q_u8: torch.Tensor,
        row_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        w8a16_max_m: int,
    ) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], w_q_u8.shape[0]), dtype=torch.bfloat16)

    direct_register_custom_op(
        op_name="qwen4_t21_mxfp8_linear",
        op_func=_t21_mxfp8_linear,
        fake_impl=_t21_mxfp8_linear_fake,
    )
    direct_register_custom_op(
        op_name="qwen4_t21_fp8_lm_head",
        op_func=_t21_fp8_lm_head,
        fake_impl=_t21_fp8_lm_head_fake,
    )
    _T21_OPS_REGISTERED = True


def _apply_t21_hybrid_dense(model, groups: list[str]) -> None:
    """Convert selected target BF16 dense modules and/or lm_head to T2-1 hybrid MXFP8/FP8."""
    import gc
    import time
    import torch
    import hybrid_fp8_dense as t21
    from vllm.model_executor.layers.linear import (
        LinearBase,
        LinearMethodBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    _register_t21_custom_ops()
    # Ensure CUDA extension is compiled/loaded before graph capture.
    t21.load_hybrid_fp8_ext()

    small_m_max = int(os.environ.get("QWEN4_T21_SMALL_M_MAX", "4") or "4")
    prefill_min_m = int(os.environ.get("QWEN4_T21_PREFILL_MIN_M", "128") or "128")
    lm_head_max_m = int(os.environ.get("QWEN4_T21_LM_HEAD_W8A16_MAX_M", "4") or "4")
    buckets_raw = os.environ.get("QWEN4_T21_PREWARM_BUCKETS", "4096,8192")
    prewarm_buckets = tuple(
        int(x.strip()) for x in buckets_raw.split(",") if x.strip()
    )

    class _T21Mxfp8LinearMethod(LinearMethodBase):
        def create_weights(self, *args, **kwargs):
            raise NotImplementedError("Post-load T2-1 hybrid MXFP8 method")

        def apply(self, layer, x, bias=None):
            return torch.ops.vllm.qwen4_t21_mxfp8_linear(
                x,
                layer.t21_w_q_u8,
                layer.t21_w_sf_lin,
                layer.t21_w_sf_swiz,
                bias,
                small_m_max,
                prefill_min_m,
                layer.t21_can_cudnn,
            )

    class _T21Fp8LmHeadLinearMethod(UnquantizedLinearMethod):
        def apply(self, layer, x, bias=None):
            return torch.ops.vllm.qwen4_t21_fp8_lm_head(
                x,
                layer.t21_w_q_u8,
                layer.t21_row_scale,
                bias,
                lm_head_max_m,
            )

    class _T21Fp8LmHeadEmbedMethod(UnquantizedEmbeddingMethod):
        def apply(self, layer, x, bias=None):
            return torch.ops.vllm.qwen4_t21_fp8_lm_head(
                x,
                layer.t21_w_q_u8,
                layer.t21_row_scale,
                bias,
                lm_head_max_m,
            )

    matcher = t21.make_ablation_target_matcher(groups, include_mtp=False)
    t0 = time.perf_counter()
    converted_dense = 0
    converted_head = 0
    freed_bytes = 0
    unique_cudnn_shapes: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    with torch.no_grad():
        for name, child in list(model.named_modules()):
            if not matcher(name):
                continue
            weight = getattr(child, "weight", None)
            if (
                weight is None
                or not isinstance(weight, torch.Tensor)
                or weight.dim() != 2
                or weight.dtype != torch.bfloat16
                or not weight.is_cuda
            ):
                continue
            n, k = int(weight.shape[0]), int(weight.shape[1])

            if isinstance(child, ParallelLMHead) and isinstance(
                child.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            ):
                if k % 16 != 0:
                    continue
                row_s = (
                    weight.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0
                ).contiguous()
                w_q = (
                    (weight.float() / row_s[:, None])
                    .to(torch.float8_e4m3fn)
                    .contiguous()
                    .view(torch.uint8)
                )
                is_embed_qm = isinstance(child.quant_method, UnquantizedEmbeddingMethod)
                freed_bytes += weight.numel() * weight.element_size() - (
                    w_q.numel() + row_s.numel() * 4
                )
                del child._parameters["weight"]
                child.use_skinny_gemm = False
                child.register_buffer("t21_w_q_u8", w_q)
                child.register_buffer("t21_row_scale", row_s)
                child.quant_method = (
                    _T21Fp8LmHeadEmbedMethod()
                    if is_embed_qm
                    else _T21Fp8LmHeadLinearMethod()
                )
                converted_head += 1
            elif isinstance(child, LinearBase) and isinstance(
                child.quant_method, UnquantizedLinearMethod
            ):
                if k % 32 != 0:
                    continue
                w_q_fp8, w_sf_lin, w_sf_swiz = t21.quantize_weight_mxfp8(weight)
                w_q_u8 = w_q_fp8.view(torch.uint8).contiguous()
                can_cudnn = (n % 128 == 0) and (k % 128 == 0)
                freed_bytes += weight.numel() * weight.element_size() - (
                    w_q_u8.numel() + w_sf_lin.numel() + w_sf_swiz.numel()
                )
                del child._parameters["weight"]
                child.use_skinny_gemm = False
                child.register_buffer("t21_w_q_u8", w_q_u8)
                child.register_buffer("t21_w_sf_lin", w_sf_lin)
                child.register_buffer("t21_w_sf_swiz", w_sf_swiz)
                child.t21_can_cudnn = can_cudnn
                child.quant_method = _T21Mxfp8LinearMethod()
                if can_cudnn and (n, k) not in unique_cudnn_shapes:
                    unique_cudnn_shapes[(n, k)] = (w_q_fp8, w_sf_swiz)
                converted_dense += 1

    # Prewarm FlashInfer cuDNN MXFP8 plans once per unique (N, K) shape at boot.
    warmed_plans = 0
    if unique_cudnn_shapes and prewarm_buckets:
        try:
            import flashinfer  # type: ignore

            if hasattr(flashinfer, "mm_mxfp8") and hasattr(flashinfer, "mxfp8_quantize"):
                with torch.no_grad():
                    for (n, k), (w_q_fp8, w_sf_swiz) in unique_cudnn_shapes.items():
                        for b in prewarm_buckets:
                            if b < prefill_min_m:
                                continue
                            x_d = torch.zeros(
                                (b, k), dtype=torch.bfloat16, device=w_q_fp8.device
                            )
                            x_mx, x_sf = flashinfer.mxfp8_quantize(
                                x_d, is_sf_swizzled_layout=True
                            )
                            _ = flashinfer.mm_mxfp8(
                                x_mx,
                                w_q_fp8.T,
                                x_sf,
                                w_sf_swiz,
                                out_dtype=torch.bfloat16,
                                backend="cudnn",
                            )
                            warmed_plans += 1
        except Exception as exc:
            print(f"qwen4: T2-1 cuDNN prewarm warning: {exc!r}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    print(
        f"qwen4: T2-1 hybrid dense armed in {dt:.2f}s (groups={groups}, "
        f"dense={converted_dense}, lm_head={converted_head}, "
        f"freed={freed_bytes / (1024**3):.3f} GiB, cudnn_plans={warmed_plans}, "
        f"small_m_max={small_m_max}, lm_head_max_m={lm_head_max_m})",
        flush=True,
    )


def _hook_t21_hybrid_dense(mr_mod) -> None:
    raw = (os.environ.get("QWEN4_T21_HYBRID_DENSE", "") or "").strip()
    if not raw:
        return
    groups = [g.strip() for g in raw.split(",") if g.strip()]
    if not groups:
        return

    cls = getattr(mr_mod, "GPUModelRunner", None)
    if cls is None or getattr(cls.load_model, "_qwen4_t21", False):
        return

    orig_load_model = cls.load_model

    @functools.wraps(orig_load_model)
    def wrapped_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        # Runs AFTER both target model and DFlash2 drafter have loaded (so draft NVFP4
        # lm_head has already copied target BF16 lm_head.weight safely).
        try:
            _apply_t21_hybrid_dense(self.model, groups)
        except Exception as exc:
            print(f"qwen4: T2-1 hybrid dense FAILED ({exc!r})", flush=True)
            raise
        return res

    wrapped_load_model._qwen4_t21 = True
    cls.load_model = wrapped_load_model
    print(f"qwen4: T2-1 hybrid dense hook armed (groups={groups})", flush=True)


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped_loader, callback: Callable[[object], None]):
        self._wrapped = wrapped_loader
        self._callback = callback

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        self._callback(module)

    def __getattr__(self, item):
        return getattr(self._wrapped, item)


class _Qwen4PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self, callbacks: dict[str, Callable[[object], None]]):
        self._callbacks = callbacks
        self._in_find: set[str] = set()

    def find_spec(self, fullname, path, target=None):
        cb = self._callbacks.get(fullname)
        if cb is None or fullname in self._in_find:
            return None
        self._in_find.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PostImportLoader(spec.loader, cb)
            return spec
        finally:
            self._in_find.discard(fullname)


def bootstrap() -> None:
    global _INSTALLED
    if _INSTALLED or _is_mp_helper() or not _any_hook_requested():
        return
    _INSTALLED = True

    callbacks: dict[str, Callable[[object], None]] = {}
    if os.environ.get("QWEN4_STARTUP_ZYGOTE", "0") == "1":
        _ensure_paths()
        import qwen4_startup_zygote

        qwen4_startup_zygote.arm_early()
        callbacks["vllm.utils.system_utils"] = _hook_startup_zygote_su
        callbacks["vllm.v1.engine.utils"] = _hook_startup_zygote_eu
    if os.environ.get("QWEN4_PLE_AIO", "0") == "1":
        callbacks["vllm.models.qwen4_exp.nvidia.ngram_embedding"] = _hook_ple_aio
    if os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") == "1":
        callbacks["vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu"] = _hook_cutedsl_hc
        callbacks["vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm"] = _hook_cutedsl_skinny
        callbacks["vllm.model_executor.warmup.cutedsl_warmup"] = _hook_cutedsl_warmup
    if os.environ.get("QWEN4_ODIRECT_LOAD", "0") == "1":
        callbacks["vllm.model_executor.model_loader.default_loader"] = _hook_odirect_load
    if os.environ.get("QWEN4_T22_PREFILL_MOE", "0") == "1":
        callbacks["vllm.model_executor.layers.quantization.fp8"] = _hook_t22_prefill_moe
    if (os.environ.get("QWEN4_T21_HYBRID_DENSE", "") or "").strip():
        callbacks["vllm.v1.worker.gpu.model_runner"] = _hook_t21_hybrid_dense

    for mod_name in list(callbacks.keys()):
        if mod_name in sys.modules:
            cb = callbacks.pop(mod_name)
            cb(sys.modules[mod_name])

    if callbacks:
        sys.meta_path.insert(0, _Qwen4PostImportFinder(callbacks))

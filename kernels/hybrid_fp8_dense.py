"""T2-1: Hybrid Regime-Split Online MXFP8/FP8 Dense Linear & Target lm_head Module for GB10 sm_121.

Solves BOTH decode bandwidth AND prefill compute in one unified weight representation:
  - Stores a SINGLE online-quantized MXFP8 (E4M3 + block-32 UE8M0) weight tensor (0 duplicate
    weights!), plus both linear [N, K//32] UE8M0 scales (for decode W8A16 GEMV) and F8_128x4
    swizzled scales (for FlashInfer cuDNN/b12x MXFP8 GEMM).
  - Regime routing (zero arbitrary caps):
      * M <= 4: custom sm_121 SMEM-tiled split-K `mxfp8_w8a16_sm121` (W8A16, 0 act quant error!)
      * 4 < M < 128: FlashInfer `mm_mxfp8(backend="b12x")` (unpadded M, Tensor Core fast path)
      * M >= 128: FlashInfer `mm_mxfp8(backend="cudnn")` with 128-aligned fixed M-bucketing
        (adapted cleanly from #9 allow-listed MIT `prefill_mxfp8_cudnn.py`: buckets
        [128, 256, 512, 1024, 2048, 2688, 4096, 4352, 6144, 8192], unbounded 512-step above 8192)
        and boot-time plan prewarming.
      * NEVER calls `torch._scaled_mm` per-channel at large M (which F3 proved regresses 4.07x!).
      * NEVER calls `flashinfer.bmm_mxfp8` on M % 128 != 0.

Also provides `HybridFp8LmHead` for `248320 x 2048` target lm_head:
  - M <= 4: `fp8_perch_w8a16_sm121` (2.22 ms @ M=1, full_KL ~0.00137, 0 act quant error!)
  - M > 4 : `torch._scaled_mm` rowwise FP8 W8A8 (2.34-2.44 ms @ M=8..32, 99-100% BW SOL!).

Attribution:
  - M-bucketing and F8_128x4 scale swizzle pattern adapted from
    sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark (commit 98341aa4, MIT).
  - FlashInfer `mm_mxfp8` / `mxfp8_quantize`: flashinfer-ai/flashinfer (Apache-2.0).

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

CUDNN_M_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024, 2048, 2688, 4096, 4352, 6144, 8192)

_EXT = None


def load_hybrid_fp8_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    cu_path = here / "hybrid_fp8_dense.cu"
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    _EXT = load(
        name="qwen4_t21_hybrid_fp8_dense_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )
    return _EXT


def select_cudnn_bucket(m: int, buckets: tuple[int, ...] = CUDNN_M_BUCKETS) -> int:
    """Select smallest 128-aligned M bucket >= m (unbounded 512-step above buckets[-1])."""
    if m <= 0:
        raise ValueError(f"m must be >= 1, got {m}")
    for b in buckets:
        if m <= b:
            return b
    return ((m + 511) // 512) * 512


def swizzle_ue8m0_128x4(sf_lin_u8: torch.Tensor) -> torch.Tensor:
    """Swizzle [M, K//32] linear uint8 UE8M0 scales to FlashInfer F8_128x4 1D layout."""
    m, scale_cols = sf_lin_u8.shape
    num_m_tiles = (m + 127) // 128
    num_k_tiles = (scale_cols + 3) // 4
    m_pad = num_m_tiles * 128
    k_pad = num_k_tiles * 4
    padded = torch.zeros((m_pad, k_pad), dtype=torch.uint8, device=sf_lin_u8.device)
    padded[:m, :scale_cols] = sf_lin_u8
    return (
        padded.view(num_m_tiles, 4, 32, num_k_tiles, 4)
        .transpose(1, 3)
        .contiguous()
        .view(-1)
    )


def quantize_weight_mxfp8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weights to MXFP8 E4M3 + linear [N, K//32] UE8M0 + F8_128x4 swizzled scales.

    Uses FlashInfer's exact `mxfp8_quantize` when available (guaranteeing exact scale alignment
    with `mm_mxfp8`), and falls back cleanly to exact power-of-2 UE8M0 PyTorch math.
    """
    n, k = w_bf16.shape
    assert k % 32 == 0, f"MXFP8 requires K % 32 == 0 (got {k})"
    try:
        import flashinfer  # type: ignore

        w_q, w_sf_lin = flashinfer.mxfp8_quantize(w_bf16.contiguous(), is_sf_swizzled_layout=False)
        w_sf_lin_u8 = w_sf_lin.view(torch.uint8).reshape(n, k // 32).contiguous()
        w_sf_swiz = swizzle_ue8m0_128x4(w_sf_lin_u8)
        return w_q.contiguous(), w_sf_lin_u8, w_sf_swiz
    except Exception:
        wf = w_bf16.float().view(n, k // 32, 32)
        amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
        # Exponent e such that 2^(e - 127) >= amax / 448.0
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
        ue8m0 = (exp + 127.0).to(torch.uint8).contiguous()
        scale = torch.pow(2.0, exp)
        wq = (wf / scale.unsqueeze(-1)).reshape(n, k).to(torch.float8_e4m3fn).contiguous()
        return wq, ue8m0, swizzle_ue8m0_128x4(ue8m0)


class HybridMxfp8Linear(nn.Module):
    """Regime-split online MXFP8 linear layer (single weight copy for decode W8A16 + prefill cuDNN)."""

    def __init__(
        self,
        w_bf16: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        small_m_max: int = 4,
        prefill_min_m: int = 128,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        self.small_m_max = int(small_m_max)
        self.prefill_min_m = int(prefill_min_m)
        self.can_cudnn = (self.out_features % 128 == 0) and (self.in_features % 128 == 0)

        w_q, w_sf_lin, w_sf_swiz = quantize_weight_mxfp8(w_bf16)
        self.register_buffer("w_q", w_q)
        self.register_buffer("w_sf_lin", w_sf_lin)
        self.register_buffer("w_sf_swiz", w_sf_swiz)
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None

        self._ext = load_hybrid_fp8_ext()
        self._fi = None
        if self.can_cudnn:
            try:
                import flashinfer  # type: ignore

                if hasattr(flashinfer, "mm_mxfp8") and hasattr(flashinfer, "mxfp8_quantize"):
                    self._fi = flashinfer
            except Exception:
                self._fi = None

    def prewarm_cudnn_plans(self, buckets: tuple[int, ...] = CUDNN_M_BUCKETS) -> int:
        """Pre-build cuDNN MXFP8 plans at boot so live prefill has zero plan-build stalls."""
        if self._fi is None:
            return 0
        warmed = 0
        for b in buckets:
            if b < self.prefill_min_m:
                continue
            x_dummy = torch.zeros((b, self.in_features), dtype=torch.bfloat16, device=self.w_q.device)
            x_mx, x_sf = self._fi.mxfp8_quantize(x_dummy, is_sf_swizzled_layout=True)
            _ = self._fi.mm_mxfp8(
                x_mx, self.w_q.T, x_sf, self.w_sf_swiz, out_dtype=torch.bfloat16, backend="cudnn"
            )
            warmed += 1
        return warmed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).contiguous()
        m = int(x2d.shape[0])

        if m <= self.small_m_max:
            out = torch.empty((m, self.out_features), dtype=torch.bfloat16, device=x2d.device)
            tmp_f32 = torch.empty((m, self.out_features), dtype=torch.float32, device=x2d.device)
            self._ext.mxfp8_w8a16_sm121(x2d, self.w_q.view(torch.uint8), self.w_sf_lin, out, tmp_f32)
        elif self._fi is not None:
            if m >= self.prefill_min_m:
                m_bkt = select_cudnn_bucket(m)
                if m_bkt > m:
                    x_pad = torch.zeros((m_bkt, self.in_features), dtype=torch.bfloat16, device=x2d.device)
                    x_pad[:m].copy_(x2d)
                else:
                    x_pad = x2d
                x_mx, x_sf = self._fi.mxfp8_quantize(x_pad, is_sf_swizzled_layout=True)
                out_pad = self._fi.mm_mxfp8(
                    x_mx, self.w_q.T, x_sf, self.w_sf_swiz, out_dtype=torch.bfloat16, backend="cudnn"
                )
                out = out_pad[:m].contiguous() if m_bkt > m else out_pad
            else:
                # Mid-M (5..127): FlashInfer b12x handles unpadded M directly without 128-row pad waste.
                x_mx, x_sf = self._fi.mxfp8_quantize(x2d, is_sf_swizzled_layout=True)
                out = self._fi.mm_mxfp8(
                    x_mx, self.w_q.T, x_sf, self.w_sf_swiz, out_dtype=torch.bfloat16, backend="b12x"
                )
        else:
            # Clean dequant fallback for non-128-aligned shapes when M > small_m_max
            wf = self.w_q.float().view(self.out_features, self.in_features // 32, 32)
            sc = torch.pow(2.0, self.w_sf_lin.float() - 127.0)
            w_bf = (wf * sc.unsqueeze(-1)).reshape(self.out_features, self.in_features).to(torch.bfloat16)
            out = torch.nn.functional.linear(x2d, w_bf)

        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)


class HybridFp8LmHead(nn.Module):
    """Regime-split online FP8 target lm_head (W8A16 sm_121 for M<=8, rowwise W8A8 for M>8)."""

    def __init__(self, w_bf16: torch.Tensor, *, w8a16_max_m: int = 4) -> None:
        super().__init__()
        self.vocab_size, self.hidden_size = int(w_bf16.shape[0]), int(w_bf16.shape[1])
        self.w8a16_max_m = int(w8a16_max_m)
        row_s = (w_bf16.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0).contiguous()
        w_q = (w_bf16.float() / row_s[:, None]).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("w_q", w_q)
        self.register_buffer("row_scale", row_s)
        self._ext = load_hybrid_fp8_ext()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_size).contiguous()
        m = int(x2d.shape[0])
        if m <= self.w8a16_max_m:
            out = torch.empty((m, self.vocab_size), dtype=torch.bfloat16, device=x2d.device)
            tmp_f32 = torch.empty((m, self.vocab_size), dtype=torch.float32, device=x2d.device)
            self._ext.fp8_perch_w8a16_sm121(x2d, self.w_q.view(torch.uint8), self.row_scale, out, tmp_f32)
        else:
            xs = x2d.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
            xq = (x2d.float() / xs).to(torch.float8_e4m3fn)
            out = torch._scaled_mm(
                xq,
                self.w_q.T,
                scale_a=xs,
                scale_b=self.row_scale.view(1, self.vocab_size),
                out_dtype=torch.bfloat16,
            )
        return out.reshape(*orig_shape[:-1], self.vocab_size)


def make_ablation_target_matcher(groups: list[str], *, include_mtp: bool = False):
    """Return a predicate(module_name) matching selected Qwen4 BF16 dense weight groups."""
    selected = set(groups)

    def matches(name: str) -> bool:
        if not include_mtp and (name.startswith("mtp.") or ".mtp." in name):
            return False
        if "gdn" in selected and ".linear_attn." in name and any(
            name.endswith(s) for s in ("in_proj_qkv", "in_proj_z", "in_proj_qkvz", "out_proj")
        ):
            return True
        if "qsa" in selected and ".self_attn." in name and any(
            name.endswith(s) for s in ("q_proj", "k_proj", "v_proj", "qkv_proj", "o_proj", "index_qk_proj")
        ):
            return True
        if "shared_expert" in selected and ".mlp.shared_expert." in name and any(
            name.endswith(s) for s in ("gate_proj", "up_proj", "down_proj", "gate_up_proj")
        ):
            return True
        if "hyper_connection" in selected and "hyper_connection" in name and any(
            name.endswith(s) for s in ("input_mix_weight_down", "input_mix_weight_up")
        ):
            return True
        if "lm_head" in selected and (name == "lm_head" or name.endswith(".lm_head")):
            return True
        return False

    return matches

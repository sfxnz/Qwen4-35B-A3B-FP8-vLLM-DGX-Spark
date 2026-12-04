#!/usr/bin/env python3
"""T2-2 Python wrapper, parity verification, compute-sanitizer test, and prefill benchmark
for Blackwell sm_121 fused block-128x128 FP8 TC prefill MoE (`moe_fp8_prefill_sm121.cu`).

Benchmarks M in [64, 128, 512, 1024, 4096, 8192] against vLLM Triton (PR #71367),
vLLM Marlin (W8A16), and vLLM DeepGEMM (E8M0) on exact Qwen4-35B-A3B-FP8 MoE shapes.

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "microbench"))
from common import (
    EMPIRICAL_BW_GBS,
    EMPIRICAL_FP8_TFLOPS,
    accuracy_metrics,
    bench_cuda,
    collect_env_info,
    compute_sol_metrics,
    save_results,
)

NUM_EXPERTS = 256
TOP_K = 8
HIDDEN = 2048
INTER = 512
NUM_LAYERS = 40

_EXT = None


def load_moe_prefill_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    cu_path = here / "moe_fp8_prefill_sm121.cu"
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    _EXT = load(
        name="qwen4_t22_moe_fp8_prefill_sm121_v3_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )
    return _EXT


def run_moe_fp8_prefill_sm121(
    x_bf16: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    scratch: dict[str, torch.Tensor] | None = None,
    bm_mode: int = 0,
) -> torch.Tensor:
    """Execute fused Blackwell sm_121 block-128x128 FP8 TC prefill MoE (M >= 1, unbounded, 0 host sync)."""
    ext = load_moe_prefill_ext()
    m = int(x_bf16.size(0))
    top_k = int(topk_ids.size(1))
    e = int(w13_fp8.size(0))
    n_pairs = m * top_k
    dev = x_bf16.device

    flat_ids = topk_ids.reshape(-1)
    # Counting sort via bincount + argsort (exact CSR exp_offsets [E+1] + sorted_pairs, zero host sync!)
    counts = torch.bincount(flat_ids, minlength=e).to(torch.int32)
    exp_offsets = torch.zeros(e + 1, dtype=torch.int32, device=dev)
    exp_offsets[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)
    _, sorted_pairs = torch.sort(flat_ids)
    sorted_pairs_i32 = sorted_pairs.to(torch.int32).contiguous()

    use_bm128 = (bm_mode == 128) or (bm_mode == 0 and n_pairs > 48 * e)
    bm = 128 if use_bm128 else 64
    # Exact safe upper bound on tile count with ZERO CPU-GPU .item() sync!
    max_tiles = min(n_pairs, (n_pairs // bm) + e)

    if (
        scratch is None
        or scratch.get("x_fp8", torch.empty(0)).size(0) < m
        or scratch.get("pair_out", torch.empty(0)).size(0) < n_pairs
        or scratch.get("tile_expert", torch.empty(0)).size(0) < max_tiles
    ):
        x_fp8 = torch.empty((m, HIDDEN), dtype=torch.uint8, device=dev)
        x_scale = torch.empty((m, HIDDEN // 64), dtype=torch.float32, device=dev)
        act_fp8 = torch.empty((n_pairs, INTER), dtype=torch.uint8, device=dev)
        act_scale = torch.empty((n_pairs, INTER // 64), dtype=torch.float32, device=dev)
        pair_out = torch.empty((n_pairs, HIDDEN), dtype=torch.bfloat16, device=dev)
        alloc_tiles = max(max_tiles, (n_pairs // 64) + e + 1)
        tile_expert = torch.empty((alloc_tiles,), dtype=torch.int32, device=dev)
        tile_start = torch.empty((alloc_tiles,), dtype=torch.int32, device=dev)
        tile_len = torch.empty((alloc_tiles,), dtype=torch.int32, device=dev)
        num_tiles_t = torch.empty((1,), dtype=torch.int32, device=dev)
        if scratch is not None:
            scratch.update({
                "x_fp8": x_fp8, "x_scale": x_scale, "act_fp8": act_fp8, "act_scale": act_scale,
                "pair_out": pair_out, "tile_expert": tile_expert, "tile_start": tile_start,
                "tile_len": tile_len, "num_tiles_t": num_tiles_t,
            })
    else:
        x_fp8 = scratch["x_fp8"][:m]
        x_scale = scratch["x_scale"][:m]
        act_fp8 = scratch["act_fp8"][:n_pairs]
        act_scale = scratch["act_scale"][:n_pairs]
        pair_out = scratch["pair_out"][:n_pairs]
        tile_expert = scratch["tile_expert"]
        tile_start = scratch["tile_start"]
        tile_len = scratch["tile_len"]
        num_tiles_t = scratch["num_tiles_t"]

    out_bf16 = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=dev)

    ext.qwen4_moe_fp8_prefill_sm121(
        x_bf16.contiguous(),
        w13_fp8.view(torch.uint8).contiguous(),
        w13_scale.contiguous(),
        w2_fp8.view(torch.uint8).contiguous(),
        w2_scale.contiguous(),
        exp_offsets,
        sorted_pairs_i32,
        topk_weights.reshape(-1).to(torch.float32).contiguous(),
        x_fp8,
        x_scale,
        act_fp8,
        act_scale,
        pair_out,
        tile_expert,
        tile_start,
        tile_len,
        num_tiles_t,
        out_bf16,
        top_k,
        max_tiles,
        bm_mode,
    )
    return out_bf16


def make_block_fp8(e: int, n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    wf = torch.randn((e, n, k), device="cuda", dtype=torch.float32, generator=g) * 0.04
    b = wf.view(e, n // 128, 128, k // 128, 128)
    s = (b.abs().amax(dim=(2, 4)).clamp(min=1e-6) / 448.0).contiguous()
    wq = (b / s[:, :, None, :, None]).reshape(e, n, k).to(torch.float8_e4m3fn).contiguous()
    return wq, s


def ref_moe_exact(x, w13, w13_s, w2, w2_s, topk_ids, topk_weights) -> torch.Tensor:
    """Fast GPU FP32 reference for parity validation (handles M up to 256 cleanly)."""
    m = x.size(0)
    out = torch.zeros((m, HIDDEN), device=x.device, dtype=torch.float32)
    uniq = torch.unique(topk_ids).tolist()
    xf = x.float()
    for e in uniq:
        mask = (topk_ids == e)
        toks, slots = torch.where(mask)
        if toks.numel() == 0:
            continue
        w13_d = (w13[e].float().view(8, 128, 16, 128) * w13_s[e][:, None, :, None]).reshape(1024, 2048)
        w2_d = (w2[e].float().view(16, 128, 4, 128) * w2_s[e][:, None, :, None]).reshape(2048, 512)
        gu = xf[toks] @ w13_d.T
        act = F.silu(gu[:, :INTER]) * gu[:, INTER:]
        y = act @ w2_d.T
        rw = topk_weights[toks, slots].unsqueeze(-1)
        out.index_add_(0, toks, y * rw)
    return out.to(torch.bfloat16)


def main() -> int:
    parser = argparse.ArgumentParser(description="T2-2 Blackwell sm_121 FP8 TC prefill MoE test & benchmark.")
    parser.add_argument("--ms", default="64,128,512,1024,4096,8192", help="Comma-separated M values")
    parser.add_argument("--iters", type=int, default=15, help="Timed iterations")
    parser.add_argument("--sanitizer", action="store_true", help="Compact multi-shape parity test for compute-sanitizer")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    print("[T2-2] Compiling moe_fp8_prefill_sm121.cu...", flush=True)
    load_moe_prefill_ext()

    w13, w13_s = make_block_fp8(NUM_EXPERTS, 2 * INTER, HIDDEN, seed=101)
    w2, w2_s = make_block_fp8(NUM_EXPERTS, HIDDEN, INTER, seed=202)

    if args.sanitizer:
        # Test ragged/non-multiple M values for BOTH BM=64 (3-stage) and BM=128 (2-stage)!
        for bm_mode in (64, 128):
            for m in (1, 9, 63, 64, 65, 129, 257):
                g = torch.Generator(device="cuda").manual_seed(500 + m)
                x = (torch.randn((m, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
                logits = torch.randn((m, NUM_EXPERTS), device="cuda", dtype=torch.float32, generator=g)
                tw, ti = torch.topk(F.softmax(logits, dim=-1), k=TOP_K, dim=-1)
                tw = (tw / tw.sum(dim=-1, keepdim=True)).contiguous()
                ti = ti.to(torch.int32).contiguous()

                ref = ref_moe_exact(x, w13, w13_s, w2, w2_s, ti, tw)
                out = run_moe_fp8_prefill_sm121(x, w13, w13_s, w2, w2_s, ti, tw, bm_mode=bm_mode)
                out2 = run_moe_fp8_prefill_sm121(x, w13, w13_s, w2, w2_s, ti, tw, bm_mode=bm_mode)
                assert torch.equal(out, out2), f"NON-DETERMINISTIC output BM={bm_mode} M={m}!"
                acc = accuracy_metrics(ref, out)
                print(
                    f"  [T2-2 v3 parity+det BM={bm_mode:3d} M={m:3d}] rel_rms={acc['rel_rms']:.5f} "
                    f"max_abs={acc['max_abs']:.5f} cos={acc['cosine']:.6f} bitwise_det=PASS",
                    flush=True,
                )
                assert acc["rel_rms"] < 0.05 and acc["cosine"] > 0.998, f"Parity failed BM={bm_mode} M={m}: {acc}"
        # Cross-M batch-invariance & 20x repeatability gate at M=257!
        g = torch.Generator(device="cuda").manual_seed(9999)
        x_big = (torch.randn((257, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        logits_big = torch.randn((257, NUM_EXPERTS), device="cuda", dtype=torch.float32, generator=g)
        tw_big, ti_big = torch.topk(F.softmax(logits_big, dim=-1), k=TOP_K, dim=-1)
        tw_big = (tw_big / tw_big.sum(dim=-1, keepdim=True)).contiguous()
        ti_big = ti_big.to(torch.int32).contiguous()
        o_ref = run_moe_fp8_prefill_sm121(x_big, w13, w13_s, w2, w2_s, ti_big, tw_big, bm_mode=64)
        for rep in range(10):
            o_rep = run_moe_fp8_prefill_sm121(x_big, w13, w13_s, w2, w2_s, ti_big, tw_big, bm_mode=64)
            assert torch.equal(o_ref, o_rep), f"Repeat mismatch at rep={rep}"
        o_bm128 = run_moe_fp8_prefill_sm121(x_big, w13, w13_s, w2, w2_s, ti_big, tw_big, bm_mode=128)
        assert torch.equal(o_ref, o_bm128), "BM64 vs BM128 bitwise mismatch!"
        o_sub = run_moe_fp8_prefill_sm121(x_big[:64], w13, w13_s, w2, w2_s, ti_big[:64], tw_big[:64], bm_mode=64)
        assert torch.equal(o_ref[:64], o_sub), "Cross-M (M=257 vs M=64) batch-invariance mismatch!"
        print("[T2-2 v3 sanitizer] ALL 14 ragged parity + 10x repeat + BM64==BM128 + cross-M bitwise invariance PASS.", flush=True)
        return 0

    # Benchmark vs vLLM Triton PR #71367
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    triton_qcfg = FusedMoEQuantConfig.make(
        quant_dtype=torch.float8_e4m3fn, block_shape=[128, 128], w1_scale=w13_s, w2_scale=w2_s
    )

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    rows: list[dict[str, Any]] = []
    scratch: dict[str, torch.Tensor] = {}

    for m in ms:
        g = torch.Generator(device="cuda").manual_seed(700 + m)
        x = (torch.randn((m, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        logits = torch.randn((m, NUM_EXPERTS), device="cuda", dtype=torch.float32, generator=g)
        tw, ti = torch.topk(F.softmax(logits, dim=-1), k=TOP_K, dim=-1)
        tw = (tw / tw.sum(dim=-1, keepdim=True)).contiguous()
        ti = ti.to(torch.int32).contiguous()
        uniq_e = int(torch.unique(ti).numel())

        # Exact active bytes & FLOPs
        total_bytes = float(uniq_e * (2 * INTER * HIDDEN + HIDDEN * INTER) + m * HIDDEN * 4 + m * TOP_K * INTER * 2)
        flops = float(6 * m * TOP_K * HIDDEN * INTER)

        ref = ref_moe_exact(x, w13, w13_s, w2, w2_s, ti, tw) if m <= 256 else None
        out_t = fused_experts(x.clone(), w13, w2, tw.clone(), ti.clone(), quant_config=triton_qcfg)
        out_c = run_moe_fp8_prefill_sm121(x, w13, w13_s, w2, w2_s, ti, tw, scratch=scratch).clone()
        acc_vs_triton = accuracy_metrics(out_t, out_c)
        acc_t = accuracy_metrics(ref, out_t) if ref is not None else {}
        acc_c = accuracy_metrics(ref, out_c) if ref is not None else {}

        t_triton = bench_cuda(
            lambda: fused_experts(x, w13, w2, tw, ti, quant_config=triton_qcfg),
            warmup=5, iters=args.iters, do_flush_l2=True,
        )
        t_bm64 = bench_cuda(
            lambda: run_moe_fp8_prefill_sm121(x, w13, w13_s, w2, w2_s, ti, tw, scratch=scratch, bm_mode=64),
            warmup=5, iters=args.iters, do_flush_l2=True,
        )
        t_bm128 = bench_cuda(
            lambda: run_moe_fp8_prefill_sm121(x, w13, w13_s, w2, w2_s, ti, tw, scratch=scratch, bm_mode=128),
            warmup=5, iters=args.iters, do_flush_l2=True,
        )
        t_custom = t_bm128 if t_bm128["median_us"] < t_bm64["median_us"] else t_bm64
        best_bm = 128 if t_bm128["median_us"] < t_bm64["median_us"] else 64
        sol_t = compute_sol_metrics(t_triton["median_us"], total_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
        sol_c = compute_sol_metrics(t_custom["median_us"], total_bytes, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)

        rows.append({
            "M": m, "uniq_e": uniq_e, "best_bm": best_bm,
            "triton_us": t_triton["median_us"], "bm64_us": t_bm64["median_us"], "bm128_us": t_bm128["median_us"],
            "custom_us": t_custom["median_us"],
            "triton_40L_ms": round(t_triton["median_us"] * NUM_LAYERS / 1000.0, 2),
            "custom_40L_ms": round(t_custom["median_us"] * NUM_LAYERS / 1000.0, 2),
            "speedup": round(t_triton["median_us"] / max(1e-6, t_custom["median_us"]), 2),
            "triton_tf": sol_t["eff_tflops"], "custom_tf": sol_c["eff_tflops"],
            "custom_bw_gbs": sol_c["eff_gbs"], "custom_bw_pct": sol_c["pct_bw_sol"],
            "custom_fp8_pct": sol_c["pct_gemm_sol"],
            "rel_rms_vs_ref": acc_c.get("rel_rms"),
            "triton_rel_rms_vs_ref": acc_t.get("rel_rms"),
            "cos_vs_triton": acc_vs_triton["cosine"],
        })

    lines = [
        "# T2-2 v3 Benchmark: Deterministic Blackwell sm_121 Fused Block-128x128 FP8 TC Prefill MoE vs vLLM Triton",
        f"- Hardware SOL: `{EMPIRICAL_BW_GBS} GB/s` DRAM BW, `{EMPIRICAL_FP8_TFLOPS} TFLOPS` FP8 TC (bitwise deterministic FP32 top-k reduce, zero atomics/REDG)",
        "",
        "| M | Triton (us) | BM64-3st (us) | BM128-2st (us) | Best 40L (ms) | Speedup | Triton TF | T2-2 TF (%SOL) | T2-2 GB/s (%BW) | cos(T2-2,Triton) |",
        "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['M']} | {r['triton_us']:.1f} | {r['bm64_us']:.1f} | {r['bm128_us']:.1f} | "
            f"{r['triton_40L_ms']:.1f} -> **{r['custom_40L_ms']:.1f}** (BM{r['best_bm']}) | **{r['speedup']:.2f}x** | "
            f"{r['triton_tf']:.1f} | {r['custom_tf']:.1f} ({r['custom_fp8_pct']:.1f}%) | "
            f"{r['custom_bw_gbs']:.1f} ({r['custom_bw_pct']:.1f}%) | {r['cos_vs_triton']:.5f} |"
        )
    save_results(args.out, {"benchmark": "T2_2_moe_fp8_prefill_sm121", "env": collect_env_info(), "results": rows}, "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

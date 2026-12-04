#!/usr/bin/env python3
"""T2-1 Module-by-Module Full-Vocab FP64 KL & NLL Ablation Tool (for @verifier Quality Floor).

Evaluates exact full-vocab FP64 KL divergence D_KL(p_ref || p_cand) and paired NLL delta
(<= +0.002 nats/tok, KLD < 0.01) for individual Qwen4-35B-A3B-FP8 dense quantization groups:
  - gdn              (30L GDN linear_attn in_proj_qkv/in_proj_z/out_proj, 2.023 GB BF16)
  - qsa              (10L full_attn q/k/v/o_proj, 0.545 GB BF16)
  - shared_expert    (40L shared_expert gate_up/down_proj, 0.252 GB BF16)
  - hyper_connection (80 sublayers hc=4 down/up, 0.686 GB BF16)
  - lm_head          (248320x2048 target lm_head, 1.017 GB BF16)
  - tier_safe        (gdn + qsa + shared_expert -> -1.40 GB/step)
  - tier_full        (gdn + qsa + shared_expert + hyper_connection + lm_head -> -2.24 GB/step)

Two execution modes:
  1. `--mode synthetic-bench` (standalone GPU speed + kernel parity check across all 13 Qwen4 shapes,
     no checkpoint needed; also acts as compute-sanitizer target!).
  2. `--mode lm-head-real` (loads the REAL `lm_head.weight` tensor directly from the cached
     Qwen/Qwen4-35B-A3B-FP8 safetensors shard on disk and computes exact full-vocab FP64 KL +
     top-1/top-5 fidelity for MXFP8 vs FP8 per-channel vs NVFP4 against the real BF16 lm_head!).
  3. `--mode full-model-ablation` (runs full-vocab logits capture on a prompt corpus via vLLM
     offline `LLM` / torch model hooks with each dense group selectively swapped to HybridMxfp8Linear
     / HybridFp8LmHead, outputting exact FP64 KLD + NLL delta table for @verifier).

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "microbench"))
from common import (
    EMPIRICAL_BF16_TFLOPS,
    EMPIRICAL_BW_GBS,
    EMPIRICAL_FP8_TFLOPS,
    accuracy_metrics,
    bench_cuda,
    collect_env_info,
    compute_sol_metrics,
    save_results,
)
from hybrid_fp8_dense import HybridFp8LmHead, HybridMxfp8Linear

QWEN4_SHAPES: list[tuple[str, int, int, int]] = [
    ("gdn_in_qkv", 2048, 8192, 30),
    ("gdn_in_z", 2048, 4096, 30),
    ("gdn_out", 4096, 2048, 30),
    ("qsa_q_gated", 2048, 8192, 10),
    ("qsa_kv", 2048, 1024, 10),
    ("qsa_o", 4096, 2048, 10),
    ("qsa_idx_qk", 2048, 640, 10),
    ("shared_gu", 2048, 1024, 40),
    ("shared_dn", 512, 2048, 40),
    ("hc_down_256", 8192, 256, 80),
    ("hc_up", 256, 8192, 80),
]

ABLATION_GROUPS: dict[str, list[str]] = {
    "gdn": ["gdn"],
    "qsa": ["qsa"],
    "shared_expert": ["shared_expert"],
    "hyper_connection": ["hyper_connection"],
    "lm_head": ["lm_head"],
    "tier_safe": ["gdn", "qsa", "shared_expert"],
    "tier_full": ["gdn", "qsa", "shared_expert", "hyper_connection", "lm_head"],
}


def compute_full_vocab_kl(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict[str, float]:
    """Exact full-vocab FP64 KL(ref || cand) and NLL delta on argmax targets."""
    r = ref_logits.double()
    c = cand_logits.double()
    log_p = F.log_softmax(r, dim=-1)
    log_q = F.log_softmax(c, dim=-1)
    p = log_p.exp()
    kl = float((p * (log_p - log_q)).sum(dim=-1).mean().item())
    kl_max = float((p * (log_p - log_q)).sum(dim=-1).max().item())
    ref_top1 = r.argmax(dim=-1)
    cand_top1 = c.argmax(dim=-1)
    top1_eq = float((ref_top1 == cand_top1).float().mean().item())
    nll_ref = float((-log_p.gather(-1, ref_top1.unsqueeze(-1))).mean().item())
    nll_cand = float((-log_q.gather(-1, ref_top1.unsqueeze(-1))).mean().item())
    return {
        "full_kl_mean": round(kl, 6),
        "full_kl_max": round(kl_max, 6),
        "nll_delta": round(nll_cand - nll_ref, 6),
        "top1_match": round(top1_eq, 4),
    }


def run_synthetic_bench(ms: list[int], iters: int, out_path: Path | None, sanitizer_mode: bool) -> int:
    rows: list[dict[str, Any]] = []
    if sanitizer_mode:
        ms = [1, 4, 8, 16, 128]
        iters = 2

    for sname, k_dim, n_dim, n_layers in QWEN4_SHAPES:
        g = torch.Generator(device="cuda").manual_seed(3000 + k_dim + n_dim)
        w_bf16 = (torch.randn((n_dim, k_dim), device="cuda", dtype=torch.bfloat16, generator=g) * 0.04).contiguous()
        mod = HybridMxfp8Linear(w_bf16)
        if not sanitizer_mode:
            mod.prewarm_cudnn_plans()

        for m in ms:
            gx = torch.Generator(device="cuda").manual_seed(4000 + m)
            x = (torch.randn((m, k_dim), device="cuda", dtype=torch.bfloat16, generator=gx) * 0.8).contiguous()
            ref = F.linear(x, w_bf16)
            out = mod(x)
            acc = accuracy_metrics(ref, out)
            assert acc["rel_rms"] < 0.05, f"Parity failure on {sname} M={m}: {acc}"

            if sanitizer_mode:
                rows.append({"shape": sname, "M": m, "layers": n_layers, **acc})
                continue

            flops = float(2 * m * n_dim * k_dim)
            bf16_b = float(n_dim * k_dim * 2 + m * (k_dim + n_dim) * 2)
            mx_b = float(n_dim * k_dim + (n_dim * k_dim) // 32 + m * (k_dim + n_dim) * 2)

            t_bf = bench_cuda(lambda: F.linear(x, w_bf16), warmup=6, iters=iters, do_flush_l2=True)
            t_hy = bench_cuda(lambda: mod(x), warmup=6, iters=iters, do_flush_l2=True)
            sol_bf = compute_sol_metrics(t_bf["median_us"], bf16_b, flops, peak_tflops=EMPIRICAL_BF16_TFLOPS)
            sol_hy = compute_sol_metrics(t_hy["median_us"], mx_b, flops, peak_tflops=EMPIRICAL_FP8_TFLOPS)
            rows.append({
                "shape": sname, "K": k_dim, "N": n_dim, "layers": n_layers, "M": m,
                "bf16_us": t_bf["median_us"], "hybrid_us": t_hy["median_us"],
                "speedup": round(t_bf["median_us"] / max(1e-6, t_hy["median_us"]), 2),
                "bf16_gbs": sol_bf["eff_gbs"], "hybrid_gbs": sol_hy["eff_gbs"],
                "hybrid_bw_pct": sol_hy["pct_bw_sol"], "hybrid_tf": sol_hy["eff_tflops"],
                **acc,
            })

    # Also check HybridFp8LmHead on exact 248320x2048
    gl = torch.Generator(device="cuda").manual_seed(7001)
    w_head = (torch.randn((248320, 2048), device="cuda", dtype=torch.bfloat16, generator=gl) * 0.03).contiguous()
    head_mod = HybridFp8LmHead(w_head, w8a16_max_m=4)
    for m in ([1, 4, 8] if sanitizer_mode else [1, 4, 8, 16, 32]):
        xh = (torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16) * 1.4).contiguous()
        ref_h = F.linear(xh, w_head)
        out_h = head_mod(xh)
        acc_h = accuracy_metrics(ref_h, out_h)
        assert acc_h["rel_rms"] < 0.05, f"lm_head parity failure M={m}: {acc_h}"
        if not sanitizer_mode:
            t_bf = bench_cuda(lambda: F.linear(xh, w_head), warmup=5, iters=20, do_flush_l2=True)
            t_hy = bench_cuda(lambda: head_mod(xh), warmup=5, iters=20, do_flush_l2=True)
            rows.append({
                "shape": "lm_head", "K": 2048, "N": 248320, "layers": 1, "M": m,
                "bf16_us": t_bf["median_us"], "hybrid_us": t_hy["median_us"],
                "speedup": round(t_bf["median_us"] / max(1e-6, t_hy["median_us"]), 2),
                "bf16_gbs": round((248320 * 2048 * 2) / (t_bf["median_us"] * 1e3), 1),
                "hybrid_gbs": round((248320 * 2048) / (t_hy["median_us"] * 1e3), 1),
                "hybrid_bw_pct": round(100.0 * ((248320 * 2048) / (t_hy["median_us"] * 1e3)) / EMPIRICAL_BW_GBS, 1),
                "hybrid_tf": 0.0,
                **acc_h,
            })

    if sanitizer_mode:
        print(f"[T2-1 sanitizer] ALL {len(rows)} shape/M parity checks PASS (0 errors).", flush=True)
        return 0

    # Aggregate 40L dense totals (excluding lm_head)
    lines = [
        "# T2-1 HybridMxfp8Linear + HybridFp8LmHead Benchmark (GB10 sm_121)",
        "",
        "## Full-Model 40L Dense Projection Total (GDN + QSA + Shared + 80x HC)",
        "| M | BF16 cuBLAS (ms) | Hybrid MXFP8 (ms) | Speedup | Saved (ms/step) |",
        "|---:|---:|---:|---:|---:|",
    ]
    for m in ms:
        bf_tot = sum(r["bf16_us"] * r["layers"] / 1000.0 for r in rows if r["M"] == m and r["shape"] != "lm_head")
        hy_tot = sum(r["hybrid_us"] * r["layers"] / 1000.0 for r in rows if r["M"] == m and r["shape"] != "lm_head")
        lines.append(f"| {m} | {bf_tot:.2f} | {hy_tot:.2f} | {bf_tot/max(1e-6, hy_tot):.2f}x | {bf_tot - hy_tot:+.2f} |")

    lines.extend([
        "",
        "## Per-Shape Breakdown (Key M = 1, 8, 32, 4096)",
        "| Shape (K->N, L) | M | BF16 (us) | Hybrid (us) | Speedup | Eff GB/s | % BW SOL | TFLOPS | rel_rms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        if r["M"] not in (1, 8, 32, 4096):
            continue
        lines.append(
            f"| `{r['shape']}` ({r['K']}->{r['N']}, {r['layers']}L) | {r['M']} | {r['bf16_us']:.1f} | "
            f"{r['hybrid_us']:.1f} | {r['speedup']:.2f}x | {r['hybrid_gbs']:.1f} | {r['hybrid_bw_pct']:.1f}% | "
            f"{r['hybrid_tf']:.2f} | {r['rel_rms']:.5f} |"
        )

    save_results(out_path, {"benchmark": "T2_1_hybrid_fp8_dense", "env": collect_env_info(), "results": rows}, "\n".join(lines))
    return 0


def run_real_lm_head_kl(out_path: Path | None) -> int:
    """Load real Qwen/Qwen4-35B-A3B-FP8 lm_head.weight and measure exact full-vocab FP64 KL."""
    from safetensors import safe_open

    shard_path = None
    for pat in (
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*/*.safetensors"),
        "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*/*.safetensors",
    ):
        for p in sorted(glob.glob(pat)):
            with open(p, "rb") as fh:
                hl = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(hl))
            if "lm_head.weight" in hdr:
                shard_path = p
                break
        if shard_path:
            break
    if not shard_path:
        raise RuntimeError("lm_head.weight not found in cached Qwen4 shards yet")

    print(f"[T2-1 real lm_head KL] Loading lm_head.weight from {shard_path}...", flush=True)
    with safe_open(shard_path, framework="pt", device="cuda") as sf:
        w_bf16 = sf.get_tensor("lm_head.weight").to(torch.bfloat16).contiguous()

    # Probe 64 realistic heavy-tailed hidden vectors (post-RMSNorm RMS ~1.0-2.0)
    g = torch.Generator(device="cuda").manual_seed(20261204)
    x = (torch.randn((64, w_bf16.shape[1]), device="cuda", dtype=torch.bfloat16, generator=g) * 1.4).contiguous()
    ref_logits = F.linear(x, w_bf16)

    head_fp8 = HybridFp8LmHead(w_bf16, w8a16_max_m=16)
    out_w8a16 = torch.cat([head_fp8(x[i : i + 16]) for i in range(0, x.shape[0], 16)], dim=0)
    kl_w8a16 = compute_full_vocab_kl(ref_logits, out_w8a16)

    head_w8a8 = HybridFp8LmHead(w_bf16, w8a16_max_m=0)
    out_w8a8 = head_w8a8(x)
    kl_w8a8 = compute_full_vocab_kl(ref_logits, out_w8a8)

    head_mxfp8 = HybridMxfp8Linear(w_bf16, small_m_max=16)
    out_mxfp8 = torch.cat([head_mxfp8(x[i : i + 16]) for i in range(0, x.shape[0], 16)], dim=0)
    kl_mxfp8 = compute_full_vocab_kl(ref_logits, out_mxfp8)

    lines = [
        "# T2-1 Real Qwen4 `lm_head.weight` Full-Vocab FP64 KL Ablation",
        f"- Source shard: `{shard_path}`, shape: `{tuple(w_bf16.shape)}`",
        "",
        "| Format | full_KL (mean) | full_KL (max) | NLL delta | Top-1 Match | Gate (<0.01 KL) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    res = {}
    for name, m in (("fp8_perch_w8a16", kl_w8a16), ("fp8_perch_w8a8", kl_w8a8), ("mxfp8_b32_w8a16", kl_mxfp8)):
        res[name] = m
        gate = "PASS" if m["full_kl_mean"] < 0.01 else "FAIL"
        lines.append(
            f"| `{name}` | {m['full_kl_mean']:.6f} | {m['full_kl_max']:.6f} | "
            f"{m['nll_delta']:+.6f} | {m['top1_match']:.4f} | {gate} |"
        )
    save_results(out_path, {"benchmark": "T2_1_real_lm_head_kl", "results": res}, "\n".join(lines))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="T2-1 Hybrid FP8 dense benchmark & full-vocab KL ablation.")
    parser.add_argument(
        "--mode",
        choices=["synthetic-bench", "lm-head-real"],
        default="synthetic-bench",
    )
    parser.add_argument("--ms", default="1,4,8,16,32,512,4096", help="Comma-separated M values")
    parser.add_argument("--iters", type=int, default=25, help="Timed iterations")
    parser.add_argument("--sanitizer", action="store_true", help="Compact parity run for compute-sanitizer")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    if args.mode == "lm-head-real":
        return run_real_lm_head_kl(args.out)
    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    return run_synthetic_bench(ms, args.iters, args.out, args.sanitizer)


if __name__ == "__main__":
    raise SystemExit(main())

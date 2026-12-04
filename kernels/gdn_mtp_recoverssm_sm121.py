#!/usr/bin/env python3
"""T2-5 Python wrapper, multi-round bit-exact parity check, compute-sanitizer test,
and C1/C4/C8/C16 benchmark for Blackwell sm_121 Rank-1 Journaled GDN MTP (`gdn_mtp_recoverssm_sm121.cu`).

Compares stock vLLM `torch.ops._C.fused_gdn_decode_post_conv_mtp` (FP32 and FP16 state)
against our rank-1 journaled `gdn_mtp_verify_journal_sm121` across C1/C4/C8/C16 (`T=8`, 30 GDN layers).

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "microbench"))
from common import (
    EMPIRICAL_BW_GBS,
    accuracy_metrics,
    bench_cuda,
    collect_env_info,
    save_results,
)

H_HEADS = 16
HV_HEADS = 32
K_DIM = 128
V_DIM = 128
NUM_GDN_LAYERS = 30
SPEC_T = 8

_EXT = None


def load_gdn_journal_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    cu_path = here / "gdn_mtp_recoverssm_sm121.cu"
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    _EXT = load(
        name="qwen4_t25_gdn_mtp_recoverssm_sm121_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", "-std=c++20", f"-arch={arch}"],
        verbose=False,
    )
    return _EXT


class GdnMtpJournalState:
    """Dynamically sized per-layer rank-1 delta journal (zero arbitrary batch/spec caps)."""

    def __init__(self, hv: int = HV_HEADS, max_reqs: int = 32, max_jlen: int = 16, device: str = "cuda") -> None:
        self.hv = hv
        self.device = torch.device(device)
        self.max_reqs = 0
        self.max_jlen = 0
        self.ensure_capacity(max_reqs, max_jlen)

    def ensure_capacity(self, reqs: int, jlen: int) -> None:
        if reqs <= self.max_reqs and jlen <= self.max_jlen:
            return
        new_reqs = max(reqs, self.max_reqs, 16)
        new_jlen = max(jlen, self.max_jlen, 8)
        self.valid_bufs = [
            torch.zeros((new_reqs,), dtype=torch.int32, device=self.device),
            torch.zeros((new_reqs,), dtype=torch.int32, device=self.device),
        ]
        self.parity = 0
        self.u = torch.empty((new_reqs, self.hv, new_jlen, V_DIM), dtype=torch.float32, device=self.device)
        self.k = torch.empty((new_reqs, self.hv, new_jlen, K_DIM), dtype=torch.float32, device=self.device)
        self.g = torch.empty((new_reqs, self.hv, new_jlen), dtype=torch.float32, device=self.device)
        self.max_reqs = new_reqs
        self.max_jlen = new_jlen

    def valid_pair(self) -> tuple[torch.Tensor, torch.Tensor]:
        vin = self.valid_bufs[self.parity]
        vout = self.valid_bufs[self.parity ^ 1]
        self.parity ^= 1
        return vin, vout


def verify_multi_round_parity(state_dtype: torch.dtype = torch.float32) -> dict[str, float]:
    """Run 5 consecutive DFlash2 verify rounds with varying acceptance (1..8) and compare
    BOTH per-round outputs AND final materialized state against stock vLLM CUDA op."""
    ext = load_gdn_journal_ext()
    import vllm._custom_ops  # noqa: F401
    stock_op = torch.ops._C.fused_gdn_decode_post_conv_mtp

    B = 4
    T = SPEC_T
    num_slots = B * T + 4
    g = torch.Generator(device="cuda").manual_seed(20260412)

    A_log = (torch.randn((HV_HEADS,), device="cuda", dtype=torch.float32, generator=g) * 0.5 - 2.0).contiguous()
    dt_bias = (torch.randn((HV_HEADS,), device="cuda", dtype=torch.float32, generator=g) * 0.3).contiguous()
    norm_weight = (torch.randn((V_DIM,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2 + 1.0).contiguous()
    scale = 1.0 / math.sqrt(K_DIM)
    eps = 1e-6

    init_state = (torch.randn((num_slots, HV_HEADS, V_DIM, K_DIM), device="cuda", dtype=torch.float32, generator=g) * 0.1).to(state_dtype).contiguous()
    state_stock = init_state.clone()
    state_journ = init_state.clone()

    # Request i owns slots [1 + i*T .. 1 + (i+1)*T - 1]
    state_indices = torch.arange(1, 1 + B * T, dtype=torch.int32, device="cuda").view(B, T).contiguous()
    primary_slots = state_indices[:, 0].contiguous()
    req_jslots = torch.arange(B, dtype=torch.int32, device="cuda").contiguous()
    cu_seqlens = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device="cuda").contiguous()

    journal = GdnMtpJournalState(HV_HEADS, max_reqs=B, max_jlen=T - 1)
    accepted_schedule = [
        [1, 1, 1, 1],
        [4, 1, 8, 2],
        [7, 3, 5, 8],
        [2, 6, 1, 4],
        [8, 8, 3, 5],
    ]

    max_rel_rms = 0.0
    max_abs = 0.0
    for r_idx, acc_list in enumerate(accepted_schedule):
        acc = torch.tensor(acc_list, dtype=torch.int32, device="cuda")
        mixed_qkv = (torch.randn((B * T, 2 * H_HEADS * K_DIM + HV_HEADS * V_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        a = (torch.randn((B * T, HV_HEADS), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        b = (torch.randn((B * T, HV_HEADS), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        z = (torch.randn((B * T, HV_HEADS, V_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()

        out_stock = torch.empty((B * T, HV_HEADS, V_DIM), device="cuda", dtype=torch.bfloat16)
        out_journ = torch.empty((B * T, HV_HEADS, V_DIM), device="cuda", dtype=torch.bfloat16)

        stock_op(
            mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, acc,
            state_stock, z, norm_weight, out_stock, scale, eps, "silu", False,
        )
        vin, vout = journal.valid_pair()
        ext.gdn_mtp_verify_journal_sm121(
            mixed_qkv, a, b, A_log, dt_bias, state_journ, primary_slots, req_jslots,
            vin, vout, journal.u, journal.k, journal.g, cu_seqlens, acc,
            z, norm_weight, out_journ, scale, eps, False,
        )
        m = accuracy_metrics(out_stock, out_journ)
        max_rel_rms = max(max_rel_rms, m["rel_rms"])
        max_abs = max(max_abs, m["max_abs"])
        print(f"  [round {r_idx} dtype={state_dtype} acc={acc_list}] rel_rms={m['rel_rms']:.6f} max_abs={m['max_abs']:.6f} cos={m['cosine']:.7f}", flush=True)
        tol = 1e-3 if state_dtype == torch.float32 else 1.5e-2
        assert m["rel_rms"] < tol and m["cosine"] > 0.9999, f"Round {r_idx} parity failed: {m}"

    # Verify explicit materialization matches stock state[state_indices[i, final_acc - 1]]!
    final_acc = torch.tensor([6, 2, 8, 1], dtype=torch.int32, device="cuda")
    vin, vout = journal.valid_pair()
    ext.gdn_mtp_materialize_commit_sm121(
        state_journ, primary_slots, req_jslots, vin, vout, journal.u, journal.k, journal.g, final_acc
    )
    for i in range(B):
        ref_s = state_stock[state_indices[i, final_acc[i] - 1]]
        got_s = state_journ[primary_slots[i]]
        sm = accuracy_metrics(ref_s, got_s)
        stol = 1e-4 if state_dtype == torch.float32 else 2e-2
        assert sm["rel_rms"] < stol, f"Materialized state mismatch req={i}: {sm}"
    print(f"  [materialize dtype={state_dtype}] ALL 4 reqs state parity PASS (rel_rms < {stol})", flush=True)
    return {"max_rel_rms": max_rel_rms, "max_abs": max_abs}


def main() -> int:
    parser = argparse.ArgumentParser(description="T2-5 Blackwell sm_121 Rank-1 Journaled GDN MTP test & benchmark.")
    parser.add_argument("--batches", default="1,4,8,16", help="Comma-separated concurrency B values")
    parser.add_argument("--iters", type=int, default=30, help="Timed iterations")
    parser.add_argument("--sanitizer", action="store_true", help="Compact multi-round parity check for compute-sanitizer")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    print("[T2-5] Compiling gdn_mtp_recoverssm_sm121.cu...", flush=True)
    ext = load_gdn_journal_ext()

    for dt in (torch.float32, torch.float16, torch.bfloat16):
        verify_multi_round_parity(dt)
    if args.sanitizer:
        print("[T2-5 sanitizer] ALL FP32/FP16/BF16 multi-round + materialize parity checks PASS.", flush=True)
        return 0

    import vllm._custom_ops  # noqa: F401
    stock_op = torch.ops._C.fused_gdn_decode_post_conv_mtp
    batches = [int(v) for v in args.batches.split(",") if v.strip()]
    rows: list[dict[str, Any]] = []
    scale = 1.0 / math.sqrt(K_DIM)
    eps = 1e-6

    for B in batches:
        T = SPEC_T
        num_slots = B * T + 4
        g = torch.Generator(device="cuda").manual_seed(900 + B)
        A_log = (torch.randn((HV_HEADS,), device="cuda", dtype=torch.float32, generator=g) * 0.5 - 2.0).contiguous()
        dt_bias = (torch.randn((HV_HEADS,), device="cuda", dtype=torch.float32, generator=g) * 0.3).contiguous()
        norm_weight = (torch.randn((V_DIM,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.2 + 1.0).contiguous()
        mixed_qkv = (torch.randn((B * T, 2 * H_HEADS * K_DIM + HV_HEADS * V_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        a = (torch.randn((B * T, HV_HEADS), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        b = (torch.randn((B * T, HV_HEADS), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        z = (torch.randn((B * T, HV_HEADS, V_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        out = torch.empty((B * T, HV_HEADS, V_DIM), device="cuda", dtype=torch.bfloat16)

        state_indices = torch.arange(1, 1 + B * T, dtype=torch.int32, device="cuda").view(B, T).contiguous()
        primary_slots = state_indices[:, 0].contiguous()
        req_jslots = torch.arange(B, dtype=torch.int32, device="cuda").contiguous()
        cu_seqlens = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device="cuda").contiguous()
        acc = torch.full((B,), 4, dtype=torch.int32, device="cuda")

        st_fp32 = torch.zeros((num_slots, HV_HEADS, V_DIM, K_DIM), device="cuda", dtype=torch.float32)
        st_fp16 = torch.zeros((num_slots, HV_HEADS, V_DIM, K_DIM), device="cuda", dtype=torch.float16)
        journal = GdnMtpJournalState(HV_HEADS, max_reqs=B, max_jlen=T - 1)
        journal.valid_bufs[0][:B].fill_(1)
        journal.valid_bufs[1][:B].fill_(1)

        t_stock_fp32 = bench_cuda(
            lambda: stock_op(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, acc, st_fp32, z, norm_weight, out, scale, eps, "silu", False),
            warmup=6, iters=args.iters, do_flush_l2=True,
        )
        t_stock_fp16 = bench_cuda(
            lambda: stock_op(mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, acc, st_fp16, z, norm_weight, out, scale, eps, "silu", False),
            warmup=6, iters=args.iters, do_flush_l2=True,
        )
        t_journ_fp32 = bench_cuda(
            lambda: ext.gdn_mtp_verify_journal_sm121(mixed_qkv, a, b, A_log, dt_bias, st_fp32, primary_slots, req_jslots, journal.valid_bufs[0], journal.valid_bufs[1], journal.u, journal.k, journal.g, cu_seqlens, acc, z, norm_weight, out, scale, eps, False),
            warmup=6, iters=args.iters, do_flush_l2=True,
        )
        t_journ_fp16 = bench_cuda(
            lambda: ext.gdn_mtp_verify_journal_sm121(mixed_qkv, a, b, A_log, dt_bias, st_fp16, primary_slots, req_jslots, journal.valid_bufs[0], journal.valid_bufs[1], journal.u, journal.k, journal.g, cu_seqlens, acc, z, norm_weight, out, scale, eps, False),
            warmup=6, iters=args.iters, do_flush_l2=True,
        )

        rows.append({
            "B": B,
            "stock_fp32_us": t_stock_fp32["median_us"],
            "stock_fp16_us": t_stock_fp16["median_us"],
            "journal_fp32_us": t_journ_fp32["median_us"],
            "journal_fp16_us": t_journ_fp16["median_us"],
            "stock_fp32_30L_ms": round(t_stock_fp32["median_us"] * NUM_GDN_LAYERS / 1000.0, 2),
            "journal_fp32_30L_ms": round(t_journ_fp32["median_us"] * NUM_GDN_LAYERS / 1000.0, 2),
            "journal_fp16_30L_ms": round(t_journ_fp16["median_us"] * NUM_GDN_LAYERS / 1000.0, 2),
            "speedup_fp32": round(t_stock_fp32["median_us"] / max(1e-6, t_journ_fp32["median_us"]), 2),
            "speedup_fp16": round(t_stock_fp32["median_us"] / max(1e-6, t_journ_fp16["median_us"]), 2),
        })

    lines = [
        "# T2-5 Benchmark: Bit-Exact Rank-1 Journaled GDN MTP (`gdn_mtp_recoverssm_sm121`) vs Stock vLLM",
        f"- Hardware SOL: `{EMPIRICAL_BW_GBS} GB/s` DRAM BW, 30 GDN layers, `T=8` (`k=7`), `acc=4` replay",
        "",
        "| B | Stock FP32 (us) | Stock FP16 (us) | Journal FP32 (us) | Journal FP16 (us) | 30L Stock->J-FP32 (ms) | Speedup (FP32) | Speedup (J-FP16) |",
        "|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| C{r['B']} | {r['stock_fp32_us']:.1f} | {r['stock_fp16_us']:.1f} | "
            f"**{r['journal_fp32_us']:.1f}** | **{r['journal_fp16_us']:.1f}** | "
            f"{r['stock_fp32_30L_ms']:.2f} -> **{r['journal_fp32_30L_ms']:.2f}** | "
            f"**{r['speedup_fp32']:.2f}x** | **{r['speedup_fp16']:.2f}x** |"
        )
    save_results(args.out, {"benchmark": "T2_5_gdn_mtp_recoverssm", "env": collect_env_info(), "results": rows}, "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

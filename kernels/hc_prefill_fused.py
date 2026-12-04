#!/usr/bin/env python3
"""T2-6 Python wrapper, parity check, compute-sanitizer test, and prefill benchmark
for Blackwell sm_121 2-Kernel Fused Prefill Hyper-Connection (`hc_prefill_fused.cu`).

Benchmarks M in [256, 512, 1024, 2048, 4096, 8192] against:
  1. Stock vLLM on sm_121 (`hc_combine_norm` + `down_proj` + `hc_silu` + `up_proj` + `hc_gate_mix`).
  2. vLLM with `hc_up_gate_mix_triton` enabled on sm_121 (1-line upstream sm90->sm120 guard fix).
  3. Our 2-kernel fused Blackwell sm_121 TC pipeline (`hc_prefill_fused_sm121`, zero `xn` & `gate` DRAM!).

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "microbench"))
from common import (
    EMPIRICAL_BW_GBS,
    accuracy_metrics,
    bench_cuda,
    collect_env_info,
    save_results,
)

HC = 4
H_DIM = 2048
D_DIM = HC * H_DIM
RANK = 256
NUM_SUBLAYERS = 80
EPS = 1e-6

_EXT = None


def load_hc_prefill_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    cu_path = here / "hc_prefill_fused.cu"
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    _EXT = load(
        name="qwen4_t26_hc_prefill_fused_sm121_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", "-std=c++20", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )
    return _EXT


def run_hc_prefill_fused_sm121(
    res_in: torch.Tensor,
    block_out: torch.Tensor,
    norm_w: torch.Tensor,
    w_down_inj: torch.Tensor,
    w_up: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    prev_inj: torch.Tensor | None = None,
    has_next_inj: bool = True,
    eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run fused 2-kernel prefill combine_and_mix -> (res_out, block_input, next_inj)."""
    ext = load_hc_prefill_ext()
    m = int(res_in.size(0))
    dev = res_in.device
    res_out = torch.empty_like(res_in)
    rrms_buf = torch.empty((m, HC), dtype=torch.float32, device=dev)
    lowrank_buf = torch.empty((m, RANK), dtype=torch.bfloat16, device=dev)
    next_inj_out = torch.empty((m, HC), dtype=torch.bfloat16, device=dev) if has_next_inj else None
    block_input_out = torch.empty((m, H_DIM), dtype=torch.bfloat16, device=dev)

    ext.qwen4_hc_prefill_fused_sm121(
        res_in.contiguous(),
        block_out.contiguous(),
        shared_out.contiguous() if shared_out is not None else None,
        shared_gate.reshape(-1).contiguous() if shared_gate is not None else None,
        prev_inj.contiguous() if prev_inj is not None else None,
        norm_w.contiguous(),
        w_down_inj.contiguous(),
        w_up.contiguous(),
        res_out,
        rrms_buf,
        lowrank_buf,
        next_inj_out,
        block_input_out,
        eps,
    )
    return res_out, block_input_out, next_inj_out


def ref_stock_combine_and_mix(
    res_in: torch.Tensor,
    block_out: torch.Tensor,
    norm_w: torch.Tensor,
    w_down_inj: torch.Tensor,
    w_up: torch.Tensor,
    *,
    shared_out: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    prev_inj: torch.Tensor | None = None,
    use_up_gate_triton: bool = False,
    eps: float = EPS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        GatedSharedMoEOutput,
        hc_combine_norm,
        hc_gate_mix,
        hc_silu,
    )

    blk = (
        GatedSharedMoEOutput(block_out, shared_out, shared_gate)
        if shared_out is not None and shared_gate is not None
        else block_out
    )
    res_out, xn = hc_combine_norm(res_in, blk, prev_inj, norm_w, eps, HC)
    di = F.linear(xn, w_down_inj)
    if w_down_inj.size(0) >= RANK + HC:
        lr = hc_silu(di[:, :RANK], HC)
        next_inj = di[:, RANK : RANK + HC].contiguous()
    else:
        lr = hc_silu(di, HC)
        next_inj = None
    if use_up_gate_triton:
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_up_gate_mix_triton

        block_in = hc_up_gate_mix_triton(lr, xn, w_up)
    else:
        gate = F.linear(lr, w_up)
        block_in = hc_gate_mix(xn, gate, HC)
    return res_out, block_in, next_inj


def main() -> int:
    parser = argparse.ArgumentParser(description="T2-6 Blackwell sm_121 fused prefill HC test & benchmark.")
    parser.add_argument("--ms", default="256,512,1024,2048,4096,8192", help="Comma-separated M values")
    parser.add_argument("--iters", type=int, default=20, help="Timed iterations")
    parser.add_argument("--sanitizer", action="store_true", help="Ragged multi-shape parity test for compute-sanitizer")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    print("[T2-6] Compiling hc_prefill_fused.cu...", flush=True)
    load_hc_prefill_ext()

    g = torch.Generator(device="cuda").manual_seed(6060)
    w_down = (torch.randn((RANK + HC, D_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.03).contiguous()
    w_up = (torch.randn((D_DIM, RANK), device="cuda", dtype=torch.bfloat16, generator=g) * 0.04).contiguous()
    nw_shared = (torch.randn((H_DIM,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1).contiguous()
    nw_full = (torch.randn((D_DIM,), device="cuda", dtype=torch.bfloat16, generator=g) * 0.1).contiguous()

    if args.sanitizer:
        for m in (1, 17, 31, 32, 33, 63, 64, 65, 129):
            res_in = (torch.randn((m, D_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
            blk = (torch.randn((m, H_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
            sh = (torch.randn((m, H_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
            sg = (torch.randn((m, 1), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
            pinj = (torch.randn((m, HC), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()

            for tag, use_sh, use_pinj, nw in (
                ("attn_fullw", False, True, nw_full),
                ("mlp_sharedw", True, True, nw_shared),
                ("first_noinj", False, False, nw_shared),
            ):
                r_ref, b_ref, i_ref = ref_stock_combine_and_mix(
                    res_in, blk, nw, w_down, w_up,
                    shared_out=sh if use_sh else None,
                    shared_gate=sg if use_sh else None,
                    prev_inj=pinj if use_pinj else None,
                )
                r_got, b_got, i_got = run_hc_prefill_fused_sm121(
                    res_in, blk, nw, w_down, w_up,
                    shared_out=sh if use_sh else None,
                    shared_gate=sg if use_sh else None,
                    prev_inj=pinj if use_pinj else None,
                )
                mr = accuracy_metrics(r_ref, r_got)
                mb = accuracy_metrics(b_ref, b_got)
                mi = accuracy_metrics(i_ref, i_got)
                assert mr["rel_rms"] < 1e-3, f"res_out mismatch {tag} M={m}: {mr}"
                assert mb["rel_rms"] < 1e-2 and mb["cosine"] > 0.9999, f"block_in mismatch {tag} M={m}: {mb}"
                assert mi["rel_rms"] < 1e-2, f"next_inj mismatch {tag} M={m}: {mi}"
            print(f"  [T2-6 parity M={m:3d}] res={mr['rel_rms']:.6f} blk={mb['rel_rms']:.5f} inj={mi['rel_rms']:.5f} PASS", flush=True)
        print("[T2-6 sanitizer] ALL 27 ragged/variant parity checks PASS.", flush=True)
        return 0

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    rows: list[dict[str, Any]] = []
    for m in ms:
        res_in = (torch.randn((m, D_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        blk = (torch.randn((m, H_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        sh = (torch.randn((m, H_DIM), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        sg = (torch.randn((m, 1), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()
        pinj = (torch.randn((m, HC), device="cuda", dtype=torch.bfloat16, generator=g) * 0.5).contiguous()

        r_ref, b_ref, i_ref = ref_stock_combine_and_mix(
            res_in, blk, nw_full, w_down, w_up, shared_out=sh, shared_gate=sg, prev_inj=pinj
        )
        r_got, b_got, i_got = run_hc_prefill_fused_sm121(
            res_in, blk, nw_full, w_down, w_up, shared_out=sh, shared_gate=sg, prev_inj=pinj
        )
        mb = accuracy_metrics(b_ref, b_got)

        t_stock = bench_cuda(
            lambda: ref_stock_combine_and_mix(res_in, blk, nw_full, w_down, w_up, shared_out=sh, shared_gate=sg, prev_inj=pinj, use_up_gate_triton=False),
            warmup=5, iters=args.iters, do_flush_l2=True,
        )
        try:
            t_triton_up = bench_cuda(
                lambda: ref_stock_combine_and_mix(res_in, blk, nw_full, w_down, w_up, shared_out=sh, shared_gate=sg, prev_inj=pinj, use_up_gate_triton=True),
                warmup=5, iters=args.iters, do_flush_l2=True,
            )
            triton_up_us = t_triton_up["median_us"]
        except Exception:
            triton_up_us = float("nan")
        t_fused = bench_cuda(
            lambda: run_hc_prefill_fused_sm121(res_in, blk, nw_full, w_down, w_up, shared_out=sh, shared_gate=sg, prev_inj=pinj),
            warmup=5, iters=args.iters, do_flush_l2=True,
        )

        # Fused minimal bytes: res_in + res_out + blk + sh + w_down + w_up + res_out_read + blk_in
        fused_bytes = float(m * (3 * D_DIM + 3 * H_DIM) * 2 + (RANK + HC) * D_DIM * 2 + D_DIM * RANK * 2)
        eff_gbs = fused_bytes / (t_fused["median_us"] * 1e3)
        rows.append({
            "M": m,
            "stock_us": t_stock["median_us"],
            "triton_up_us": triton_up_us,
            "fused_us": t_fused["median_us"],
            "stock_80L_ms": round(t_stock["median_us"] * NUM_SUBLAYERS / 1000.0, 2),
            "fused_80L_ms": round(t_fused["median_us"] * NUM_SUBLAYERS / 1000.0, 2),
            "speedup_vs_stock": round(t_stock["median_us"] / max(1e-6, t_fused["median_us"]), 2),
            "fused_gbs": round(eff_gbs, 1),
            "fused_bw_pct": round(100.0 * eff_gbs / EMPIRICAL_BW_GBS, 1),
            "rel_rms": mb["rel_rms"],
        })

    lines = [
        "# T2-6 Benchmark: 2-Kernel Fused Prefill Hyper-Connection (`hc_prefill_fused.cu`) vs Stock vLLM",
        f"- Hardware SOL: `{EMPIRICAL_BW_GBS} GB/s` DRAM BW, 80 sublayers (`HC=4, H=2048, D=8192, R=256`)",
        "",
        "| M | Stock sm_121 (us) | +up_gate_triton (us) | T2-6 Fused (us) | 80L Stock->Fused (ms) | Speedup | Eff GB/s (%BW) | rel_rms |",
        "|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        tu = f"{r['triton_up_us']:.1f}" if r["triton_up_us"] == r["triton_up_us"] else "n/a"
        lines.append(
            f"| {r['M']} | {r['stock_us']:.1f} | {tu} | **{r['fused_us']:.1f}** | "
            f"{r['stock_80L_ms']:.1f} -> **{r['fused_80L_ms']:.1f}** | **{r['speedup_vs_stock']:.2f}x** | "
            f"{r['fused_gbs']:.1f} ({r['fused_bw_pct']:.1f}%) | {r['rel_rms']:.5f} |"
        )
    save_results(args.out, {"benchmark": "T2_6_hc_prefill_fused", "env": collect_env_info(), "results": rows}, "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

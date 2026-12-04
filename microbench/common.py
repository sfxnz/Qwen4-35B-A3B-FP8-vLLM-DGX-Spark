"""Shared GB10 sm_121 microbenchmark utilities (L2 flush, CUDA event timing, SOL math, telemetry).

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

# Empirical spark1 GB10 sm_121 Hardware SOL (verified via tools/.bin/hw-sol-probe)
EMPIRICAL_BW_GBS = 219.0
EMPIRICAL_BF16_TFLOPS = 96.40
EMPIRICAL_FP8_TFLOPS = 193.0
GB10_SM_COUNT = 48

_L2_FLUSH_BUF = None


def get_l2_flush_buf(size_mb: int = 48):
    """Allocate a reusable device buffer larger than GB10 L2 (24 MiB) to flush L2 between timed runs."""
    global _L2_FLUSH_BUF
    import torch

    nbytes = size_mb * 1024 * 1024
    if _L2_FLUSH_BUF is None or _L2_FLUSH_BUF.numel() < nbytes:
        _L2_FLUSH_BUF = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    return _L2_FLUSH_BUF


def flush_l2(size_mb: int = 48) -> None:
    """Zero a 48 MiB buffer so cached weights are evicted from GB10's 24 MiB L2 before timing."""
    buf = get_l2_flush_buf(size_mb)
    buf.zero_()


def bench_cuda(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iters: int = 40,
    do_flush_l2: bool = True,
) -> dict[str, float]:
    """Measure median/p10/p90 GPU execution time in microseconds using CUDA events."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        if do_flush_l2:
            flush_l2()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()

    times_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends))
    n = len(times_us)
    med = statistics.median(times_us)
    p10 = times_us[max(0, int(0.10 * (n - 1)))]
    p90 = times_us[min(n - 1, int(0.90 * (n - 1)))]
    return {
        "median_us": round(med, 3),
        "p10_us": round(p10, 3),
        "p90_us": round(p90, 3),
        "min_us": round(times_us[0], 3),
        "iters": iters,
        "flush_l2": bool(do_flush_l2),
    }


def compute_sol_metrics(
    median_us: float,
    bytes_moved: float,
    flops: float,
    *,
    peak_tflops: float = EMPIRICAL_BF16_TFLOPS,
    peak_bw_gbs: float = EMPIRICAL_BW_GBS,
) -> dict[str, float]:
    """Compute effective bandwidth (GB/s), % BW SOL, effective TFLOPS, and % GEMM SOL."""
    sec = max(1e-12, median_us * 1e-6)
    gbs = (bytes_moved / sec) / 1e9
    tflops = (flops / sec) / 1e12
    return {
        "eff_gbs": round(gbs, 2),
        "pct_bw_sol": round(100.0 * gbs / peak_bw_gbs, 2),
        "eff_tflops": round(tflops, 3),
        "pct_gemm_sol": round(100.0 * tflops / peak_tflops, 2),
    }


def accuracy_metrics(ref, cand) -> dict[str, float]:
    """Compute max_abs, rel_rms, and cosine similarity against an FP32/BF16 reference tensor."""
    import torch

    r = ref.detach().float().reshape(-1)
    c = cand.detach().float().reshape(-1)
    diff = (c - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    ref_norm = float(torch.linalg.vector_norm(r).item())
    diff_norm = float(torch.linalg.vector_norm(c - r).item())
    rel_rms = diff_norm / max(1e-12, ref_norm)
    cos = float(torch.nn.functional.cosine_similarity(r.unsqueeze(0), c.unsqueeze(0)).item()) if r.numel() else 1.0
    return {
        "max_abs": round(max_abs, 6),
        "rel_rms": round(rel_rms, 6),
        "cosine": round(cos, 6),
    }


def collect_env_info() -> dict[str, Any]:
    """Capture GPU name, capability, active clocks, MemAvailable, and pswpout."""
    info: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "loadavg": [round(x, 2) for x in os.getloadavg()],
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["torch_version"] = torch.__version__
            info["cuda_version"] = torch.version.cuda
            info["gpu_name"] = props.name
            info["sm_count"] = props.multi_processor_count
            info["cc"] = f"{props.major}.{props.minor}"
    except Exception as exc:
        info["torch_err"] = str(exc)

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.gr,clocks.max.gr,power.draw,temperature.gpu",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        info["nvidia_smi"] = out
    except Exception:
        pass

    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                info["mem_avail_gib"] = round(int(line.split()[1]) / 1048576.0, 2)
                break
        for line in Path("/proc/vmstat").read_text().splitlines():
            if line.startswith("pswpout "):
                info["pswpout"] = int(line.split()[1])
                break
    except Exception:
        pass
    return info


def save_results(out_path: Path | None, payload: dict[str, Any], md_text: str) -> None:
    """Print markdown report and optionally persist JSON + Markdown outputs."""
    print(md_text, flush=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        md_path = out_path.with_suffix(".md")
        md_path.write_text(md_text + "\n")
        print(f"\n[saved] {out_path} and {md_path}", flush=True)

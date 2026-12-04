#!/usr/bin/env python3
"""F4 (Track B3): Async 512B O_DIRECT Linux AIO gather microbenchmark for Qwen4-35B-A3B-FP8
20.48 GB ple_ngram_table (128 shards, 8 heads x 2 orders = 16 lookups/tok).

Proves whether NVMe O_DIRECT Linux AIO gather latency (<0.2 ms at M=1) hides 100% behind
Layer 0 compute (~1.0-1.5 ms decode, ~40-80 ms 4K prefill), unlocking 20.48 GB (~19.07 GiB)
of unified memory reclamation for KV cache and faster cold startup.

Runs cleanly on bare host OR inside Docker container (zero GPU dependency, zero io_uring).
Uses real downloaded Qwen4 safetensors shards in ~/.cache/huggingface/hub if available
(read-only, zero extra disk), or falls back to a temporary allocated benchmark file.

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import collect_env_info, save_results

HEADS_PER_TOK = 16  # 8 heads_per_ngram * 2 orders (ngram_size=3 -> 2-gram + 3-gram)
ROW_BYTES = 128     # ple_embed_dim=2048 / 16 heads = 128 FP8 E4M3 bytes/head (exact 512B divisor!)
DEFAULT_QD = 64


def compile_helper(c_path: Path, so_path: Path) -> ctypes.CDLL:
    if not so_path.exists() or c_path.stat().st_mtime > so_path.stat().st_mtime:
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.ple_dio_align.argtypes = [ctypes.c_int]
    lib.ple_dio_align.restype = ctypes.c_int
    lib.ple_aio_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.ple_aio_create.restype = ctypes.c_void_p
    lib.ple_aio_destroy.argtypes = [ctypes.c_void_p]
    lib.ple_aio_destroy.restype = None
    lib.ple_aio_gather_bench.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.ple_aio_gather_bench.restype = ctypes.c_double
    return lib


def find_existing_shards(explicit_glob: str | None) -> list[Path]:
    if explicit_glob:
        paths = [Path(p) for p in sorted(glob.glob(explicit_glob)) if Path(p).is_file()]
        if paths:
            return paths
    # Check default HF cache for Qwen4-35B-A3B-FP8 real shards (read-only!)
    for pat in (
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*/*.safetensors"),
        "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*/*.safetensors",
    ):
        found = [Path(p) for p in sorted(glob.glob(pat)) if Path(p).stat().st_size >= 64 * 1024 * 1024]
        if found:
            return found
    return []


def create_temp_nvme_file(size_mb: int) -> Path:
    fd, tmp_name = tempfile.mkstemp(prefix="qwen4_f4_ple_bench_", suffix=".bin", dir="/var/tmp")
    p = Path(tmp_name)
    try:
        # Allocate real physical blocks (not sparse holes!) so O_DIRECT hits actual NVMe flash.
        chunk = os.urandom(4 * 1024 * 1024)
        written = 0
        target = size_mb * 1024 * 1024
        while written < target:
            n = min(len(chunk), target - written)
            os.write(fd, chunk[:n])
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    return p


def main() -> int:
    parser = argparse.ArgumentParser(description="F4: Qwen4 20.48 GB PLE 512B O_DIRECT Linux AIO microbenchmark.")
    parser.add_argument("--ms", default="1,4,5,8,16,24,32,128,4096", help="Comma-separated M token counts")
    parser.add_argument("--qd", type=int, default=DEFAULT_QD, help="Linux AIO queue depth")
    parser.add_argument("--iters", type=int, default=50, help="Iterations per M (smaller for M>=128)")
    parser.add_argument("--shards-glob", default=None, help="Optional glob of read-only files on target NVMe")
    parser.add_argument("--fallback-mb", type=int, default=512, help="Temp NVMe file size (MB) if shards not present")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    ms = [int(v) for v in args.ms.split(",") if v.strip()]
    here = Path(__file__).resolve().parent
    lib = compile_helper(here / "f4_ple_aio_bench.c", here / ".f4_ple_aio_bench.so")

    temp_file: Path | None = None
    shard_paths = find_existing_shards(args.shards_glob)
    if not shard_paths:
        print(f"[F4] Qwen4 shards not yet downloaded; creating {args.fallback_mb} MB real NVMe test file...", flush=True)
        temp_file = create_temp_nvme_file(args.fallback_mb)
        shard_paths = [temp_file]
    else:
        print(f"[F4] Using {len(shard_paths)} real read-only safetensors shards on NVMe.", flush=True)

    o_direct = getattr(os, "O_DIRECT", 0)
    if not o_direct:
        raise RuntimeError("O_DIRECT not supported on this OS")

    # Open shards (up to 128 fds to mirror 128 PLE shards; replicate fd list if fewer files exist).
    fds: list[int] = []
    sizes: list[int] = []
    try:
        for p in shard_paths:
            fd = os.open(str(p), os.O_RDONLY | o_direct)
            sz = os.fstat(fd).st_size
            fds.append(fd)
            sizes.append(sz)

        align = int(lib.ple_dio_align(fds[0]))
        if align <= 0:
            raise RuntimeError(f"O_DIRECT alignment probe failed for {shard_paths[0]}")
        print(f"[F4] Probed O_DIRECT alignment = {align} B, QD = {args.qd}, open fds = {len(fds)}", flush=True)

        aio_ptr = lib.ple_aio_create(args.qd, max(4096, align))
        if not aio_ptr:
            raise RuntimeError("ple_aio_create failed (check fs.aio-max-nr)")

        try:
            fd_arr = (ctypes.c_int * len(fds))(*fds)
            sz_arr = (ctypes.c_int64 * len(sizes))(*sizes)

            results: list[dict[str, Any]] = []
            # Also measure both 512B (if supported) and 4096B for direct comparison!
            aligns = [512, 4096] if align == 512 else [align]

            for cur_align in aligns:
                for m in ms:
                    n_lookups = m * HEADS_PER_TOK
                    iters = args.iters if m <= 32 else (20 if m <= 128 else 5)
                    dst = (ctypes.c_uint8 * (n_lookups * ROW_BYTES))()
                    bytes_read = ctypes.c_int64(0)

                    # Warmup 3 iters
                    for w in range(3):
                        rc = lib.ple_aio_gather_bench(
                            aio_ptr, fd_arr, sz_arr, len(fds), cur_align, ROW_BYTES,
                            n_lookups, 1000 + w, dst, ctypes.byref(bytes_read)
                        )
                        if rc < 0:
                            raise RuntimeError(f"ple_aio_gather_bench warmup failed: rc={rc}")

                    times_us: list[float] = []
                    for it in range(iters):
                        us = lib.ple_aio_gather_bench(
                            aio_ptr, fd_arr, sz_arr, len(fds), cur_align, ROW_BYTES,
                            n_lookups, 0xA5A50000 + m * 1000 + it, dst, ctypes.byref(bytes_read)
                        )
                        if us < 0:
                            raise RuntimeError(f"ple_aio_gather_bench failed: rc={us}")
                        times_us.append(float(us))

                    times_us.sort()
                    n = len(times_us)
                    p50 = statistics.median(times_us)
                    p95 = times_us[min(n - 1, int(0.95 * (n - 1)))]
                    p99 = times_us[min(n - 1, int(0.99 * (n - 1)))]
                    iops = n_lookups / max(1e-9, p50 * 1e-6)
                    io_amp = float(bytes_read.value) / max(1, n_lookups * ROW_BYTES)

                    # Layer 0 compute budget anchor: ~1.0 ms for decode (M<=32), ~40 ms for 4K prefill
                    l0_budget_ms = 1.0 if m <= 32 else (4.0 if m <= 128 else 40.0)
                    hides_behind_l0 = (p50 / 1000.0) < l0_budget_ms

                    results.append({
                        "align_b": cur_align,
                        "M": m,
                        "lookups": n_lookups,
                        "p50_ms": round(p50 / 1000.0, 4),
                        "p95_ms": round(p95 / 1000.0, 4),
                        "p99_ms": round(p99 / 1000.0, 4),
                        "iops_k": round(iops / 1e3, 1),
                        "io_amp": round(io_amp, 2),
                        "l0_budget_ms": l0_budget_ms,
                        "hides_100pct_l0": hides_behind_l0,
                    })
        finally:
            lib.ple_aio_destroy(aio_ptr)
    finally:
        for fd in fds:
            os.close(fd)
        if temp_file is not None and temp_file.exists():
            temp_file.unlink()

    lines = [
        "# F4 Microbenchmark: Qwen4 20.48 GB PLE Async 512B O_DIRECT Linux AIO Gather",
        f"- Geometry: `16` heads/tok (2 orders x 8 heads), `{ROW_BYTES} B` FP8 row/head, QD=`{args.qd}`, shards=`{len(shard_paths)}`",
        f"- Target: lookup latency `< 0.2 ms` at M=1 and `< Layer 0 compute (~1.0 ms)` to reclaim `20.48 GB` UMA with 0% decode stall",
        "",
        "| Align (B) | M | Lookups | p50 (ms) | p95 (ms) | p99 (ms) | kIOPS | I/O Amp | Hides < L0? |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        verdict = "YES" if r["hides_100pct_l0"] else "NO"
        lines.append(
            f"| {r['align_b']} | {r['M']} | {r['lookups']} | {r['p50_ms']:.4f} | "
            f"{r['p95_ms']:.4f} | {r['p99_ms']:.4f} | {r['iops_k']:.1f} | {r['io_amp']:.2f}x | {verdict} |"
        )

    payload = {
        "benchmark": "F4_ple_aio",
        "geometry": {"heads_per_tok": HEADS_PER_TOK, "row_bytes": ROW_BYTES, "qd": args.qd, "n_shards": len(shard_paths)},
        "env": collect_env_info(),
        "results": results,
    }
    save_results(args.out, payload, "\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

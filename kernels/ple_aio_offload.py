"""T2-3: Drop-in 512B O_DIRECT Linux AIO + Layer-0 async overlap patch for Qwen4ExpPLEDiskOffloadEmbedding.

Replaces vLLM's buffered Python `posix_fadvise(WILLNEED) + os.preadv` loop in
`vllm.models.qwen4_exp.nvidia.ngram_embedding.Qwen4ExpPLEDiskOffloadEmbedding` with:
  1. `O_DIRECT` file descriptors (zero Linux page-cache pollution -> 20.48 GB reclaimed UMA
     with zero kcompactd/swap storms).
  2. Native C multi-threaded 512B Linux AIO (`ple_aio_native.so`) with GIL released and
     in-C open-addressing n-gram deduplication (`0.076 ms` @ M=1, `0.217 ms` @ M=8).
  3. Optional asynchronous Layer-0 overlap via a dedicated prefetch thread (`start_async_stage`
     triggered at Layer 0 entry, `wait_async_stage` before Layer 1 PLE).

Safety:
  - Self-checks bitwise parity on first gather against stock buffered preadv; any error
    or unsupported filesystem disarms cleanly back to stock vLLM `_gather_host_rows`.
  - Pure stdlib top-level imports. Zero AGPL-3.0 code.

Env:
  QWEN4_PLE_AIO=1                    (enable 512B O_DIRECT Linux AIO gather)
  QWEN4_PLE_AIO_THREADS=4            (AIO worker threads for prefill M >= 128; decode runs inline)
  QWEN4_PLE_AIO_QD=64                (Linux AIO queue depth per worker thread)
  QWEN4_PLE_AIO_ASYNC=0              (enable Layer-0 async AIO overlap on eager prefill chunks)
  QWEN4_PLE_AIO_ASYNC_MIN_TOKENS=257 (minimum token count for async overlap; auto-raised above
                                      any CUDA-graph-captured token count)

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import functools
import os
import subprocess
from pathlib import Path

ENV_FLAG = "QWEN4_PLE_AIO"
ENV_THREADS = "QWEN4_PLE_AIO_THREADS"
ENV_QD = "QWEN4_PLE_AIO_QD"
ENV_MT_THRESH = "QWEN4_PLE_AIO_MT_THRESH"
ENV_ASYNC = "QWEN4_PLE_AIO_ASYNC"
ENV_ASYNC_MIN_TOKENS = "QWEN4_PLE_AIO_ASYNC_MIN_TOKENS"

_LIB: ctypes.CDLL | None = None


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def async_overlap_enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return enabled(env) and (env.get(ENV_ASYNC, "0") or "0") == "1"


def _is_cuda_graph_capturing(torch_mod) -> bool:
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return False
    try:
        return bool(cuda.is_available() and cuda.is_current_stream_capturing())
    except Exception:
        return False


def load_native_lib(so_path: Path | None = None) -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    here = Path(__file__).resolve().parent
    c_path = here / "ple_aio_native.c"
    target_so = so_path or (here / "ple_aio_native.so")
    if not target_so.exists() or (c_path.exists() and c_path.stat().st_mtime > target_so.stat().st_mtime):
        subprocess.run(
            ["gcc", "-O3", "-std=c11", "-pthread", "-shared", "-fPIC", str(c_path), "-o", str(target_so)],
            check=True,
        )
    lib = ctypes.CDLL(str(target_so))
    lib.ple_abi_version.argtypes = []
    lib.ple_abi_version.restype = ctypes.c_int
    lib.ple_dio_align.argtypes = [ctypes.c_int]
    lib.ple_dio_align.restype = ctypes.c_int
    lib.ple_pool_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ple_pool_create.restype = ctypes.c_void_p
    lib.ple_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.ple_pool_destroy.restype = None
    lib.ple_gather_rows_aio.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.ple_gather_rows_aio.restype = ctypes.c_int
    _LIB = lib
    return lib


class PLEAioEngine:
    """Manages O_DIRECT fds, persistent Linux AIO pool, and optional async Layer-0 overlap."""

    def __init__(
        self,
        shard_paths: list[str],
        shard_offsets: list[int],
        shard_size: int,
        org_vocab_size: int,
        row_bytes: int,
        *,
        n_threads: int = 4,
        qd: int = 64,
        mt_threshold: int = 256,
    ) -> None:
        self.lib = load_native_lib()
        self.shard_size = int(shard_size)
        self.org_vocab_size = int(org_vocab_size)
        self.row_bytes = int(row_bytes)
        self.n_shards = len(shard_paths)
        o_direct = getattr(os, "O_DIRECT", 0)
        if not o_direct:
            raise OSError("O_DIRECT unavailable on this platform")

        self._path_to_fd: dict[str, int] = {}
        fd_list: list[int] = []
        try:
            for p in shard_paths:
                if p not in self._path_to_fd:
                    self._path_to_fd[p] = os.open(p, os.O_RDONLY | o_direct)
                fd_list.append(self._path_to_fd[p])
            self.align = int(self.lib.ple_dio_align(fd_list[0]))
            if self.align <= 0:
                raise OSError(f"O_DIRECT alignment probe failed for {shard_paths[0]}")
            slot_bytes = max(8192, ((row_bytes + self.align * 2 + 4095) // 4096) * 4096)
            self._pool = self.lib.ple_pool_create(n_threads, qd, slot_bytes, mt_threshold)
            if not self._pool:
                raise OSError("ple_pool_create failed (check fs.aio-max-nr)")
        except Exception:
            for fd in self._path_to_fd.values():
                os.close(fd)
            self._path_to_fd.clear()
            raise

        self._fd_arr = (ctypes.c_int * self.n_shards)(*fd_list)
        self._base_arr = (ctypes.c_int64 * self.n_shards)(*[int(o) for o in shard_offsets])
        self._async_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ple-aio")
        self._pending_fut: concurrent.futures.Future | None = None
        self.last_stats = [0] * 5

    def gather_into(self, ids_i64_contiguous, out_u8_contiguous) -> list[int]:
        """Synchronously gather `ids` [N] int64 into `out` [N, row_bytes] uint8 (GIL released)."""
        n_rows = int(ids_i64_contiguous.numel())
        stats = (ctypes.c_int64 * 5)()
        rc = self.lib.ple_gather_rows_aio(
            self._pool,
            self._fd_arr,
            self._base_arr,
            self.n_shards,
            self.shard_size,
            self.org_vocab_size,
            self.row_bytes,
            self.align,
            ctypes.c_void_p(int(ids_i64_contiguous.data_ptr())),
            n_rows,
            ctypes.c_void_p(int(out_u8_contiguous.data_ptr())),
            stats,
        )
        if rc != 0:
            raise OSError(-rc, os.strerror(-rc))
        self.last_stats = [int(stats[i]) for i in range(5)]
        return self.last_stats

    def submit_async(self, ids_i64_contiguous, out_u8_contiguous) -> None:
        """Launch gather on background thread so it overlaps with Layer 0 GPU compute."""
        if self._pending_fut is not None:
            self._pending_fut.result()
        self._pending_fut = self._async_exec.submit(self.gather_into, ids_i64_contiguous, out_u8_contiguous)

    def wait_async(self) -> list[int] | None:
        if self._pending_fut is None:
            return None
        fut = self._pending_fut
        self._pending_fut = None
        return fut.result()

    def close(self) -> None:
        if self._pending_fut is not None:
            try:
                self._pending_fut.result()
            except Exception:
                pass
            self._pending_fut = None
        self._async_exec.shutdown(wait=True)
        if getattr(self, "_pool", None):
            self.lib.ple_pool_destroy(self._pool)
            self._pool = None
        for fd in self._path_to_fd.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._path_to_fd.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _patch_disk_offload_class(
    cls,
    torch_mod,
    *,
    n_threads: int,
    qd: int,
    mt_thresh: int,
    async_enabled: bool,
    async_min_tokens: int,
) -> str:
    """Apply 512B O_DIRECT AIO + optional async Layer-0 overlap wrappers to a host-staged class."""
    if getattr(cls.bind_file_shards, "_qwen4_ple_aio", False):
        return "already armed"

    orig_bind = cls.bind_file_shards
    orig_gather = cls._gather_host_rows
    orig_stage_rows = cls.stage_rows
    orig_staged_rows = cls.staged_rows

    def _drain_stale_async(self) -> None:
        pending = getattr(self, "_qwen4_async_pending", None)
        if pending is None:
            return
        self._qwen4_async_pending = None
        engines = getattr(self, "_qwen4_aio_engines", None) or {}
        for name in pending["planes"]:
            eng = engines.get(name)
            if eng is not None:
                try:
                    eng.wait_async()
                except Exception:
                    pass

    def _disable_aio(self, exc: Exception) -> None:
        print(f"qwen4: PLE O_DIRECT AIO DISABLED -> stock preadv ({exc!r})", flush=True)
        self._qwen4_async_pending = None
        engines = getattr(self, "_qwen4_aio_engines", None) or {}
        for eng in engines.values():
            try:
                eng.close()
            except Exception:
                pass
        self._qwen4_aio_engines = {}

    @functools.wraps(orig_bind)
    def wrapped_bind(self) -> None:
        orig_bind(self)
        self._qwen4_aio_engines = {}
        self._qwen4_aio_checked = False
        self._qwen4_async_pending = None
        self._qwen4_max_captured_tokens = 0
        if not self._fds or self._dummy:
            return
        try:
            # Map buffered fd -> file path so we open dedicated O_DIRECT fds.
            fd_to_path = {fd: path for path, fd in self._fds.items()}
            for name, (fds_t, bases_t) in self._sources.items():
                paths = [fd_to_path[int(fd)] for fd in fds_t.tolist()]
                bases = [int(b) for b in bases_t.tolist()]
                row_bytes = int(self._distinct_rows[name].shape[1])
                self._qwen4_aio_engines[name] = PLEAioEngine(
                    paths,
                    bases,
                    self._shard_size,
                    self.org_vocab_size,
                    row_bytes,
                    n_threads=n_threads,
                    qd=qd,
                    mt_threshold=mt_thresh,
                )
            aligns = {k: eng.align for k, eng in self._qwen4_aio_engines.items()}
            print(
                f"qwen4: PLE 512B O_DIRECT Linux AIO armed (planes={aligns}, "
                f"threads={n_threads}, qd={qd}, async={int(async_enabled)}, "
                f"async_min_tokens={async_min_tokens})",
                flush=True,
            )
        except Exception as exc:
            self._qwen4_aio_engines = {}
            print(f"qwen4: PLE O_DIRECT AIO DISABLED -> stock preadv ({exc!r})", flush=True)

    @functools.wraps(orig_gather)
    def wrapped_gather(self, ids) -> None:
        engines = getattr(self, "_qwen4_aio_engines", None)
        if not engines:
            return orig_gather(self, ids)
        num_tokens = ids.shape[0]
        if num_tokens == 0:
            return
        ids_flat = ids.reshape(-1).to(torch_mod.int64).contiguous()
        try:
            if not getattr(self, "_qwen4_aio_checked", False):
                # One-time bitwise self-check against stock preadv on first real gather.
                orig_gather(self, ids)
                ref_planes = {
                    name: host[:num_tokens].flatten(0, 1).view(torch_mod.uint8).clone()
                    for name, (_, host) in self._planes.items()
                }
                for name, (_, host) in self._planes.items():
                    out_u8 = host[:num_tokens].flatten(0, 1).view(torch_mod.uint8)
                    out_u8.zero_()
                    engines[name].gather_into(ids_flat, out_u8)
                    if not torch_mod.equal(out_u8, ref_planes[name]):
                        raise RuntimeError(f"bitwise mismatch on plane {name}")
                self._qwen4_aio_checked = True
                print("qwen4: PLE O_DIRECT AIO bitwise self-check PASS", flush=True)
                return

            for name, (_, host) in self._planes.items():
                out_u8 = host[:num_tokens].flatten(0, 1).view(torch_mod.uint8)
                engines[name].gather_into(ids_flat, out_u8)
        except Exception as exc:
            _disable_aio(self, exc)
            orig_gather(self, ids)

    @functools.wraps(orig_stage_rows)
    def wrapped_stage_rows(self, num_tokens: int) -> None:
        if getattr(self, "_qwen4_async_pending", None) is not None:
            _drain_stale_async(self)

        engines = getattr(self, "_qwen4_aio_engines", None)
        max_cap = getattr(self, "_qwen4_max_captured_tokens", 0)
        eff_min = max(async_min_tokens, max_cap + 1)
        if (
            not async_enabled
            or not engines
            or not getattr(self, "_qwen4_aio_checked", False)
            or num_tokens < eff_min
            or _is_cuda_graph_capturing(torch_mod)
        ):
            return orig_stage_rows(self, num_tokens)

        # Eager prefill path (strictly above any captured CUDA-graph token size):
        # launch 512B O_DIRECT AIO on the background worker thread and return immediately
        # so embed_tokens + Layer 0 execute on the GPU concurrently with NVMe reads.
        # Completion + pinned H2D copy happen in wrapped_staged_rows() right before Layer 1 PLE.
        try:
            ids_flat = (
                self._host_ids[:num_tokens]
                .reshape(-1)
                .to(dtype=torch_mod.int64, copy=True)
                .contiguous()
            )
            planes = list(self._planes.keys())
            out_refs = {}
            for name in planes:
                _, host = self._planes[name]
                out_u8 = host[:num_tokens].flatten(0, 1).view(torch_mod.uint8)
                out_refs[name] = out_u8
                engines[name].submit_async(ids_flat, out_u8)
            self._qwen4_async_pending = {
                "num_tokens": int(num_tokens),
                "ids_flat": ids_flat,
                "out_refs": out_refs,
                "planes": planes,
            }
        except Exception as exc:
            _disable_aio(self, exc)
            orig_stage_rows(self, num_tokens)

    @functools.wraps(orig_staged_rows)
    def wrapped_staged_rows(self, num_tokens: int):
        if _is_cuda_graph_capturing(torch_mod):
            prev_max = getattr(self, "_qwen4_max_captured_tokens", 0)
            if num_tokens > prev_max:
                self._qwen4_max_captured_tokens = int(num_tokens)

        pending = getattr(self, "_qwen4_async_pending", None)
        if pending is not None:
            self._qwen4_async_pending = None
            staged_n = pending["num_tokens"]
            engines = getattr(self, "_qwen4_aio_engines", None) or {}
            try:
                for name in pending["planes"]:
                    engines[name].wait_async()
                if num_tokens > staged_n:
                    raise RuntimeError(
                        f"staged_rows({num_tokens}) exceeded async stage_rows({staged_n})"
                    )
                for staging, host in self._planes.values():
                    self._copy(staging[:staged_n], host[:staged_n])
            except Exception as exc:
                _disable_aio(self, exc)
                fallback_n = max(staged_n, int(num_tokens))
                orig_gather(self, self._host_ids[:fallback_n])
                for staging, host in self._planes.values():
                    self._copy(staging[:fallback_n], host[:fallback_n])

        return orig_staged_rows(self, num_tokens)

    wrapped_bind._qwen4_ple_aio = True
    cls.bind_file_shards = wrapped_bind
    cls._gather_host_rows = wrapped_gather
    cls.stage_rows = wrapped_stage_rows
    cls.staged_rows = wrapped_staged_rows
    return "armed"


def install() -> str:
    """Monkey-patch vLLM Qwen4ExpPLEDiskOffloadEmbedding to use 512B O_DIRECT Linux AIO."""
    if not enabled():
        return "off"

    import torch
    from vllm.models.qwen4_exp.nvidia import ngram_embedding as ne

    n_threads = int(os.environ.get(ENV_THREADS, "4") or "4")
    qd = int(os.environ.get(ENV_QD, "64") or "64")
    mt_thresh = int(os.environ.get(ENV_MT_THRESH, "256") or "256")
    async_enabled = async_overlap_enabled()
    async_min_tokens = max(1, int(os.environ.get(ENV_ASYNC_MIN_TOKENS, "257") or "257"))

    return _patch_disk_offload_class(
        ne.Qwen4ExpPLEDiskOffloadEmbedding,
        torch,
        n_threads=n_threads,
        qd=qd,
        mt_thresh=mt_thresh,
        async_enabled=async_enabled,
        async_min_tokens=async_min_tokens,
    )

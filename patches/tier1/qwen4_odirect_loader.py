# SPDX-License-Identifier: MIT
# Copyright (c) 2026 sfxnz
# Adapted from sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark
# (commit 98341aa4, MIT License) for single-node Qwen4-35B-A3B-FP8 on 1x DGX Spark.
"""Single-node O_DIRECT double-buffered safetensors loader for Qwen4-35B-A3B-FP8.

Eliminates Linux buffered-I/O page-cache bloat (~20 GiB) and startup swap-out storms
on unified-memory GB10 hosts by streaming active model weights via 4096-byte aligned
O_DIRECT pread(2) into two reusable 128 MiB CUDA pinned buffers (256 MiB fixed UMA
footprint, 0 bytes Linux page cache), overlapped with GPU weight copies on a 1-thread
I/O worker.

Qwen4-specific fast paths:
  1. When `Qwen4ExpPLEDiskOffloadEmbedding` is active (`--engram-config '{"disk_offload": true}'`),
     `.ple.ple_embedding.ngram_embedding.shard_*.weight` tensors are yielded via lazy
     file-backed `safe_open` mmap views (0 bytes disk read, 0 bytes page cache, satisfying
     `bind_file_shards()` `/proc/self/maps` lookup) while all remaining tensors (including
     `weight_scale` in shard 00001 and non-PLE weights in shard 00011..00033) stream via
     O_DIRECT. Pure PLE shards (00002..00010, ~17.3 GB) skip O_DIRECT entirely (<2 ms/shard).
  2. When loading `Qwen4ExpForConditionalGeneration` or `Qwen4ExpForCausalLM`, `mtp.*`
     tensors (dropped by vLLM's mapper anyway) are skipped before reading from NVMe.
  3. When `language_model_only=True`, `model.visual.*` / `visual.*` tensors are skipped.
  4. Small tensors (< 1 MiB) and unaligned offsets are cloned out of the ring buffer so
     no CPU metadata or packed-weight tensor can ever alias a reused O_DIRECT slot.
  5. Unsupported filesystems (EINVAL) fall back transparently to stock `safe_open`.

Env:
  QWEN4_ODIRECT_LOAD=1  (enable O_DIRECT safetensors loader; default 0)
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import errno
import functools
import gc
import json
import mmap
import os
import struct
import threading
import time

ENV_FLAG = "QWEN4_ODIRECT_LOAD"
ALIGN = 4096
WIN_SIZE = 128 * 1024 * 1024  # 128 MiB x 2 = 256 MiB fixed UMA ring
ZERO_COPY_MIN_BYTES = 1024 * 1024  # Clone tensors < 1 MiB for absolute slot safety
PLE_SHARD_MARKER = ".ple.ple_embedding.ngram_embedding.shard_"
STREAMED_PREFIXES = (
    "model.language_model.",
    "lm_head.",
)

_TLS = threading.local()
_LIBC = None


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def _get_libc():
    global _LIBC
    if _LIBC is None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.pread.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_longlong,
        ]
        libc.pread.restype = ctypes.c_ssize_t
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim.restype = ctypes.c_int
        _LIBC = libc
    return _LIBC


def _trim_heap() -> None:
    gc.collect()
    libc = _get_libc()
    if hasattr(libc, "malloc_trim"):
        try:
            libc.malloc_trim(0)
        except Exception:
            pass


def _dtype_map() -> dict[str, object]:
    import torch

    m: dict[str, object] = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I8": torch.int8,
        "U8": torch.uint8,
        "I16": torch.int16,
        "I32": torch.int32,
        "I64": torch.int64,
        "BOOL": torch.bool,
    }
    for key, attr in (
        ("F8_E4M3", "float8_e4m3fn"),
        ("F8_E5M2", "float8_e5m2"),
        ("F8_E8M0", "float8_e8m0fnu"),
    ):
        dt = getattr(torch, attr, None)
        if dt is not None:
            m[key] = dt
    return m


def parse_safetensors_header(
    path: str,
) -> tuple[int, list[tuple[str, str, list[int], int, int]]]:
    """Return (data_base, [(name, dtype_str, shape, start, end), ...]) sorted by start."""
    with open(path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len))
    data_base = 8 + hdr_len
    entries: list[tuple[str, str, list[int], int, int]] = []
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        off = v["data_offsets"]
        entries.append((k, v["dtype"], list(v["shape"]), int(off[0]), int(off[1])))
    entries.sort(key=lambda x: x[3])
    return data_base, entries


class _ODirectUnsupported(Exception):
    pass


def _pread_all(fd: int, buf_addr: int, count: int, offset: int, file_size: int) -> int:
    """Read up to `count` bytes (4096-aligned for O_DIRECT) at `offset` into `buf_addr`."""
    libc = _get_libc()
    want = min(count, max(0, file_size - offset))
    done = 0
    while done < want:
        rem_aligned = ((count - done + ALIGN - 1) // ALIGN) * ALIGN
        n = libc.pread(
            fd,
            ctypes.c_void_p(buf_addr + done),
            ctypes.c_size_t(rem_aligned),
            ctypes.c_longlong(offset + done),
        )
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if n == 0:
            break
        done += n
    return done


def _plan_chunks(
    data_base: int,
    entries: list[tuple[str, str, list[int], int, int]],
    file_size: int,
    win_size: int = WIN_SIZE,
) -> list[tuple[int, int, list[tuple[str, str, list[int], int, int]]]]:
    """Group sorted entries into sequential 4096-aligned read windows <= win_size."""
    chunks: list[tuple[int, int, list[tuple[str, str, list[int], int, int]]]] = []
    cur: list[tuple[str, str, list[int], int, int]] = []
    win_start = 0
    win_end = 0
    eof_aligned = ((file_size + ALIGN - 1) // ALIGN) * ALIGN
    for ent in entries:
        f_start = data_base + ent[3]
        f_end = data_base + ent[4]
        t_start_al = (f_start // ALIGN) * ALIGN
        t_end_al = min(((f_end + ALIGN - 1) // ALIGN) * ALIGN, eof_aligned)
        if t_end_al - t_start_al > win_size:
            if cur:
                chunks.append((win_start, win_end, cur))
                cur = []
            chunks.append((t_start_al, t_end_al, [ent]))
            continue
        if not cur:
            win_start, win_end = t_start_al, t_end_al
            cur.append(ent)
        elif t_end_al - win_start <= win_size:
            win_end = max(win_end, t_end_al)
            cur.append(ent)
        else:
            chunks.append((win_start, win_end, cur))
            win_start, win_end = t_start_al, t_end_al
            cur = [ent]
    if cur:
        chunks.append((win_start, win_end, cur))
    return chunks


def _inspect_model_flags(model) -> tuple[bool, bool, bool]:
    """Return (skip_mtp, skip_visual, ple_disk_offload) for the current model."""
    if model is None:
        return False, False, False
    cls_name = type(model).__name__
    if cls_name not in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"):
        return False, False, False
    skip_mtp = True
    skip_visual = bool(getattr(model, "language_model_only", False))
    ple_disk_offload = any(
        type(m).__name__ == "Qwen4ExpPLEDiskOffloadEmbedding" for m in model.modules()
    )
    return skip_mtp, skip_visual, ple_disk_offload


def _should_skip_entry(name: str, *, skip_mtp: bool, skip_visual: bool) -> bool:
    if skip_mtp and (name.startswith("mtp.") or ".mtp." in name):
        return True
    if skip_visual and (name.startswith("model.visual.") or name.startswith("visual.")):
        return True
    return False


def _yield_chunk_from_u8(
    u8_buf,
    data_base: int,
    w_start: int,
    c_ents: list[tuple[str, str, list[int], int, int]],
    dtype_map: dict[str, object],
):
    import torch

    for name, dt_str, shape, start, end in c_ents:
        torch_dt = dtype_map[dt_str]
        nbytes = end - start
        if nbytes == 0:
            t = torch.empty(shape, dtype=torch_dt)
        else:
            off = (data_base + start) - w_start
            raw = u8_buf[off : off + nbytes]
            need_clone = (
                nbytes < ZERO_COPY_MIN_BYTES
                or (off % torch_dt.itemsize != 0)
                or not name.startswith(STREAMED_PREFIXES)
            )
            if need_clone:
                raw = raw.clone()
            t = raw.view(torch_dt).reshape(shape)
        yield name, t
        del t


def _yield_chunk_from_mmap(
    mm_buf,
    data_base: int,
    w_start: int,
    c_ents: list[tuple[str, str, list[int], int, int]],
    dtype_map: dict[str, object],
):
    import torch

    for name, dt_str, shape, start, end in c_ents:
        torch_dt = dtype_map[dt_str]
        nbytes = end - start
        if nbytes == 0:
            t = torch.empty(shape, dtype=torch_dt)
        else:
            off = (data_base + start) - w_start
            t = (
                torch.frombuffer(mm_buf, dtype=torch.uint8, count=nbytes, offset=off)
                .view(torch_dt)
                .reshape(shape)
            )
            if nbytes < ZERO_COPY_MIN_BYTES or not name.startswith(STREAMED_PREFIXES):
                t = t.clone()
        yield name, t
        del t


def iter_shard_odirect(
    st_file: str,
    bufs: list,
    buf_addrs: list[int],
    pool: concurrent.futures.ThreadPoolExecutor,
    *,
    skip_mtp: bool,
    skip_visual: bool,
    ple_disk_offload: bool,
    should_skip,
    local_expert_ids,
    dtype_map: dict[str, object],
    stats: dict[str, int],
    win_size: int = WIN_SIZE,
):
    """Yield (name, torch.Tensor) from one safetensors shard via lazy PLE mmap + O_DIRECT."""
    data_base, entries = parse_safetensors_header(st_file)

    import torch

    ple_mmap_keys: list[str] = []
    filtered: list[tuple[str, str, list[int], int, int]] = []
    for ent in entries:
        name, dt_str = ent[0], ent[1]
        if should_skip(name, local_expert_ids):
            continue
        if _should_skip_entry(name, skip_mtp=skip_mtp, skip_visual=skip_visual):
            stats["skipped_tensors"] += 1
            continue
        if ple_disk_offload and PLE_SHARD_MARKER in name:
            ple_mmap_keys.append(name)
            continue
        if dt_str not in dtype_map:
            raise _ODirectUnsupported(f"unsupported dtype {dt_str}")
        filtered.append(ent)

    # Yield PLE disk-offload shards as lazy file-backed mmap views (0 disk I/O, 0 page cache)
    # so Qwen4ExpPLEDiskOffloadEmbedding.bind_file_shards() resolves /proc/self/maps cleanly.
    if ple_mmap_keys:
        from safetensors import safe_open

        with safe_open(st_file, framework="pt") as f:
            for k in ple_mmap_keys:
                stats["ple_mmap_tensors"] += 1
                yield k, f.get_tensor(k)

    if not filtered:
        stats["pure_ple_shards"] += 1
        return

    o_direct = getattr(os, "O_DIRECT", 0)
    if not o_direct:
        raise _ODirectUnsupported("O_DIRECT unavailable")

    try:
        fd = os.open(st_file, os.O_RDONLY | o_direct)
    except OSError as exc:
        raise _ODirectUnsupported(f"open O_DIRECT failed: {exc}") from exc

    try:
        file_size = os.fstat(fd).st_size
        chunks = _plan_chunks(data_base, filtered, file_size, win_size=win_size)
        if not chunks:
            return

        def _read_chunk(slot: int, w_start: int, w_end: int) -> int:
            n = _pread_all(fd, buf_addrs[slot], w_end - w_start, w_start, file_size)
            stats["odirect_bytes"] += n
            return n

        def _is_big(w_start: int, w_end: int) -> bool:
            return (w_end - w_start) > win_size

        def _read_big(w_start: int, w_end: int) -> mmap.mmap:
            sz = ((w_end - w_start + ALIGN - 1) // ALIGN) * ALIGN
            bm = mmap.mmap(-1, sz)
            addr = ctypes.addressof(ctypes.c_char.from_buffer(bm))
            n = _pread_all(fd, addr, w_end - w_start, w_start, file_size)
            stats["odirect_bytes"] += n
            return bm

        # Read chunk 0 synchronously so EINVAL triggers fallback before yielding any tensor.
        w0_start, w0_end, _ = chunks[0]
        cur_big: mmap.mmap | None = None
        try:
            if _is_big(w0_start, w0_end):
                cur_big = _read_big(w0_start, w0_end)
            else:
                _read_chunk(0, w0_start, w0_end)
        except OSError as exc:
            if cur_big is not None:
                cur_big.close()
            raise _ODirectUnsupported(f"O_DIRECT pread failed: {exc}") from exc

        next_fut = None
        is_pinned = bool(bufs) and isinstance(bufs[0], torch.Tensor)
        use_cuda_sync = is_pinned and bool(torch.cuda.is_available())
        if use_cuda_sync:
            default_stream = torch.cuda.current_stream()
            slot_evts = [torch.cuda.Event(), torch.cuda.Event()]
            slot_busy = [False, False]
        else:
            default_stream = None
            slot_evts = None
            slot_busy = None

        try:
            for idx, (w_start, w_end, c_ents) in enumerate(chunks):
                slot = idx & 1
                next_slot = (idx + 1) & 1
                if idx > 0:
                    assert next_fut is not None
                    res = next_fut.result()
                    next_fut = None
                    if isinstance(res, mmap.mmap):
                        cur_big = res
                if idx + 1 < len(chunks):
                    wn_start, wn_end, _ = chunks[idx + 1]
                    if _is_big(wn_start, wn_end):
                        next_fut = pool.submit(_read_big, wn_start, wn_end)
                    else:
                        if use_cuda_sync and slot_busy[next_slot]:
                            slot_evts[next_slot].synchronize()
                            slot_busy[next_slot] = False
                        next_fut = pool.submit(_read_chunk, next_slot, wn_start, wn_end)

                is_big_cur = _is_big(w_start, w_end)
                buf = cur_big if is_big_cur else bufs[slot]
                try:
                    if isinstance(buf, torch.Tensor):
                        yield from _yield_chunk_from_u8(
                            buf, data_base, w_start, c_ents, dtype_map
                        )
                    else:
                        yield from _yield_chunk_from_mmap(
                            buf, data_base, w_start, c_ents, dtype_map
                        )
                finally:
                    if is_big_cur and cur_big is not None:
                        if use_cuda_sync:
                            default_stream.synchronize()
                        try:
                            cur_big.close()
                        except BufferError:
                            pass
                        cur_big = None
                    elif not is_big_cur and use_cuda_sync:
                        slot_evts[slot].record(default_stream)
                        slot_busy[slot] = True
        finally:
            if next_fut is not None:
                try:
                    res = next_fut.result()
                    if isinstance(res, mmap.mmap):
                        res.close()
                except Exception:
                    pass
            if use_cuda_sync:
                try:
                    default_stream.synchronize()
                except Exception:
                    pass
            if cur_big is not None:
                try:
                    cur_big.close()
                except BufferError:
                    pass
    finally:
        os.close(fd)


def _fallback_safe_open(
    st_file: str,
    *,
    skip_mtp: bool,
    skip_visual: bool,
    should_skip,
    local_expert_ids,
):
    from safetensors import safe_open

    _, entries = parse_safetensors_header(st_file)
    with safe_open(st_file, framework="pt") as f:
        for ent in entries:
            name = ent[0]
            if should_skip(name, local_expert_ids):
                continue
            if _should_skip_entry(name, skip_mtp=skip_mtp, skip_visual=skip_visual):
                continue
            yield name, f.get_tensor(name)


def install() -> str:
    """Wrap DefaultModelLoader and safetensors_weights_iterator for Qwen4 O_DIRECT loading."""
    if not enabled():
        return "off"

    from tqdm.auto import tqdm
    from vllm.model_executor.model_loader import default_loader as dl_mod
    from vllm.model_executor.model_loader import weight_utils as wu_mod

    if getattr(wu_mod.safetensors_weights_iterator, "_qwen4_odirect", False):
        return "already armed"

    orig_iter = wu_mod.safetensors_weights_iterator
    orig_load_weights = dl_mod.DefaultModelLoader.load_weights

    @functools.wraps(orig_load_weights)
    def wrapped_load_weights(self, model, model_config):
        prev = getattr(_TLS, "model", None)
        _TLS.model = model
        try:
            return orig_load_weights(self, model, model_config)
        finally:
            _TLS.model = prev

    @functools.wraps(orig_iter)
    def wrapped_iter(
        hf_weights_files: list[str],
        use_tqdm_on_load: bool,
        safetensors_load_strategy: str | None = None,
        local_expert_ids: set[int] | None = None,
        *args,
        **kwargs,
    ):
        if safetensors_load_strategy not in (None, "odirect"):
            yield from orig_iter(
                hf_weights_files,
                use_tqdm_on_load,
                safetensors_load_strategy,
                local_expert_ids,
                *args,
                **kwargs,
            )
            return

        model = getattr(_TLS, "model", None)
        cls_name = type(model).__name__ if model is not None else ""
        # Only stream Qwen4 target models (which consume weights incrementally via AutoWeightsLoader).
        # Small draft models like DFlash2Qwen3ForCausalLM materialize `model_weights = dict(weights)`
        # before GPU copy, which requires immutable views from stock safe_open.
        if cls_name not in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"):
            yield from orig_iter(
                hf_weights_files,
                use_tqdm_on_load,
                safetensors_load_strategy,
                local_expert_ids,
                *args,
                **kwargs,
            )
            return

        skip_mtp, skip_visual, ple_disk_offload = _inspect_model_flags(model)
        sorted_files = sorted(hf_weights_files, key=wu_mod._natural_sort_key)
        dtype_map = _dtype_map()

        bufs: list = []
        buf_addrs: list[int] = []
        used_pinned = False
        try:
            import torch as _t_pin

            if _t_pin.cuda.is_available():
                cand = [
                    _t_pin.empty(WIN_SIZE, dtype=_t_pin.uint8, pin_memory=True),
                    _t_pin.empty(WIN_SIZE, dtype=_t_pin.uint8, pin_memory=True),
                ]
                if all(c.data_ptr() % ALIGN == 0 for c in cand):
                    bufs = cand
                    buf_addrs = [int(c.data_ptr()) for c in cand]
                    used_pinned = True
                else:
                    del cand
        except Exception:
            bufs = []
            buf_addrs = []
        if not bufs:
            bufs = [mmap.mmap(-1, WIN_SIZE), mmap.mmap(-1, WIN_SIZE)]
            buf_addrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in bufs]

        stats = {
            "odirect_shards": 0,
            "pure_ple_shards": 0,
            "fallback_shards": 0,
            "odirect_bytes": 0,
            "ple_mmap_tensors": 0,
            "skipped_tensors": 0,
        }
        t0 = time.perf_counter()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                for st_file in tqdm(
                    sorted_files,
                    desc="Loading safetensors checkpoint shards (O_DIRECT)",
                    disable=not wu_mod.enable_tqdm(use_tqdm_on_load),
                    bar_format=wu_mod._BAR_FORMAT,
                ):
                    try:
                        yield from iter_shard_odirect(
                            st_file,
                            bufs,
                            buf_addrs,
                            pool,
                            skip_mtp=skip_mtp,
                            skip_visual=skip_visual,
                            ple_disk_offload=ple_disk_offload,
                            should_skip=wu_mod.should_skip_weight,
                            local_expert_ids=local_expert_ids,
                            dtype_map=dtype_map,
                            stats=stats,
                        )
                        stats["odirect_shards"] += 1
                    except _ODirectUnsupported:
                        stats["fallback_shards"] += 1
                        yield from _fallback_safe_open(
                            st_file,
                            skip_mtp=skip_mtp,
                            skip_visual=skip_visual,
                            should_skip=wu_mod.should_skip_weight,
                            local_expert_ids=local_expert_ids,
                        )
        finally:
            if not used_pinned:
                for b in bufs:
                    try:
                        b.close()
                    except BufferError:
                        pass
            bufs.clear()
            if used_pinned:
                try:
                    import torch as _t_ec

                    _t_ec.cuda.empty_cache()
                except Exception:
                    pass
            _trim_heap()

        dt = max(time.perf_counter() - t0, 1e-6)
        gb = stats["odirect_bytes"] / 1e9
        cls_name = type(model).__name__ if model is not None else "unknown"
        print(
            f"qwen4: O_DIRECT load ({cls_name}) done in {dt:.2f}s "
            f"({gb:.2f} GB @ {gb / dt:.2f} GB/s, pinned={used_pinned}, "
            f"ple_disk={ple_disk_offload}, ple_mmap={stats['ple_mmap_tensors']}, "
            f"pure_ple_shards={stats['pure_ple_shards']}, skipped={stats['skipped_tensors']}, "
            f"fallback={stats['fallback_shards']})",
            flush=True,
        )

    wrapped_iter._qwen4_odirect = True
    dl_mod.DefaultModelLoader.load_weights = wrapped_load_weights
    wu_mod.safetensors_weights_iterator = wrapped_iter
    dl_mod.safetensors_weights_iterator = wrapped_iter
    print(
        f"qwen4: O_DIRECT safetensors loader armed (ring={WIN_SIZE >> 20} MiB x 2)",
        flush=True,
    )
    return "armed"

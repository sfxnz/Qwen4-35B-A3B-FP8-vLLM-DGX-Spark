"""AOT ELF object disk cache for vLLM CuTeDSL TVM-FFI warmup kernels.

Why this exists:
  `cutlass.base_dsl.compiler.CompileCallable._compile` (`cute.compile(...)`)
  unconditionally sets `kwargs["compile_only"] = True` and `kwargs["no_cache"] = True`,
  so `CUTE_DSL_CACHE_DIR` is never read or written by `cute.compile(...)` calls in
  `hc_down_silu.py` or `skinny_gemm.py`. Every container restart therefore re-runs
  all 53 CuTeDSL MLIR+LLVM+PTXAS compilations (~15.1 s on GB10 sm_121).

What this module does:
  Wraps `HcDownSiluGemm.compile` and `ShapeDynamicSkinnyGemm._compile` to cache
  each compiled TVM-FFI function as a self-contained ELF `.o` object file under
  `CUTE_DSL_CACHE_DIR` (e.g. `/cache/jit/cutedsl`) using the public CuTeDSL AOT
  APIs `compiled.export_to_c(path, function_name=...)` and
  `cute.runtime.load_module(path, enable_tvm_ffi=True)`.
  - Cold boot: compiles once and atomically persists `<kind>_<sha256>.o` (~30-55 KB).
  - Warm boot: loads each `.o` via LLVM JITLink in ~2.5 ms (~0.15 s total for 53 units).
  - Cache key includes: format version, host arch, GPU compute capability / CUTE_DSL_ARCH,
    cutlass + tvm_ffi versions, source file SHA-256s, and exact kernel parameters.
  - Any load/export error falls back cleanly to upstream `cute.compile(...)`.

Env:
  QWEN4_CUTEDSL_DISK_CACHE=1   (enable AOT `.o` disk cache; default 0 for A/B control)
  CUTE_DSL_CACHE_DIR=/cache/jit/cutedsl  (persistent cache directory)

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import platform
import uuid
from pathlib import Path
from typing import Any

ENV_FLAG = "QWEN4_CUTEDSL_DISK_CACHE"
ENV_CACHE_DIR = "CUTE_DSL_CACHE_DIR"
_CACHE_FORMAT_VERSION = "qwen4_cutedsl_aot_v1"
_ENTRY_SYMBOL = "qwen4_entry"

_STATS = {"hits": 0, "misses": 0, "errors": 0}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def get_cache_dir(env=None) -> Path | None:
    env = os.environ if env is None else env
    raw = (env.get(ENV_CACHE_DIR, "") or "").strip()
    if not raw:
        return None
    return Path(raw)


@functools.lru_cache(maxsize=64)
def _file_sha256(path_str: str) -> str:
    h = hashlib.sha256()
    with open(path_str, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def _toolchain_fingerprint() -> dict[str, Any]:
    cutlass_ver = "unknown"
    tvm_ffi_ver = "unknown"
    try:
        import cutlass
        cutlass_ver = getattr(cutlass, "__version__", "unknown")
    except Exception:
        pass
    try:
        import tvm_ffi
        tvm_ffi_ver = getattr(tvm_ffi, "__version__", "unknown")
    except Exception:
        pass

    arch = os.environ.get("CUTE_DSL_ARCH", "")
    if not arch:
        try:
            from vllm.platforms import current_platform
            cap = current_platform.get_device_capability()
            if cap is not None:
                arch = f"sm_{cap[0]}{cap[1]}"
        except Exception:
            pass
    if not arch:
        try:
            import torch
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability()
                arch = f"sm_{major}{minor}"
        except Exception:
            pass

    return {
        "fmt": _CACHE_FORMAT_VERSION,
        "machine": platform.machine(),
        "arch": arch or "unknown",
        "cutlass": str(cutlass_ver),
        "tvm_ffi": str(tvm_ffi_ver),
        "compiler_opt": os.environ.get("CUTE_DSL_COMPILER_OPT", ""),
    }


def _cache_path(cache_dir: Path, kind: str, payload: dict[str, Any]) -> Path:
    full = {"tc": _toolchain_fingerprint(), "kind": kind, "p": payload}
    digest = hashlib.sha256(
        json.dumps(full, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    return cache_dir / f"{kind}_{digest}.o"


def _try_load_cached(o_path: Path) -> Any | None:
    if not o_path.is_file():
        return None
    try:
        import cutlass.cute as cute
        mod = cute.runtime.load_module(str(o_path), enable_tvm_ffi=True)
        fn = getattr(mod, _ENTRY_SYMBOL)
        if not callable(fn):
            raise RuntimeError(f"loaded symbol {_ENTRY_SYMBOL} is not callable")
        _STATS["hits"] += 1
        return fn
    except Exception as exc:
        _STATS["errors"] += 1
        print(
            f"qwen4: CuTeDSL AOT cache reload failed for {o_path.name} ({exc!r}); recompiling",
            flush=True,
        )
        try:
            o_path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _try_save_cached(o_path: Path, compiled: Any) -> bool:
    if not hasattr(compiled, "export_to_c"):
        return False
    # Only cache positional-safe TVM-FFI callables that do not need Python pointer wrapping.
    exec_args = getattr(compiled, "execution_args", None)
    if getattr(exec_args, "has_pointer_address_arg_specs", False):
        return False
    tmp_path = o_path.with_name(f".{o_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.o")
    try:
        o_path.parent.mkdir(parents=True, exist_ok=True)
        compiled.export_to_c(str(tmp_path), function_name=_ENTRY_SYMBOL)
        os.replace(tmp_path, o_path)
        return True
    except Exception as exc:
        _STATS["errors"] += 1
        print(
            f"qwen4: CuTeDSL AOT cache export failed for {o_path.name} ({exc!r})",
            flush=True,
        )
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def install_hc_down_silu(module: Any | None = None) -> str:
    """Wrap HcDownSiluGemm.compile with AOT ELF `.o` disk caching."""
    if not enabled():
        return "off"
    cache_dir = get_cache_dir()
    if cache_dir is None:
        return "off (no CUTE_DSL_CACHE_DIR)"

    if module is None:
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl import hc_down_silu as module

    cls = module.HcDownSiluGemm
    if getattr(cls.compile, "_qwen4_cutedsl_cache", False):
        return "already armed"

    src_dir = Path(inspect.getfile(module)).resolve().parent
    src_hashes = {
        name: _file_sha256(str(src_dir / name))
        for name in ("hc_down_silu.py", "_hc_down_silu_fma.py", "_hc_down_silu_mma.py")
        if (src_dir / name).is_file()
    }
    orig_compile = cls.compile

    @functools.wraps(orig_compile)
    def wrapped_compile(self, compile_key) -> None:
        if compile_key in self._compiled:
            return
        payload = {
            "src": src_hashes,
            "rank": int(self.rank),
            "hc": int(self.hc),
            "k": int(self.k),
            "prefetch_pdl_weights": bool(self._prefetch_pdl_weights),
            "compile_key": list(compile_key),
        }
        o_path = _cache_path(cache_dir, "hc_down_silu", payload)
        cached = _try_load_cached(o_path)
        if cached is not None:
            self._compiled[compile_key] = cached
            return
        _STATS["misses"] += 1
        orig_compile(self, compile_key)
        compiled = self._compiled.get(compile_key)
        if compiled is not None:
            _try_save_cached(o_path, compiled)

    wrapped_compile._qwen4_cutedsl_cache = True
    cls.compile = wrapped_compile
    print(f"qwen4: CuTeDSL AOT disk cache armed for hc_down_silu (dir={cache_dir})", flush=True)
    return "armed"


def install_skinny_gemm(module: Any | None = None) -> str:
    """Wrap ShapeDynamicSkinnyGemm._compile with AOT ELF `.o` disk caching."""
    if not enabled():
        return "off"
    cache_dir = get_cache_dir()
    if cache_dir is None:
        return "off (no CUTE_DSL_CACHE_DIR)"

    if module is None:
        from vllm.model_executor.kernels.linear.cute_dsl import skinny_gemm as module

    cls = module.ShapeDynamicSkinnyGemm
    if getattr(cls._compile, "_qwen4_cutedsl_cache", False):
        return "already armed"

    src_dir = Path(inspect.getfile(module)).resolve().parent
    src_hashes = {
        name: _file_sha256(str(src_dir / name))
        for name in ("skinny_gemm.py", "_skinny_gemm.py")
        if (src_dir / name).is_file()
    }
    orig_compile = cls._compile

    @functools.wraps(orig_compile)
    def wrapped_compile(self, dtype, config, has_residual: bool) -> None:
        key = (dtype, config, has_residual)
        if key in self._compiled:
            return
        payload = {
            "src": src_hashes,
            "dtype": str(dtype),
            "num_rows": int(config.num_rows),
            "block_size": int(config.block_size),
            "outputs_per_block": int(config.outputs_per_block),
            "vector_width": int(config.vector_width),
            "k_unroll": int(config.k_unroll),
            "static_k": None if config.static_k is None else int(config.static_k),
            "has_residual": bool(has_residual),
            "use_pdl": bool(self._use_pdl()),
        }
        o_path = _cache_path(cache_dir, "skinny_gemm", payload)
        cached = _try_load_cached(o_path)
        if cached is not None:
            self._compiled[key] = cached
            return
        _STATS["misses"] += 1
        orig_compile(self, dtype, config, has_residual)
        compiled = self._compiled.get(key)
        if compiled is not None:
            _try_save_cached(o_path, compiled)

    wrapped_compile._qwen4_cutedsl_cache = True
    cls._compile = wrapped_compile
    print(f"qwen4: CuTeDSL AOT disk cache armed for skinny_gemm (dir={cache_dir})", flush=True)
    return "armed"


def install_warmup_summary(module: Any | None = None) -> str:
    """Wrap cutedsl_warmup to print AOT disk cache hit/miss summary after warmup."""
    if not enabled() or get_cache_dir() is None:
        return "off"
    if module is None:
        from vllm.model_executor.warmup import cutedsl_warmup as module
    if getattr(module.cutedsl_warmup, "_qwen4_cutedsl_summary", False):
        return "already armed"

    orig_warmup = module.cutedsl_warmup

    @functools.wraps(orig_warmup)
    def wrapped_warmup():
        h0, m0, e0 = _STATS["hits"], _STATS["misses"], _STATS["errors"]
        try:
            return orig_warmup()
        finally:
            dh = _STATS["hits"] - h0
            dm = _STATS["misses"] - m0
            de = _STATS["errors"] - e0
            print(
                f"qwen4: CuTeDSL AOT disk cache summary: hits={dh}, misses={dm}, errors={de}",
                flush=True,
            )

    wrapped_warmup._qwen4_cutedsl_summary = True
    module.cutedsl_warmup = wrapped_warmup
    return "armed"


def install() -> str:
    """Install all CuTeDSL AOT disk cache wrappers."""
    if not enabled():
        return "off"
    r1 = install_hc_down_silu()
    r2 = install_skinny_gemm()
    install_warmup_summary()
    return f"hc_down_silu={r1}, skinny_gemm={r2}"


def get_stats() -> dict[str, int]:
    return dict(_STATS)

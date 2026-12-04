# SPDX-License-Identifier: MIT
# Copyright (c) 2026 sfxnz
# Adapted from sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark
# (commit 98341aa4, MIT License) for single-node Qwen4-35B-A3B-FP8 on 1x DGX Spark.
"""CUDA-clean Fork-Zygote startup accelerator for vLLM on 1x DGX Spark.

Eliminates redundant cold Python/PyTorch/Triton/Transformers imports when APIServer
spawns EngineCore (and shares read-only pages via Linux CoW):
  1. Early in APIServer (before vllm.config or flashinfer open /dev/nvidia* fds),
     verifies 0 /dev/nvidia* fds exist in /proc/self/fd and starts a single CUDA-clean
     Python stdlib `multiprocessing.forkserver` preloaded with fork-clean modules
     (torch, triton, numpy, safetensors, tokenizers, transformers).
  2. Wraps `vllm.utils.system_utils.get_mp_context()` so APIServer forks EngineCore
     from the preloaded Zygote in ~20 ms instead of cold-spawning Python (~6-10 s).
  3. Falls back transparently to stock `spawn` if CUDA is already initialized, any
     /dev/nvidia* fd is open, or forkserver init fails.

Top-level imports are stdlib only.
Env: QWEN4_STARTUP_ZYGOTE=1 (default 0).
"""
from __future__ import annotations

import functools
import importlib.util
import multiprocessing as mp
import os
import sys
import threading
from pathlib import Path

ENV_FLAG = "QWEN4_STARTUP_ZYGOTE"

# Verified CUDA-clean modules (0 /dev/nvidia* fds). Never preload flashinfer or vllm.config.
FORK_CLEAN_PRELOAD = [
    "torch",
    "triton",
    "numpy",
    "safetensors",
    "tokenizers",
    "transformers",
]

_STATE = {
    "zygote_started": False,
    "disarmed": False,
}


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(ENV_FLAG, "0") or "0") == "1"


def nvidia_fds() -> list[str]:
    """Return any open /dev/nvidia* file descriptors in the current process."""
    found: list[str] = []
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return found
    for ent in fd_dir.iterdir():
        try:
            tgt = os.readlink(ent)
            if "/dev/nvidia" in tgt:
                found.append(tgt)
        except OSError:
            pass
    return found


def is_head_serve_argv(argv: list[str] | None = None) -> bool:
    """True only for the `vllm serve` entrypoint (not --headless, not build/test tools)."""
    args = sys.argv if argv is None else argv
    if not args:
        return False
    if "--headless" in args:
        return False
    prog = os.path.basename(args[0])
    if prog == "vllm" and "serve" in args[1:3]:
        return True
    if "vllm.entrypoints" in " ".join(args[:3]):
        return True
    return False


def _is_enginecore_process() -> bool:
    name = mp.current_process().name or ""
    return "EngineCore" in name


def arm_early(argv: list[str] | None = None, env=None) -> str:
    """Called at Python startup BEFORE vllm/flashinfer load; starts CUDA-clean forkserver."""
    if not enabled(env):
        return "off"
    if not is_head_serve_argv(argv):
        return "skip (not serve)"
    if _STATE["zygote_started"]:
        return "already armed"

    fds = nvidia_fds()
    if fds:
        _STATE["disarmed"] = True
        print(
            f"qwen4: startup zygote DISABLED -> parent holds NVIDIA fds ({fds[:3]})",
            flush=True,
        )
        return "disarmed"

    try:
        from multiprocessing import forkserver

        avail = [m for m in FORK_CLEAN_PRELOAD if importlib.util.find_spec(m) is not None]
        forkserver.set_forkserver_preload(avail)
        forkserver.ensure_running()
        _STATE["zygote_started"] = True
        print(
            f"qwen4: startup zygote armed (forkserver preloaded {len(avail)} CUDA-clean modules, 0 nvidia fds)",
            flush=True,
        )
        return "armed"
    except Exception as exc:
        _STATE["disarmed"] = True
        print(f"qwen4: startup zygote DISABLED -> forkserver init failed ({exc!r})", flush=True)
        return "disarmed"


def choose_mp_method(*, cuda_init: bool, active_threads: int, has_zygote: bool, in_enginecore: bool) -> str:
    if in_enginecore and (not cuda_init) and active_threads == 1 and not nvidia_fds():
        return "fork"
    if has_zygote:
        return "forkserver"
    return "spawn"


def install_mp_context_hook() -> str:
    """Wrap vllm.utils.system_utils.get_mp_context for CoW forkserver/fork launch."""
    if not enabled() or _STATE["disarmed"]:
        return "off"

    from vllm.utils import system_utils as su

    orig_get_mp = su.get_mp_context
    if getattr(orig_get_mp, "_qwen4_zygote", False):
        return "already armed"

    @functools.wraps(orig_get_mp)
    def wrapped_get_mp_context():
        if _STATE["disarmed"] or "--numa-bind" in sys.argv:
            return orig_get_mp()
        try:
            cuda_init = bool(su.cuda_is_initialized())
        except Exception:
            cuda_init = True
        method = choose_mp_method(
            cuda_init=cuda_init,
            active_threads=threading.active_count(),
            has_zygote=_STATE["zygote_started"],
            in_enginecore=_is_enginecore_process(),
        )
        if method == "spawn":
            return orig_get_mp()
        try:
            return mp.get_context(method)
        except Exception as exc:
            print(f"qwen4: startup zygote fallback -> spawn ({exc!r})", flush=True)
            return orig_get_mp()

    wrapped_get_mp_context._qwen4_zygote = True
    su.get_mp_context = wrapped_get_mp_context
    for mod_name in ("vllm.v1.engine.utils", "vllm.v1.executor.multiproc_executor"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "get_mp_context"):
            mod.get_mp_context = wrapped_get_mp_context
    return "armed"


def install_engine_utils_hook() -> str:
    if not enabled() or _STATE["disarmed"]:
        return "off"
    from vllm.utils import system_utils as su
    from vllm.v1.engine import utils as eu

    if hasattr(su, "get_mp_context") and getattr(su.get_mp_context, "_qwen4_zygote", False):
        eu.get_mp_context = su.get_mp_context
    return "armed"

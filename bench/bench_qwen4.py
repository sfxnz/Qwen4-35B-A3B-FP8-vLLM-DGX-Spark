#!/usr/bin/env python3
"""Inner-loop and outer-loop 6-metric benchmark for Qwen4-35B-A3B-FP8 on vLLM.

Standard library only. Tags every run with spark1 CPU load, GPU clocks,
MemAvailable, pswpout delta, and container unified-memory residency (warn-only;
never force-kills the server).

Measures all 6 core metrics:
  1. C1 decode (greedy prose, sampled prose think-off, sampled prose think-on,
     greedy code, greedy structured; median of >=6 reps with ms/round,
     tokens/round, acceptance rate, and tok/s via vLLM /metrics).
  2. CN aggregate decode (C4, C8, C16 distinct prompts).
  3. Cold prefill throughput (4K, 16K, 64K with verified cached_tokens == 0).
  4. Short-prompt TTFT (median ms over >=6 unique cold prompts).
  5. KV cache capacity (parsed from vLLM startup logs + swap-free MemAvailable).
  6. Cold startup time (from .run-state/last_launch.json).
"""

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Fixed deterministic prompt panels (16 distinct prompts per panel for C1..C16)
PROSE_PROMPTS = [
    "Explain, step by step, how TCP congestion control works, including slow start, congestion avoidance, fast retransmit, and fast recovery.",
    "Write a detailed essay about the history of marine chronometers and how solving the longitude problem transformed global navigation.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Explain write amplification, read amplification, compaction, and give a recommendation.",
    "Summarize the causes, unfolding events, and long-term economic consequences of the 1929 stock market crash in clear paragraphs.",
    "Write a short story of roughly 600 words about a lighthouse keeper on a remote island who discovers a weathered brass compass after a storm.",
    "Explain how modern out-of-order superscalar CPUs execute instructions, covering register renaming, reservation stations, reorder buffers, and speculative rollback.",
    "Describe the biology and ecological role of mycorrhizal fungal networks in temperate forests, including nutrient exchange and resilience to drought.",
    "Explain the architecture and trade-offs of Raft consensus, including leader election, log replication, safety invariants, and network partition handling.",
    "Write an informative overview of how lithium-ion batteries store and release energy, why capacity degrades over cycles, and how solid-state electrolytes differ.",
    "Compare virtual memory paging, huge pages, and copy-on-write fork semantics in modern Linux kernels, explaining TLB pressure and page fault costs.",
    "Describe how public-key infrastructure, X.509 certificates, TLS 1.3 handshakes, and forward secrecy protect web traffic against passive and active attackers.",
    "Explain the principles of aerodynamic lift, induced drag, boundary layer separation, and supercritical airfoils on commercial jetliners.",
    "Trace the evolution of relational query optimizers from System R dynamic programming to Cascades cost-based search and adaptive execution.",
    "Write a clear explanation of CRISPR-Cas9 gene editing, covering guide RNA targeting, double-strand breaks, NHEJ vs HDR repair, and base editing.",
    "Explain how modern GPU memory hierarchies work across registers, shared memory, L2 cache, and high-bandwidth memory, including warp occupancy and coalescing.",
    "Describe the engineering challenges of building deep-sea fiber optic cables, including optical repeaters, pressure armor, ship anchors, and fault localization.",
]

CODE_PROMPTS = [
    "Write a complete Python implementation of an O(1) LRU cache using a doubly linked list and hash map, with type annotations, docstrings, and unit tests.",
    "Write a complete Python implementation of a thread-safe token-bucket rate limiter supporting burst capacity, blocking acquire with timeout, and unit tests.",
    "Write a complete C++17 lock-free single-producer single-consumer ring buffer template with proper memory ordering (acquire/release) and a small test harness.",
    "Write a complete Rust implementation of a trie (prefix tree) supporting insert, exact lookup, prefix enumeration, and deletion, with unit tests.",
    "Write a complete Python implementation of Dijkstra's shortest path algorithm and A* search on a weighted grid with obstacles, including tests.",
    "Write a complete bash script that performs incremental tar.gz backups of a directory, validates archive integrity, rotates to keep the last 7 archives, and logs cleanly.",
    "Write a complete Python implementation of a deterministic JSON canonicalizer and streaming NDJSON validator using only the standard library, with tests.",
    "Write a complete Python implementation of a B+ tree supporting range scans, splits, and bulk verification tests.",
]

STRUCTURED_PROMPTS = [
    "Return a JSON object with a 'services' array of 14 realistic microservice entries. Each entry must have fields: name, language, port, replicas, cpu_millicores, memory_mib, health_path, and dependencies (array of strings). Output raw JSON only.",
    "Return a JSON object with a 'datasets' array of 14 benchmark dataset records. Each record must have id, domain, num_examples, license, metric, and description. Output raw JSON only.",
    "Return a JSON object with a 'nodes' array of 14 compute cluster node specifications. Each entry must have hostname, gpu_model, gpu_count, memory_gib, interconnect, rack, and status. Output raw JSON only.",
    "Return a JSON object with a 'migrations' array of 14 SQL schema migration entries. Each entry must have version, author, table, operation, reversible, and estimated_lock_ms. Output raw JSON only.",
    "Return a JSON object with an 'incidents' array of 14 synthetic postmortem summaries. Each entry must have id, severity, duration_minutes, root_cause_category, service, and action_items (array of 2 strings). Output raw JSON only.",
    "Return a JSON object with a 'packages' array of 14 open-source software dependency entries. Each entry must have name, version, spdx_license, category, transitive_deps, and security_audit_status. Output raw JSON only.",
]

MATH_THINK_PROMPTS = [
    "A store sells apples for $3 each and pears for $5 each. Maria buys 19 fruits total and spends $73. How many apples and how many pears did she buy? Show your work briefly and end with the exact counts.",
    "Find the number of positive integers less than 1000 that are divisible by 3 or 5, but not by 15. Give the exact integer answer.",
    "A train leaves Station A at 08:00 traveling at 72 km/h toward Station B, 360 km away. Another train leaves Station B at 09:00 traveling at 108 km/h toward Station A. At what exact time do they meet?",
]

FILLER_WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor "
    "violet candle forest mirror thunder copper meadow lantern glacier timber quartz "
    "horizon compass velvet anchor summit canyon orchard prism beacon cipher marble"
).split()


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def read_host_telemetry():
    out = {}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.gr,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
        out["gpu_clock_mhz"] = int(float(parts[0]))
        out["gpu_temp_c"] = int(float(parts[1])) if parts[1] not in ("N/A", "[N/A]") else None
        out["gpu_power_w"] = round(float(parts[2]), 1) if parts[2] not in ("N/A", "[N/A]") else None
    except Exception:
        out["gpu_clock_mhz"] = None
    try:
        r = subprocess.run(["systemctl", "is-active", "nvidia-lock-clocks.service"], capture_output=True, text=True, timeout=3)
        out["clock_lock_service"] = r.stdout.strip()
    except Exception:
        out["clock_lock_service"] = "unknown"
    try:
        loads = open("/proc/loadavg").read().split()[:3]
        out["loadavg"] = [float(x) for x in loads]
    except Exception:
        out["loadavg"] = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                out["mem_avail_gib"] = round(int(line.split()[1]) / 1048576.0, 3)
                break
    except Exception:
        out["mem_avail_gib"] = None
    try:
        for line in open("/proc/vmstat"):
            if line.startswith("pswpout "):
                out["pswpout"] = int(line.split()[1])
                break
    except Exception:
        out["pswpout"] = None
    return out


def probe_container_mem_gib(container_name):
    if not container_name:
        return None
    try:
        cid = subprocess.run(
            ["docker", "inspect", "-f", "{{.Id}}", container_name],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        if not cid:
            return None
        anon = 0
        for p in (
            f"/sys/fs/cgroup/system.slice/docker-{cid}.scope/memory.stat",
            f"/sys/fs/cgroup/docker/{cid}/memory.stat",
        ):
            if os.path.exists(p):
                for line in open(p):
                    if line.startswith("anon "):
                        anon = int(line.split()[1])
                        break
                break
        pids_raw = subprocess.run(
            ["docker", "top", container_name, "-eo", "pid"],
            capture_output=True, text=True, timeout=5,
        ).stdout.splitlines()[1:]
        pids = [p.strip() for p in pids_raw if p.strip().isdigit()]
        gpu = 0
        if pids:
            ns = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            ).stdout.splitlines()
            pid_set = set(pids)
            for line in ns:
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 2 and cols[0] in pid_set and cols[1].replace(".", "", 1).isdigit():
                    gpu += int(float(cols[1]) * 1048576)
        return round((anon + gpu) / (1024**3), 3)
    except Exception:
        return None


class MemMonitor(threading.Thread):
    """Warn-only unified-memory monitor. Never kills the server."""

    def __init__(self, container_name, interval_s=2.0):
        super().__init__(daemon=True)
        self.container_name = container_name
        self.interval_s = interval_s
        self.stop_ev = threading.Event()
        self.min_avail_gib = None
        self.peak_container_gib = None
        self.peak_load1 = None

    def run(self):
        while not self.stop_ev.wait(self.interval_s):
            t = read_host_telemetry()
            av = t.get("mem_avail_gib")
            if av is not None:
                self.min_avail_gib = av if self.min_avail_gib is None else min(self.min_avail_gib, av)
            la = t.get("loadavg")
            if la:
                self.peak_load1 = la[0] if self.peak_load1 is None else max(self.peak_load1, la[0])
            cm = probe_container_mem_gib(self.container_name)
            if cm is not None and cm > 0:
                self.peak_container_gib = cm if self.peak_container_gib is None else max(self.peak_container_gib, cm)


def scrape_spec_metrics(base_url):
    """Scrape vLLM Prometheus speculative decoding counters (exact metric names)."""
    metrics = {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0, "found": False}
    try:
        with urllib.request.urlopen(base_url + "/metrics", timeout=5) as r:
            text = r.read().decode("utf-8", "replace")
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            key, val_s = parts[0], parts[-1]
            metric_name = key.split("{", 1)[0]
            try:
                val = float(val_s)
            except ValueError:
                continue
            if metric_name in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_drafts"):
                metrics["drafts"] += val
                metrics["found"] = True
            elif metric_name in ("vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_draft_tokens"):
                metrics["draft_tokens"] += val
                metrics["found"] = True
            elif metric_name in ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_accepted_tokens"):
                metrics["accepted_tokens"] += val
                metrics["found"] = True
    except Exception:
        pass
    return metrics


def diff_spec(before, after):
    d_drafts = max(0.0, after["drafts"] - before["drafts"])
    d_dtoks = max(0.0, after["draft_tokens"] - before["draft_tokens"])
    d_acc = max(0.0, after["accepted_tokens"] - before["accepted_tokens"])
    if d_drafts <= 0:
        return {"rounds": 0, "tokens_per_round": 1.0, "acceptance_rate": None, "accepted_tokens": 0, "draft_tokens": 0}
    return {
        "rounds": int(round(d_drafts)),
        "tokens_per_round": round(1.0 + d_acc / d_drafts, 4),
        "acceptance_rate": round(d_acc / d_dtoks, 4) if d_dtoks > 0 else None,
        "accepted_tokens": int(round(d_acc)),
        "draft_tokens": int(round(d_dtoks)),
    }


def is_looping(text, n=8, thresh=0.5):
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(max(0, len(words) - n))]
    return len(grams) > 50 and (1.0 - len(set(grams)) / len(grams)) > thresh


class Client:
    def __init__(self, base_url, model):
        self.base = base_url.rstrip("/")
        self.model = model

    def get_json(self, path, timeout=10):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read())

    def tokenize_count(self, prompt_text):
        body = {"model": self.model, "prompt": prompt_text}
        req = urllib.request.Request(
            self.base + "/tokenize",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(json.loads(r.read())["count"])

    def chat(self, prompt, max_tokens, *, temperature=0.0, top_p=None, top_k=None, thinking=False, timeout=1800):
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if not thinking:
            body["reasoning_effort"] = "none"
        if top_p is not None and temperature > 0:
            body["top_p"] = top_p
        if top_k is not None and temperature > 0:
            body["top_k"] = top_k
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        t_first = None
        content_parts = []
        reason_parts = []
        usage = {}
        finish_reason = None
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    d = ch.get("delta") or {}
                    c = d.get("content") or ""
                    rc = d.get("reasoning_content") or d.get("reasoning") or ""
                    if c or rc:
                        if t_first is None:
                            t_first = time.monotonic()
                        if c:
                            content_parts.append(c)
                        if rc:
                            reason_parts.append(rc)
        t_end = time.monotonic()
        if t_first is None:
            t_first = t_end
        ct = usage.get("completion_tokens") or 0
        pt = usage.get("prompt_tokens") or 0
        pt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = pt_details.get("cached_tokens", 0) or 0
        decode_s = max(0.0, t_end - t_first)
        decode_tok_s = (ct - 1) / decode_s if ct > 1 and decode_s > 0 else None
        return {
            "ttft_s": t_first - t0,
            "decode_s": decode_s,
            "wall_s": t_end - t0,
            "t0": t0,
            "t_first": t_first,
            "t_end": t_end,
            "prompt_tokens": pt,
            "cached_tokens": cached_tokens,
            "completion_tokens": ct,
            "decode_tok_s": decode_tok_s,
            "finish_reason": finish_reason,
            "content": "".join(content_parts),
            "reasoning": "".join(reason_parts),
        }


def build_exact_cold_prompt(client, target_tokens, seed):
    """Build a unique prompt sized close to target_tokens using /tokenize."""
    rng = random.Random(seed)
    nonce = f"[cold-{seed}-{time.time_ns()}] "
    suffix = "\n\nReply with the single word: acknowledged."
    # Calibrate tokens per word with a 200-word sample
    sample_words = [rng.choice(FILLER_WORDS) for _ in range(200)]
    sample_text = nonce + " ".join(sample_words) + suffix
    try:
        sample_toks = client.tokenize_count(sample_text)
        overhead = client.tokenize_count(nonce + suffix)
        toks_per_word = max(0.5, (sample_toks - overhead) / 200.0)
    except Exception:
        overhead = 32
        toks_per_word = 1.05
    n_words = max(16, int((target_tokens - overhead - 20) / toks_per_word))
    words = [rng.choice(FILLER_WORDS) for _ in range(n_words)]
    text = nonce + " ".join(words) + suffix
    # One quick trim/extend pass to land within ~1% of target_tokens
    try:
        actual = client.tokenize_count(text)
        if actual > 0 and abs(actual - target_tokens) > max(64, int(0.02 * target_tokens)):
            n_words2 = max(16, int(n_words * (target_tokens - overhead - 20) / max(1, actual - overhead)))
            if n_words2 > len(words):
                words.extend(rng.choice(FILLER_WORDS) for _ in range(n_words2 - len(words)))
            else:
                words = words[:n_words2]
            text = nonce + " ".join(words) + suffix
    except Exception:
        pass
    return text


def run_c1_cell(client, base_url, name, prompts, *, reps, max_tokens, temperature, top_p=None, top_k=None, thinking=False):
    toks_s = []
    ms_rounds = []
    tprs = []
    accs = []
    comp_toks = []
    reasoning_lens = []
    flags = []
    run_nonce_base = int(time.time_ns() % 10_000_000)

    for i in range(reps):
        prompt = prompts[i % len(prompts)]
        # Keep deterministic prompt text so prefix cache can be avoided via unique tag ONLY if needed;
        # wait: for C1 decode, keep exact fixed prompt (no nonce) except repeat index if reps > len(prompts)
        if i >= len(prompts):
            prompt = f"Variant {i + 1} ({run_nonce_base}): " + prompt
        m0 = scrape_spec_metrics(base_url)
        r = client.chat(
            prompt, max_tokens,
            temperature=temperature, top_p=top_p, top_k=top_k, thinking=thinking,
        )
        m1 = scrape_spec_metrics(base_url)
        sd = diff_spec(m0, m1)
        if r["decode_tok_s"] is not None:
            toks_s.append(round(r["decode_tok_s"], 2))
        comp_toks.append(r["completion_tokens"])
        reasoning_lens.append(len(r["reasoning"]))
        if sd["rounds"] > 0 and r["decode_s"] > 0:
            ms_rounds.append(round(r["decode_s"] * 1000.0 / sd["rounds"], 2))
            tprs.append(sd["tokens_per_round"])
            if sd["acceptance_rate"] is not None:
                accs.append(sd["acceptance_rate"])
        elif r["completion_tokens"] > 1 and r["decode_s"] > 0:
            ms_rounds.append(round(r["decode_s"] * 1000.0 / (r["completion_tokens"] - 1), 2))
            tprs.append(1.0)
        full_txt = r["reasoning"] + "\n" + r["content"]
        if is_looping(full_txt):
            flags.append(f"LOOP:{name}#{i}")
        if r["completion_tokens"] < 16:
            flags.append(f"SHORT_OUT:{name}#{i}:{r['completion_tokens']}")

    out = {
        "tok_s_median": round(statistics.median(toks_s), 2) if toks_s else None,
        "tok_s_all": toks_s,
        "ms_per_round_median": round(statistics.median(ms_rounds), 2) if ms_rounds else None,
        "tokens_per_round_median": round(statistics.median(tprs), 3) if tprs else None,
        "acceptance_rate_median": round(statistics.median(accs), 4) if accs else None,
        "completion_tokens_median": int(statistics.median(comp_toks)) if comp_toks else 0,
        "reasoning_chars_median": int(statistics.median(reasoning_lens)) if reasoning_lens else 0,
        "reps": reps,
        "flags": flags,
    }
    log(
        f"[{name}] tok/s={out['tok_s_median']} ms/rnd={out['ms_per_round_median']} "
        f"tok/rnd={out['tokens_per_round_median']} acc={out['acceptance_rate_median']} "
        f"ct_med={out['completion_tokens_median']} all={toks_s}"
    )
    return out


def run_cn_cell(client, base_url, name, n, prompts, *, max_tokens, temperature, top_p=None, top_k=None, thinking=False):
    assert n <= len(prompts), f"Need at least {n} distinct prompts for C{n}"
    nonce = time.time_ns() % 1_000_000
    selected = [f"[stream-{i}-{nonce}] {prompts[i]}" for i in range(n)]
    m0 = scrape_spec_metrics(base_url)
    with ThreadPoolExecutor(max_workers=n) as ex:
        rs = list(
            ex.map(
                lambda p: client.chat(
                    p, max_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k, thinking=thinking,
                ),
                selected,
            )
        )
    m1 = scrape_spec_metrics(base_url)
    sd = diff_spec(m0, m1)
    total_ct = sum(r["completion_tokens"] for r in rs)
    wall_s = max(r["t_end"] for r in rs) - min(r["t0"] for r in rs)
    dec_span_s = max(r["t_end"] for r in rs) - min(r["t_first"] for r in rs)
    agg_wall = round(total_ct / wall_s, 2) if wall_s > 0 else None
    agg_dec = round(sum(max(0, r["completion_tokens"] - 1) for r in rs) / dec_span_s, 2) if dec_span_s > 0 else None
    per_stream = [round(r["decode_tok_s"] or 0.0, 2) for r in rs]
    # Approximate batch rounds = total draft calls / concurrency (vLLM counts per-seq drafts)
    ms_per_batch_round = round(dec_span_s * 1000.0 / (sd["rounds"] / n), 2) if sd["rounds"] > 0 and dec_span_s > 0 else None
    flags = []
    for i, r in enumerate(rs):
        if is_looping(r["reasoning"] + "\n" + r["content"]):
            flags.append(f"LOOP:{name}#{i}")
    out = {
        "concurrency": n,
        "agg_tok_s": agg_wall,
        "agg_decode_tok_s": agg_dec,
        "per_stream_median_tok_s": round(statistics.median(per_stream), 2) if per_stream else None,
        "per_stream_tok_s": per_stream,
        "tokens_per_round": sd["tokens_per_round"],
        "acceptance_rate": sd["acceptance_rate"],
        "ms_per_batch_round": ms_per_batch_round,
        "total_completion_tokens": total_ct,
        "wall_s": round(wall_s, 2),
        "flags": flags,
    }
    log(
        f"[{name}] C{n} agg={agg_wall} (dec={agg_dec}) per_stream_med={out['per_stream_median_tok_s']} "
        f"tok/rnd={sd['tokens_per_round']} acc={sd['acceptance_rate']} ms/brnd={ms_per_batch_round}"
    )
    return out


def run_ttft_short(client, reps=6):
    ttfts_ms = []
    cached_any = 0
    ptoks = []
    for i in range(reps):
        nonce = f"{time.time_ns()}-{i}"
        prompt = f"Request {nonce}: Reply with the single word ready."
        r = client.chat(prompt, max_tokens=4, temperature=0.0, thinking=False)
        ttfts_ms.append(round(r["ttft_s"] * 1000.0, 1))
        ptoks.append(r["prompt_tokens"])
        cached_any += r["cached_tokens"]
    out = {
        "median_ms": round(statistics.median(ttfts_ms), 1),
        "all_ms": ttfts_ms,
        "prompt_tokens_median": int(statistics.median(ptoks)),
        "cached_tokens_total": cached_any,
    }
    log(f"[ttft_short] median={out['median_ms']} ms all={ttfts_ms} cached={cached_any}")
    return out


def run_cold_prefill(client, lengths):
    res = {}
    flags = []
    for L in lengths:
        prompt = build_exact_cold_prompt(client, L, seed=1000 + L)
        r = client.chat(prompt, max_tokens=1, temperature=0.0, thinking=False)
        pt = r["prompt_tokens"]
        cached = r["cached_tokens"]
        ttft_s = r["ttft_s"]
        tps = round(pt / ttft_s, 1) if pt and ttft_s > 0 else None
        if cached > 0:
            flags.append(f"PREFILL_CACHE_HIT:{L}:{cached}")
        res[str(L)] = {
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "ttft_s": round(ttft_s, 3),
            "prefill_tok_s": tps,
        }
        log(f"[prefill_{L}] pt={pt} cached={cached} ttft={ttft_s:.3f}s tok/s={tps}")
    return res, flags


def parse_kv_capacity(container_name):
    out = {"kv_cache_tokens": None, "max_concurrency_line": None}
    if not container_name:
        return out
    try:
        logs = subprocess.run(["docker", "logs", container_name], capture_output=True, text=True, timeout=15)
        txt = (logs.stdout or "") + "\n" + (logs.stderr or "")
        m = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
        if m:
            out["kv_cache_tokens"] = int(m[-1].replace(",", ""))
        m2 = re.findall(r"Maximum concurrency for[^\n]+", txt)
        if m2:
            out["max_concurrency_line"] = m2[-1].strip()
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B-FP8 6-metric benchmark")
    ap.add_argument("--name", required=True, help="Unique run name for ledger")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--container", default="qwen4-vllm")
    ap.add_argument("--mode", choices=["inner", "full", "tap-check"], default="full")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--think-max-tokens", type=int, default=768)
    ap.add_argument("--concurrency", default="4,8,16")
    ap.add_argument("--prefill", default="4096,16384,65536")
    ap.add_argument("--ledger", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".run-state/ledger.jsonl"))
    ap.add_argument("--launch-state", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".run-state/last_launch.json"))
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    client = Client(args.base_url, args.model)
    # Verify health
    models = client.get_json("/v1/models")
    assert models.get("data"), "No models returned by /v1/models"

    host_pre = read_host_telemetry()
    mon = MemMonitor(args.container, interval_s=2.0)
    mon.start()

    flags = []
    record = {
        "name": args.name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "model": args.model,
        "notes": args.notes,
        "host_pre": host_pre,
        "kv_capacity": parse_kv_capacity(args.container),
    }
    if args.launch_state and os.path.exists(args.launch_state):
        try:
            record["launch"] = json.load(open(args.launch_state))
        except Exception:
            pass

    try:
        # Warm-up request (not measured)
        log("Warm-up request...")
        w = client.chat("Say hello in one sentence.", 24, temperature=0.0, thinking=False)
        log("Warm-up OK:", repr(w["content"][:80]))

        if args.mode == "tap-check":
            reps = min(args.reps, 3)
            record["c1_greedy_prose"] = run_c1_cell(
                client, args.base_url, "c1_greedy_prose", PROSE_PROMPTS,
                reps=reps, max_tokens=256, temperature=0.0, thinking=False,
            )
            record["c1_greedy_code"] = run_c1_cell(
                client, args.base_url, "c1_greedy_code", CODE_PROMPTS,
                reps=reps, max_tokens=256, temperature=0.0, thinking=False,
            )
            record["c1_greedy_math_think"] = run_c1_cell(
                client, args.base_url, "c1_greedy_math_think", MATH_THINK_PROMPTS,
                reps=reps, max_tokens=512, temperature=0.0, thinking=True,
            )
        elif args.mode == "inner":
            record["ttft_short"] = run_ttft_short(client, reps=args.reps)
            record["c1_greedy_prose"] = run_c1_cell(
                client, args.base_url, "c1_greedy_prose", PROSE_PROMPTS,
                reps=args.reps, max_tokens=args.max_tokens, temperature=0.0, thinking=False,
            )
            record["c1_greedy_code"] = run_c1_cell(
                client, args.base_url, "c1_greedy_code", CODE_PROMPTS,
                reps=args.reps, max_tokens=args.max_tokens, temperature=0.0, thinking=False,
            )
            for conc in [int(x) for x in args.concurrency.split(",") if x.strip()]:
                record[f"c{conc}_greedy_prose"] = run_cn_cell(
                    client, args.base_url, f"c{conc}_greedy_prose", conc, PROSE_PROMPTS,
                    max_tokens=args.max_tokens, temperature=0.0, thinking=False,
                )
            prefill_lens = [int(x) for x in args.prefill.split(",") if x.strip()]
            pf, pf_flags = run_cold_prefill(client, prefill_lens)
            record["cold_prefill"] = pf
            flags.extend(pf_flags)
        else:
            # Full 6-metric suite
            record["ttft_short"] = run_ttft_short(client, reps=args.reps)
            record["c1_greedy_prose"] = run_c1_cell(
                client, args.base_url, "c1_greedy_prose", PROSE_PROMPTS,
                reps=args.reps, max_tokens=args.max_tokens, temperature=0.0, thinking=False,
            )
            record["c1_sampled_prose_nothink"] = run_c1_cell(
                client, args.base_url, "c1_sampled_prose_nothink", PROSE_PROMPTS,
                reps=args.reps, max_tokens=args.max_tokens,
                temperature=1.0, top_p=0.95, top_k=20, thinking=False,
            )
            record["c1_sampled_prose_think"] = run_c1_cell(
                client, args.base_url, "c1_sampled_prose_think", PROSE_PROMPTS,
                reps=args.reps, max_tokens=args.think_max_tokens,
                temperature=1.0, top_p=0.95, top_k=20, thinking=True,
            )
            record["c1_greedy_code"] = run_c1_cell(
                client, args.base_url, "c1_greedy_code", CODE_PROMPTS,
                reps=args.reps, max_tokens=args.max_tokens, temperature=0.0, thinking=False,
            )
            record["c1_greedy_structured"] = run_c1_cell(
                client, args.base_url, "c1_greedy_structured", STRUCTURED_PROMPTS,
                reps=args.reps, max_tokens=args.max_tokens, temperature=0.0, thinking=False,
            )
            cn_list = [int(x) for x in args.concurrency.split(",") if x.strip()]
            record["cn_decode"] = {}
            for n in cn_list:
                cell = run_cn_cell(
                    client, args.base_url, f"c{n}_greedy_prose", n, PROSE_PROMPTS,
                    max_tokens=args.max_tokens, temperature=0.0, thinking=False,
                )
                record["cn_decode"][f"c{n}_greedy_prose"] = cell
                flags.extend(cell["flags"])
            # Also measure C4 sampled prose (think-off) for strict honesty comparison
            if 4 in cn_list:
                c4s = run_cn_cell(
                    client, args.base_url, "c4_sampled_prose_nothink", 4, PROSE_PROMPTS,
                    max_tokens=args.max_tokens, temperature=1.0, top_p=0.95, top_k=20, thinking=False,
                )
                record["cn_decode"]["c4_sampled_prose_nothink"] = c4s
                flags.extend(c4s["flags"])

            prefill_lens = [int(x) for x in args.prefill.split(",") if x.strip()]
            pf, pf_flags = run_cold_prefill(client, prefill_lens)
            record["cold_prefill"] = pf
            flags.extend(pf_flags)

        for k in ("c1_greedy_prose", "c1_sampled_prose_nothink", "c1_sampled_prose_think", "c1_greedy_code", "c1_greedy_structured", "c1_greedy_math_think", "c4_greedy_prose"):
            if k in record and isinstance(record[k], dict):
                flags.extend(record[k].get("flags", []))
        record["ok"] = True
    except Exception as e:
        record["ok"] = False
        record["error"] = repr(e)
        flags.append("REQ_FAIL")
        log("BENCH ERROR:", repr(e))
    finally:
        mon.stop_ev.set()
        mon.join(timeout=3)

    host_post = read_host_telemetry()
    pswpout_delta = None
    if host_pre.get("pswpout") is not None and host_post.get("pswpout") is not None:
        pswpout_delta = host_post["pswpout"] - host_pre["pswpout"]
        if pswpout_delta > 0:
            flags.append(f"SWAP_OUT:{pswpout_delta}")
    if mon.min_avail_gib is not None and mon.min_avail_gib < 10.0:
        flags.append(f"LOW_MEM:{mon.min_avail_gib}GiB")
    if mon.peak_load1 is not None and mon.peak_load1 > 6.0:
        flags.append(f"HOST_NOISY:load1={mon.peak_load1}")
    if host_post.get("clock_lock_service") != "active":
        flags.append(f"CLOCK_LOCK:{host_post.get('clock_lock_service')}")

    record["host_post"] = host_post
    record["pswpout_delta"] = pswpout_delta
    record["mem_min_avail_gib"] = mon.min_avail_gib
    record["container_mem_peak_gib"] = mon.peak_container_gib
    record["peak_load1"] = mon.peak_load1
    record["flags"] = sorted(set(flags))

    if args.ledger:
        os.makedirs(os.path.dirname(args.ledger), exist_ok=True)
        with open(args.ledger, "a") as f:
            f.write(json.dumps(record) + "\n")

    print("\n=== SUMMARY ===")
    print(json.dumps(record, indent=2))
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

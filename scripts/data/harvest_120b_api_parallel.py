#!/usr/bin/env python3
"""High-concurrency multi-stream parallel harvester across Nebius Token Factory and Baseten for 120B-Super-VL."""
from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import os
import random
import ssl
import threading
import time
from pathlib import Path
from typing import Any

SEEDS_DIR = Path(os.environ.get("TETHER_SEEDS_DIR", "seeds_120b"))
OUT_JSONL = SEEDS_DIR / "harvested_120b_api.jsonl"
STATS_JSON = SEEDS_DIR / "harvested_120b_api_stats.json"

_TLS_CTX = ssl.create_default_context()
_THREAD_LOCAL = threading.local()


def _get_conn(host: str) -> http.client.HTTPSConnection:
    conns = getattr(_THREAD_LOCAL, "conns", None)
    if conns is None:
        conns = {}
        _THREAD_LOCAL.conns = conns
    conn = conns.get(host)
    if conn is None:
        conn = http.client.HTTPSConnection(host, timeout=90, context=_TLS_CTX)
        conns[host] = conn
    return conn


def _reset_conn(host: str) -> None:
    conns = getattr(_THREAD_LOCAL, "conns", None)
    if conns and host in conns:
        try:
            conns[host].close()
        except Exception:
            pass
        del conns[host]


def _call_chat(
    provider: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    nebius_key: str,
    baseten_key: str,
) -> tuple[dict[str, str], dict[str, int]]:
    if provider == "nebius":
        host = "api.tokenfactory.nebius.com"
        path = "/v1/chat/completions"
        key = nebius_key
        body_dict: dict[str, Any] = {
            "model": "nvidia/Nemotron-3.5-Super-VL",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
    else:
        host = "inference.baseten.co"
        path = "/v1/chat/completions"
        key = baseten_key
        body_dict = {
            "model": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": True},
        }

    payload = json.dumps(body_dict).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Connection": "keep-alive",
        "User-Agent": "halo-harvester/1.0",
    }

    for attempt in range(7):
        try:
            conn = _get_conn(host)
            conn.request("POST", path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status == 200:
                data = json.loads(raw.decode("utf-8"))
                msg = data["choices"][0]["message"]
                rc = str(msg.get("reasoning_content") or "")
                ct = str(msg.get("content") or "")
                usage = data.get("usage") or {}
                u_out = {
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                }
                return {"role": "assistant", "content": ct, "reasoning_content": rc}, u_out
            if resp.status in (429, 500, 502, 503, 504):
                _reset_conn(host)
                wait_s = min(12.0, (0.6 * (1.7 ** attempt)) + random.uniform(0.05, 0.4))
                time.sleep(wait_s)
                continue
            _reset_conn(host)
            raise RuntimeError(f"{provider} HTTP {resp.status}: {raw[:200]!r}")
        except Exception:
            _reset_conn(host)
            if attempt == 6:
                raise
            time.sleep(min(8.0, 0.5 * (1.6 ** attempt) + random.uniform(0.05, 0.3)))
    raise RuntimeError(f"{provider} exhausted retries")


def _build_extra_procedural_seeds(existing_shas: set[str], target_count: int = 3600) -> list[dict[str, Any]]:
    topics = [
        ("code", "Implement a clean, typed Python module for {sub} including edge-case unit tests and time complexity notes."),
        ("agentic", "Available tools: {tools}. Given user request '{sub}', plan the steps and emit the exact JSON tool_calls object."),
        ("structured", "Produce a strict, schema-valid {fmt} specification for {sub} with field constraints and example records."),
        ("prose", "Write a clear technical architecture note analyzing trade-offs in {sub} under bursty production load."),
    ]
    subjects = [
        "sliding-window rate limiting across distributed API gateways",
        "append-only write-ahead log compaction with CRC32 checksums",
        "DAG task scheduling with bounded worker queues and cancellation",
        "MVCC snapshot isolation read views in an embedded key-value store",
        "consistent hashing ring rebalancing with virtual nodes",
        "adaptive batching for GPU inference micro-queues",
        "zero-copy ring buffer framing over non-blocking sockets",
        "schema migration planning with backward-compatible dual reads",
        "multi-tenant quota accounting with hierarchical token buckets",
        "columnar dictionary encoding and run-length compression",
        "idempotent webhook delivery with exponential backoff queues",
        "vector index IVF-PQ coarse centroid routing and reranking",
        "streaming JSONL aggregation with bounded memory watermarks",
        "connection pool health probing and circuit-breaker half-open states",
        "Kubernetes PodDisruptionBudget-aware rolling canary rollouts",
        "B-tree page split and sibling pointer latch coupling",
        "LRU-K page cache eviction with scan-resistance counters",
        "OpenTelemetry trace context propagation across async RPCs",
        "PostgreSQL partitioned ledger reconciliation queries",
        "deterministic simulation testing for consensus heartbeats",
    ]
    tool_sets = [
        '[{"name":"search_logs","params":["service","window_m"]},{"name":"get_metrics","params":["expr"]},{"name":"update_scale","params":["replicas"]}]',
        '[{"name":"run_sql","params":["query"]},{"name":"describe_table","params":["table"]},{"name":"export_report","params":["format"]}]',
        '[{"name":"list_files","params":["dir"]},{"name":"read_span","params":["path","start","end"]},{"name":"run_pytest","params":["target"]}]',
        '[{"name":"fetch_schema","params":["endpoint"]},{"name":"validate_payload","params":["doc"]},{"name":"submit_job","params":["spec"]}]',
    ]
    formats = ["JSON Schema (Draft 2020-12)", "PostgreSQL DDL + Indexes", "OpenAPI 3.1 YAML", "Kubernetes Manifest YAML"]
    modifiers = [
        "Assume p99 latency budget is 15 ms and memory ceiling is 2 GiB.",
        "Support graceful degradation when one upstream shard is slow.",
        "Include explicit invariants, error codes, and boundary checks.",
        "Optimize for minimal allocations and predictable tail latency.",
        "Ensure deterministic ordering and idempotent retries on timeout.",
        "Handle UTF-8 payloads, empty inputs, and maximum batch boundaries.",
        "Document throughput bottlenecks and concrete capacity formulas.",
        "Provide concise, directly usable output without placeholders.",
        "Cover cold-start warmup, steady-state throughput, and backpressure.",
    ]

    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < target_count:
        dom, tmpl = topics[idx % len(topics)]
        sub = subjects[(idx // 4) % len(subjects)]
        mod = modifiers[(idx // 80) % len(modifiers)]
        tools = tool_sets[(idx // 16) % len(tool_sets)]
        fmt = formats[(idx // 12) % len(formats)]
        variant = f"Case #{idx + 1}: {mod}"
        prompt = tmpl.format(sub=sub, tools=tools, fmt=fmt) + " " + variant
        sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        idx += 1
        if sha in existing_shas:
            continue
        existing_shas.add(sha)
        out.append({"prompt": prompt, "domain": dom, "sha256": sha, "num_turns": 1})
    return out


def main() -> None:
    nebius_key = os.environ.get("NEBIUS_API_KEY", "")
    baseten_key = os.environ.get("BASETEN_API_KEY", "")
    assert nebius_key and baseten_key, "Both NEBIUS_API_KEY and BASETEN_API_KEY are required"

    done_shas: set[str] = set(json.loads((SEEDS_DIR / "existing_shas.json").read_text(encoding="utf-8")))
    if OUT_JSONL.is_file():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_shas.add(json.loads(line).get("prompt_sha256", ""))
                except Exception:
                    pass

    tasks: list[dict[str, Any]] = []
    for line in (SEEDS_DIR / "seed_multidomain_prompts.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        it = json.loads(line)
        if it["sha256"] not in done_shas:
            done_shas.add(it["sha256"])
            tasks.append({"user_turns": [it["prompt"]], "domain": it.get("domain", "prose"), "sha256": it["sha256"]})

    for line in (SEEDS_DIR / "seed_multiturn_longctx.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        it = json.loads(line)
        if it["sha256"] not in done_shas:
            done_shas.add(it["sha256"])
            tasks.append({"user_turns": list(it["user_turns"]), "domain": it.get("domain", "prose"), "sha256": it["sha256"]})

    extra_single = _build_extra_procedural_seeds(done_shas, target_count=3600)
    for it in extra_single:
        tasks.append({"user_turns": [it["prompt"]], "domain": it["domain"], "sha256": it["sha256"]})

    print(f"Total unharvested tasks queued: {len(tasks)}", flush=True)

    write_lock = threading.Lock()
    stats: dict[str, Any] = {
        "started_at": time.time(),
        "total_queued": len(tasks),
        "completed_conversations": 0,
        "failed_conversations": 0,
        "nebius": {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0},
        "baseten": {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0},
    }

    out_f = OUT_JSONL.open("a", encoding="utf-8")

    def run_task(provider: str, item: dict[str, Any]) -> None:
        msgs: list[dict[str, str]] = []
        turns = item["user_turns"]
        max_tok = 640 if len(turns) == 1 else 416
        try:
            for u_text in turns:
                msgs.append({"role": "user", "content": u_text, "reasoning_content": ""})
                api_msgs = []
                for m in msgs:
                    if m["role"] == "user":
                        api_msgs.append({"role": "user", "content": m["content"]})
                    else:
                        api_msgs.append({"role": "assistant", "content": m["content"] or m["reasoning_content"]})
                asst, u_info = _call_chat(provider, api_msgs, max_tok, nebius_key, baseten_key)
                if not (asst["content"].strip() or asst["reasoning_content"].strip()):
                    raise RuntimeError("Empty completion")
                msgs.append(asst)
                with write_lock:
                    stats[provider]["requests"] += 1
                    stats[provider]["prompt_tokens"] += u_info["prompt_tokens"]
                    stats[provider]["completion_tokens"] += u_info["completion_tokens"]

            rec = {
                "messages": msgs,
                "domain": item["domain"],
                "prompt_sha256": item["sha256"],
                "provider": provider,
            }
            line_s = json.dumps(rec) + "\n"
            with write_lock:
                out_f.write(line_s)
                stats["completed_conversations"] += 1
                done_n = stats["completed_conversations"]
                if done_n % 100 == 0:
                    out_f.flush()
                    elapsed = max(0.001, time.time() - stats["started_at"])
                    tot_out = stats["nebius"]["completion_tokens"] + stats["baseten"]["completion_tokens"]
                    stats["elapsed_s"] = round(elapsed, 1)
                    stats["aggregate_completion_tok_per_s"] = round(tot_out / elapsed, 1)
                    STATS_JSON.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
                    print(
                        f"[{done_n}/{stats['total_queued']}] elapsed={elapsed:.1f}s | "
                        f"out_tok/s={tot_out/elapsed:.1f} | "
                        f"nebius_reqs={stats['nebius']['requests']} ({stats['nebius']['completion_tokens']:,} tok) | "
                        f"baseten_reqs={stats['baseten']['requests']} ({stats['baseten']['completion_tokens']:,} tok)",
                        flush=True,
                    )
        except Exception as exc:
            with write_lock:
                stats["failed_conversations"] += 1
                if stats["failed_conversations"] <= 20:
                    print(f"[{provider}] task error: {exc!r}", flush=True)

    # Split tasks ~85% to Nebius (96 concurrent streams, 1000 RPM / 2M TPM) and ~15% to Baseten (18 concurrent streams, 120 RPM / 500k TPM)
    nebius_tasks = [t for i, t in enumerate(tasks) if (i % 7) != 0]
    baseten_tasks = [t for i, t in enumerate(tasks) if (i % 7) == 0]
    print(f"Dispatching {len(nebius_tasks)} tasks across 96 Nebius streams + {len(baseten_tasks)} tasks across 18 Baseten streams...", flush=True)

    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=96) as neb_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=18) as base_pool,
    ):
        futs = [neb_pool.submit(run_task, "nebius", t) for t in nebius_tasks]
        futs.extend(base_pool.submit(run_task, "baseten", t) for t in baseten_tasks)
        concurrent.futures.wait(futs)

    out_f.flush()
    out_f.close()
    elapsed = max(0.001, time.time() - stats["started_at"])
    tot_out = stats["nebius"]["completion_tokens"] + stats["baseten"]["completion_tokens"]
    stats["elapsed_s"] = round(elapsed, 1)
    stats["aggregate_completion_tok_per_s"] = round(tot_out / elapsed, 1)
    STATS_JSON.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("HARVEST_API_PARALLEL_COMPLETE:", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()

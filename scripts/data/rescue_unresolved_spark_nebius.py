#!/usr/bin/env python3
"""
Rescue genuinely hard 9-subject items (unresolved_hard.jsonl: omni_math_hard, math_hard,
supergpqa_stem, world_physics, coding_hard, etc.) using `meta-models/muse-spark-open` (816B-A42B)
on Nebius Token Factory, strictly verified with self_distill/verifiers.py!

Run via:
  ~/.local/bin/halo-exec python3 scripts/data/rescue_unresolved_spark_nebius.py \
      --input /Users/avifenesh/projects/halo-hq/self_distill/data/arranged/unresolved_hard.jsonl \
      --out   /Users/avifenesh/projects/halo-hq/self_distill/data/arranged/spark_rescued_hard.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

SELF_DISTILL_DIR = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill")
sys.path.insert(0, str(SELF_DISTILL_DIR))
import verifiers  # noqa: E402

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_MODEL = "meta-models/muse-spark-open"


def call_nebius(
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_s: int = 180,
    max_retries: int = 3,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")

    last_err = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            NEBIUS_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8")), None
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (2 ** attempt))
                continue
            return None, last_err
        except Exception as e:
            last_err = str(e)
            time.sleep(2.0 * (2 ** attempt))
    return None, last_err


def has_garbled_tokens(text: str) -> bool:
    if "\ufffd" in text:
        return True
    for bad in ("<|start|>", "<|eot|>", "<|end_of_text|>", "<|eom|>", "<|message|>"):
        if bad in text:
            return True
    return False


def format_muse_completion(reasoning: str, content: str) -> str:
    r = (reasoning or "").strip()
    c = (content or "").strip()
    if r:
        return f" to=self<|message|>{r}<|eom|><|start|>assistant to=user<|message|>{c}<|eot|>"
    return f" to=user<|message|>{c}<|eot|>"


def load_pool_lookup() -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    data_dir = SELF_DISTILL_DIR / "data"
    for p in sorted(data_dir.glob("train*.jsonl")):
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if "id" in r and "prompt" in r and ("verifier_type" in r or "verifier" in r):
                    lookup[r["id"]] = r
        except Exception:
            continue
    return lookup


def load_done_ids(paths: List[pathlib.Path]) -> Set[str]:
    done: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Rescue unresolved_hard.jsonl via meta-models/muse-spark-open on Nebius")
    parser.add_argument("--input", type=str, default=str(SELF_DISTILL_DIR / "data/arranged/unresolved_hard.jsonl"))
    parser.add_argument("--out", type=str, default=str(SELF_DISTILL_DIR / "data/arranged/spark_rescued_hard.jsonl"))
    parser.add_argument("--failed-out", type=str, default="")
    parser.add_argument("--stats-out", type=str, default="")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=3072)
    args = parser.parse_args()

    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY not found in environment (run via ~/.local/bin/halo-exec)")

    in_path = pathlib.Path(args.input)
    out_path = pathlib.Path(args.out)
    failed_path = pathlib.Path(args.failed_out) if args.failed_out else out_path.with_name(out_path.stem + "_failed.jsonl")
    stats_path = pathlib.Path(args.stats_out) if args.stats_out else out_path.with_name(out_path.stem + "_stats.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lookup = load_pool_lookup()
    raw_rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = []
    seen_ids: Set[str] = set()
    for r in raw_rows:
        rid = r.get("id")
        if not rid or rid in seen_ids or rid not in lookup:
            continue
        seen_ids.add(rid)
        items.append(lookup[rid])

    if args.limit > 0:
        items = items[: args.limit]

    done_ids = load_done_ids([out_path, failed_path])
    todo = [it for it in items if it["id"] not in done_ids]
    print(
        f"[spark-hard] model={args.model} hydrated={len(items)}/{len(raw_rows)} already_done={len(items) - len(todo)} remaining={len(todo)}",
        flush=True,
    )

    lock = threading.Lock()
    usage_totals = Counter()
    axis_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"verified": 0, "failed": 0, "api_err": 0})
    n_verified = 0
    n_failed = 0
    n_api_err = 0
    t0 = time.perf_counter()

    def process_one(item: Dict[str, Any]) -> Tuple[str, Dict[str, Any], Dict[str, int]]:
        resp, err = call_nebius(
            api_key=api_key,
            model=args.model,
            prompt=item["prompt"],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        if err or not resp:
            return "api_err", {"id": item["id"], "axis": item.get("axis"), "error": err or "empty_resp"}, {}

        u = resp.get("usage") or {}
        u_counts = {
            "prompt_tokens": int(u.get("prompt_tokens") or 0),
            "completion_tokens": int(u.get("completion_tokens") or 0),
            "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            "requests": 1,
        }
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""

        if not content.strip() or has_garbled_tokens(reasoning) or has_garbled_tokens(content):
            return "failed", {"id": item["id"], "axis": item.get("axis"), "reason": "empty_or_garbled"}, u_counts

        vres = verifiers.verify_item(item, content)
        if not vres.get("passed"):
            return (
                "failed",
                {"id": item["id"], "axis": item.get("axis"), "reason": vres.get("reason", "failed")},
                u_counts,
            )

        raw_comp = format_muse_completion(reasoning, content)
        out_row = {
            "id": item["id"],
            "axis": item.get("axis", "unknown"),
            "effort": "medium",
            "prompt": item["prompt"],
            "raw_completion": raw_comp,
            "origin": "muse_spark_open_rescue",
            "teacher_model": args.model,
            "teacher_provider": "nebius_token_factory",
            "teacher_source": "muse_spark_open_hard_rescue",
        }
        return "verified", out_row, u_counts

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, it) for it in todo]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            status, rec, u_counts = fut.result()
            with lock:
                for k, v in u_counts.items():
                    usage_totals[k] += v
                ax = rec.get("axis") or "unknown"
                if status == "verified":
                    n_verified += 1
                    axis_stats[ax]["verified"] += 1
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                elif status == "failed":
                    n_failed += 1
                    axis_stats[ax]["failed"] += 1
                    with failed_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    n_api_err += 1
                    axis_stats[ax]["api_err"] += 1
                    with failed_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if idx % 10 == 0 or idx == len(todo):
                    dt = time.perf_counter() - t0
                    rate = 100.0 * n_verified / max(1, n_verified + n_failed + n_api_err)
                    print(
                        f"[{idx:3d}/{len(todo)}] verified={n_verified} failed={n_failed} api_err={n_api_err} "
                        f"({rate:.1f}% rescue) | comp_tok={usage_totals['completion_tokens']:,} dt={dt:.1f}s",
                        flush=True,
                    )

    stats = {
        "model": args.model,
        "provider": "nebius_token_factory",
        "input": str(in_path),
        "out": str(out_path),
        "processed_this_run": len(todo),
        "verified_this_run": n_verified,
        "failed_this_run": n_failed,
        "api_err_this_run": n_api_err,
        "rescue_rate_pct": round(100.0 * n_verified / max(1, n_verified + n_failed + n_api_err), 2),
        "usage": dict(usage_totals),
        "by_axis": dict(axis_stats),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("\n=== SPARK-HARD RESCUE SUMMARY ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

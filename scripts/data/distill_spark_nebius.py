#!/usr/bin/env python3
"""
Bigger-Brother Teacher Distillation via Nebius Token Factory (`meta-models/muse-spark-open`, 816B-A42B).

Rescues hard multi-hop SpliceMem items where 30B Muse-Glimmer failed (and generates verified 816B teachers
for 6-10 block v2 real Wikipedia multi-hop items) in exact Muse-Glimmer native recipient format:
    " to=self<|message|>{reasoning}<|eom|><|start|>assistant to=user<|message|>{content}<|eot|>"

Run via:
  ~/.local/bin/halo-exec python3 scripts/data/distill_spark_nebius.py \
      --input /Users/avifenesh/projects/halo-hq/self_distill/data/splicemem/train_failed_teachers.jsonl \
      --out   /Users/avifenesh/projects/halo-hq/self_distill/data/splicemem/train_spark_rescued_v1.jsonl \
      --failed-out /Users/avifenesh/projects/halo-hq/self_distill/data/splicemem/train_spark_rescued_v1_failed.jsonl \
      --stats-out  /Users/avifenesh/projects/halo-hq/self_distill/data/splicemem/train_spark_rescued_v1_stats.json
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

# Reuse exact SYSTEM_PREFIX and verify_item from the official SpliceMem evaluator!
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
from eval_splicemem_benchmark import SYSTEM_PREFIX, verify_item  # noqa: E402

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_MODEL = "meta-models/muse-spark-open"
SYSTEM_MSG = (
    "You are a precise memory-reading assistant. Read all memory blocks carefully, "
    "keep your internal reasoning concise (under 250 words), and output ONLY the exact concise answer inside \\boxed{...}."
)


def call_nebius(
    api_key: str,
    model: str,
    user_content: str,
    temperature: float,
    max_tokens: int,
    timeout_s: int = 120,
    max_retries: int = 3,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": user_content},
        ],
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
    parser = argparse.ArgumentParser(description="Distill hard SpliceMem items with meta-models/muse-spark-open on Nebius Token Factory")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--raw-lookup", type=str, default="", help="Optional raw JSONL to hydrate missing blocks/question by id")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--failed-out", type=str, default="")
    parser.add_argument("--stats-out", type=str, default="")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--pillars", type=str, default="", help="Optional comma-separated pillar filter")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--teacher-source", type=str, default="muse_spark_open_rescue")
    args = parser.parse_args()

    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY not found in environment (run via ~/.local/bin/halo-exec)")

    in_path = pathlib.Path(args.input)
    out_path = pathlib.Path(args.out)
    failed_path = pathlib.Path(args.failed_out) if args.failed_out else out_path.with_name(out_path.stem + "_failed.jsonl")
    stats_path = pathlib.Path(args.stats_out) if args.stats_out else out_path.with_name(out_path.stem + "_stats.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.raw_lookup:
        lookup = {
            r["id"]: r
            for r in (json.loads(l) for l in pathlib.Path(args.raw_lookup).read_text(encoding="utf-8").splitlines() if l.strip())
        }
        hydrated = []
        for r in rows:
            if "blocks" in r and "question" in r:
                hydrated.append(r)
            elif r["id"] in lookup:
                hydrated.append(lookup[r["id"]])
        rows = hydrated
    if args.pillars:
        allowed = {x.strip() for x in args.pillars.split(",") if x.strip()}
        rows = [r for r in rows if r.get("pillar") in allowed]
    if args.limit > 0:
        rows = rows[: args.limit]

    done_ids = load_done_ids([out_path, failed_path])
    todo = [r for r in rows if r["id"] not in done_ids]
    print(
        f"[spark-nebius] model={args.model} input={len(rows)} already_done={len(rows) - len(todo)} remaining={len(todo)} workers={args.workers}",
        flush=True,
    )

    lock = threading.Lock()
    usage_totals = Counter()
    pillar_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"verified": 0, "failed": 0, "api_err": 0})
    n_verified = 0
    n_failed = 0
    n_api_err = 0
    t0 = time.perf_counter()

    def process_one(item: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], Dict[str, int], str]:
        user_content = "Here are independently stored memory blocks:\n\n" + "\n".join(item["blocks"]) + f"\nQuestion: {item['question']}"
        resp, err = call_nebius(
            api_key=api_key,
            model=args.model,
            user_content=user_content,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        if err or not resp:
            return "api_err", {"id": item["id"], "pillar": item.get("pillar"), "error": err or "empty_resp"}, {}, ""

        u = resp.get("usage") or {}
        u_counts = {
            "prompt_tokens": int(u.get("prompt_tokens") or 0),
            "completion_tokens": int(u.get("completion_tokens") or 0),
            "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or u.get("prompt_cache_hit_tokens") or 0),
            "reasoning_tokens": int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0),
            "requests": 1,
        }

        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        finish_reason = choice.get("finish_reason") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        content = msg.get("content") or ""

        if not content.strip():
            return "failed", {"id": item["id"], "pillar": item.get("pillar"), "reason": "empty_content", "finish_reason": finish_reason}, u_counts, ""
        if has_garbled_tokens(reasoning) or has_garbled_tokens(content):
            return "failed", {"id": item["id"], "pillar": item.get("pillar"), "reason": "garbled_tokens"}, u_counts, ""
        if finish_reason != "stop" and "\\boxed{" not in content:
            return "failed", {"id": item["id"], "pillar": item.get("pillar"), "reason": f"truncated_{finish_reason}"}, u_counts, ""

        raw_comp = format_muse_completion(reasoning, content)
        ok, pred = verify_item(item, raw_comp)
        if not ok:
            return (
                "failed",
                {
                    "id": item["id"],
                    "pillar": item.get("pillar"),
                    "gold": item.get("gold"),
                    "pred": pred,
                    "reason": "wrong_answer",
                },
                u_counts,
                pred,
            )

        out_row = dict(item)
        out_row["prefix"] = SYSTEM_PREFIX
        out_row["raw_completion"] = raw_comp
        out_row["teacher_pred"] = pred
        out_row["teacher_model"] = args.model
        out_row["teacher_provider"] = "nebius_token_factory"
        out_row["teacher_source"] = args.teacher_source
        return "verified", out_row, u_counts, pred

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, it) for it in todo]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            status, rec, u_counts, _ = fut.result()
            with lock:
                for k, v in u_counts.items():
                    usage_totals[k] += v
                pil = (rec or {}).get("pillar") or "unknown"
                if status == "verified":
                    n_verified += 1
                    pillar_stats[pil]["verified"] += 1
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                elif status == "failed":
                    n_failed += 1
                    pillar_stats[pil]["failed"] += 1
                    with failed_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    n_api_err += 1
                    pillar_stats[pil]["api_err"] += 1
                    with failed_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if idx % 10 == 0 or idx == len(todo):
                    dt = time.perf_counter() - t0
                    rate = 100.0 * n_verified / max(1, n_verified + n_failed + n_api_err)
                    print(
                        f"[{idx:3d}/{len(todo)}] verified={n_verified} failed={n_failed} api_err={n_api_err} "
                        f"({rate:.1f}% rescue) | prompt_tok={usage_totals['prompt_tokens']:,} "
                        f"comp_tok={usage_totals['completion_tokens']:,} dt={dt:.1f}s",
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
        "by_pillar": dict(pillar_stats),
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("\n=== SPARK-NEBIUS DISTILL SUMMARY ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()

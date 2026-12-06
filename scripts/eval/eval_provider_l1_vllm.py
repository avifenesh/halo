#!/usr/bin/env python3
"""
Unified Two-Tier SpliceMem L1 Evaluation via Halo vLLM 0.32.0 for Meta Model-Card Short-Prompt Suites.

In Unified Two-Tier SpliceMem, active prompts/turns <= 2,048 tokens (matching Muse-Glimmer-30B's
native sliding_window=2048) execute directly in L1 Full 52L SWA+RoPE, while pre-encoded long-term
documents & archived multi-turn history (> 2,048 tokens) run in 4.0x-compressed L2 13L-NoPE Splice.

Uses the EXACT SAME dataset loaders and deterministic official verifiers as
`scripts/eval/eval_provider_benchmarks_splice.py` under Meta's official High Reasoning protocol
(Reasoning strength: high, temp=1.0, top_p=0.95, top_k=64, 32K gen budget on AIME/GPQA, 16K on IFBench/MMMU Pro).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import pathlib
import sys
import time
from typing import Any, Dict, List

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_provider_benchmarks_splice import (
    load_suite_items,
    parse_glimmer_completion,
    score_suite_records,
)


def pil_to_data_url(im) -> str:
    buf = io.BytesIO()
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    im.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_messages(suite: str, item: Dict[str, Any], reasoning_effort: str) -> List[Dict[str, Any]]:
    sys_msg = {
        "role": "system",
        "content": f"You are a helpful AI assistant.\nReasoning strength: {reasoning_effort}.",
    }
    if suite == "mmmu_pro" and item.get("images"):
        parts: List[Dict[str, Any]] = []
        for _, im in item["images"]:
            parts.append({"type": "image_url", "image_url": {"url": pil_to_data_url(im)}})
        parts.append({"type": "text", "text": item["prompt"]})
        user_msg = {"role": "user", "content": parts}
    else:
        user_msg = {"role": "user", "content": item["prompt"]}
    return [sys_msg, user_msg]


async def eval_suite_vllm(args: argparse.Namespace) -> None:
    endpoints = [e.strip().rstrip("/") for e in args.endpoints.split(",") if e.strip()]
    all_items = load_suite_items(args.suite)
    if args.smoke_n > 0:
        all_items = all_items[: args.smoke_n]

    out_jsonl = pathlib.Path(args.out_jsonl or (args.out + ".jsonl"))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: Dict[int, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["idx"]] = r

    todo = [it for it in all_items if it["idx"] not in done]
    print(
        f"[{args.suite} L1-vLLM] total={len(all_items)} done={len(done)} todo={len(todo)} "
        f"endpoints={len(endpoints)} concurrency={args.concurrency} max_tokens={args.max_tokens}",
        flush=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    t0 = time.perf_counter()
    completed_now = 0

    async def run_one(client: httpx.AsyncClient, pos: int, item: Dict[str, Any]) -> None:
        nonlocal completed_now
        ep = endpoints[pos % len(endpoints)]
        msgs = build_messages(args.suite, item, args.reasoning_effort)
        payload: Dict[str, Any] = {
            "model": args.model_id,
            "messages": msgs,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
            "seed": args.seed + item["idx"] * 31,
            "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
        }
        async with sem:
            last_err = ""
            for attempt in range(4):
                try:
                    r = await client.post(
                        f"{ep}/v1/chat/completions",
                        json=payload,
                        timeout=1800.0,
                    )
                    if r.status_code == 200:
                        data = r.json()
                        ch = data["choices"][0]
                        msg = ch.get("message") or {}
                        content = msg.get("content") or ""
                        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                        if not reasoning and ("to=self" in content or "to=user" in content):
                            reasoning, content = parse_glimmer_completion(content)
                        usage = data.get("usage") or {}
                        p_toks = int(usage.get("prompt_tokens", 0))
                        c_toks = int(usage.get("completion_tokens", 0))
                        fin = ch.get("finish_reason", "")
                        rec: Dict[str, Any] = {
                            "idx": item["idx"],
                            "id": item["id"],
                            "prompt_tokens": p_toks,
                            "in_l1_swa_window": bool(p_toks <= 2048),
                            "gen_tokens": c_toks,
                            "capped": bool(fin == "length"),
                            "finish_reason": fin,
                            "reasoning_chars": len(reasoning),
                            "answer": content.strip(),
                            "raw_tail": content[-300:],
                        }
                        for extra_k in ("gold", "subdomain", "subject", "valid_letters", "raw_row"):
                            if extra_k in item:
                                rec[extra_k] = item[extra_k]
                        async with lock:
                            done[item["idx"]] = rec
                            with out_jsonl.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec) + "\n")
                            completed_now += 1
                            if completed_now % max(1, min(25, len(todo))) == 0 or completed_now == len(todo):
                                dt = time.perf_counter() - t0
                                print(
                                    f"[{args.suite} L1-vLLM] {len(done)}/{len(all_items)} done "
                                    f"(+{completed_now} in {dt/60:.1f}m, last_ptok={p_toks}, last_ctok={c_toks}, fin={fin})",
                                    flush=True,
                                )
                        return
                    last_err = f"HTTP {r.status_code}: {r.text[:250]}"
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"
                await asyncio.sleep(2.0 * (attempt + 1))

            # Fallback record after retries exhausted
            rec = {
                "idx": item["idx"],
                "id": item["id"],
                "prompt_tokens": 0,
                "in_l1_swa_window": True,
                "gen_tokens": 0,
                "capped": False,
                "finish_reason": "error",
                "reasoning_chars": 0,
                "answer": "",
                "error": last_err,
            }
            for extra_k in ("gold", "subdomain", "subject", "valid_letters", "raw_row"):
                if extra_k in item:
                    rec[extra_k] = item[extra_k]
            async with lock:
                done[item["idx"]] = rec
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

    limits = httpx.Limits(max_connections=args.concurrency + 16, max_keepalive_connections=args.concurrency + 8)
    async with httpx.AsyncClient(limits=limits) as client:
        await asyncio.gather(*(run_one(client, i, it) for i, it in enumerate(todo)))

    ordered = [done[it["idx"]] for it in all_items if it["idx"] in done]
    summary = score_suite_records(args.suite, ordered)
    ptoks = [r.get("prompt_tokens", 0) for r in ordered if r.get("prompt_tokens", 0) > 0]
    in_l1 = sum(1 for r in ordered if r.get("prompt_tokens", 0) <= 2048)
    summary["mode"] = "Unified_TwoTier_L1_SWA_Full52L"
    summary["model_tag"] = args.model_tag
    summary["max_tokens"] = args.max_tokens
    summary["mean_prompt_tokens"] = round(sum(ptoks) / max(1, len(ptoks)), 1)
    summary["max_prompt_tokens"] = max(ptoks) if ptoks else 0
    summary["pct_prompts_le_2048"] = round(100.0 * in_l1 / max(1, len(ordered)), 2)
    summary["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== [{args.suite.upper()} L1-vLLM SUMMARY ({args.model_tag})] ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("items", "by_subgroup")}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["ifbench", "gpqa_diamond", "aime_2026", "mmmu_pro"])
    ap.add_argument("--endpoints", required=True, help="Comma-separated vLLM base URLs (e.g. http://127.0.0.1:8001,...)")
    ap.add_argument("--model-id", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--model-tag", default="v12_gold_c250_l1")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke-n", type=int, default=0)
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    asyncio.run(eval_suite_vllm(args))


if __name__ == "__main__":
    main()

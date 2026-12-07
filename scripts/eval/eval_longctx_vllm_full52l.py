#!/usr/bin/env python3
"""
Fast Full-52L Provider Long-Context Evaluator (AA-LCR n=100 & BEAM-128K n=400) via 4x vLLM 0.32.0.

Measures exact Full-52L L1 performance (with vLLM native prefix caching across all questions in each
document group!) on identical prompt wrappers as `eval_longctx_provider_splice.py`, outputting the
exact JSONL schema expected by `grade_longctx_provider_openrouter.py`.

Purpose:
  1. Prove ZERO weight regression on Full-52L L1 AA-LCR (n=100, max_tokens=16384) & BEAM-128K
     comparing pinned Base Muse-Glimmer-30B vs single merged BF16 SpliceMem-v15-Gold.
  2. Anchor the exact Full-52L upper bound of our Unified Two-Tier Speed-vs-Accuracy Pareto frontier.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import sys
import time
from typing import Any, Dict, List

import httpx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_longctx_provider_splice import load_aa_lcr_groups, load_beam_128k_groups
from eval_provider_benchmarks_splice import parse_glimmer_completion


def build_user_prompt(suite: str, grp: Dict[str, Any], question: str, max_chars: int = 460000) -> str:
    body = "".join(grp["doc_segments"])
    if len(body) > max_chars:
        body = body[:max_chars]
    if suite == "aa_lcr":
        return (
            f"BEGIN INPUT DOCUMENTS\n\n{body}\n"
            f"END INPUT DOCUMENTS\n\nAnswer the following question using the input documents provided above.\n\n"
            f"START QUESTION\n\n{question}\n\nEND QUESTION"
        )
    return (
        f"Below is a long conversation history between a user and an assistant:\n\n{body}\n"
        f"END CONVERSATION HISTORY\n\nBased strictly on the conversation history above, answer the following "
        f"question accurately and concisely. If the information is not present in the conversation, explicitly "
        f"state that it was not mentioned.\n\nQuestion: {question}"
    )


async def run_eval(args: argparse.Namespace) -> None:
    endpoints = [e.strip().rstrip("/") for e in args.endpoints.split(",") if e.strip()]
    if args.suite == "aa_lcr":
        groups = load_aa_lcr_groups(pathlib.Path(args.extract_dir))
    else:
        groups = load_beam_128k_groups()
    if args.max_groups > 0:
        groups = groups[: args.max_groups]

    out_jsonl = pathlib.Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_idx = set()
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_idx.add(json.loads(line)["idx"])

    total_q = sum(len(g["questions"]) for g in groups)
    todo_groups = [(gi, g) for gi, g in enumerate(groups) if any(q["idx"] not in done_idx for q in g["questions"])]
    print(
        f"[vllm-full52l {args.suite}] groups={len(groups)} total_q={total_q} done={len(done_idx)} "
        f"eps={len(endpoints)} max_tokens={args.max_tokens} tag={args.model_tag}",
        flush=True,
    )

    # Pin each document group to ONE vLLM worker so vLLM native prefix caching shares the 100K KV cache
    # across all Q questions in that group (1x prefill, Qx fast decode!).
    ep_sems = [asyncio.Semaphore(args.per_gpu_concurrency) for _ in endpoints]
    lock = asyncio.Lock()
    stats = {"done": 0, "capped": 0, "err": 0, "gen_sum": 0}
    t0 = time.perf_counter()

    async def handle_group(client: httpx.AsyncClient, gi: int, grp: Dict[str, Any]) -> None:
        ep_i = gi % len(endpoints)
        ep = endpoints[ep_i]
        sem = ep_sems[ep_i]
        todo_qs = [q for q in grp["questions"] if q["idx"] not in done_idx]
        if not todo_qs:
            return

        # Warm prefix cache with the first question first, then run remaining questions in parallel on same GPU
        async def run_one(q: Dict[str, Any], q_pos: int) -> None:
            usr = build_user_prompt(args.suite, grp, q["question"])
            payload = {
                "model": args.model_id,
                "messages": [
                    {"role": "system", "content": f"You are a helpful AI assistant.\nReasoning strength: {args.reasoning_effort}."},
                    {"role": "user", "content": usr},
                ],
                "temperature": args.temperature,
                "top_p": 0.95,
                "top_k": 64,
                "max_tokens": args.max_tokens,
                "seed": args.seed + q["idx"] * 17,
                "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
            }
            async with sem:
                for attempt in range(3):
                    try:
                        tq0 = time.perf_counter()
                        r = await client.post(f"{ep}/v1/chat/completions", json=payload, timeout=1800.0)
                        lat_ms = (time.perf_counter() - tq0) * 1000.0
                        if r.status_code == 200:
                            data = r.json()
                            ch = data["choices"][0]
                            msg = ch.get("message") or {}
                            fin = ch.get("finish_reason", "")
                            content = (msg.get("content") or "").strip()
                            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                            if not reasoning and ("to=self" in content or "to=user" in content):
                                reasoning, content = parse_glimmer_completion(content)
                            usage = data.get("usage") or {}
                            p_toks = int(usage.get("prompt_tokens", 0))
                            c_toks = int(usage.get("completion_tokens", 0))
                            rec = dict(q)
                            rec.update(
                                {
                                    "group_id": grp["group_id"],
                                    "doc_tokens": p_toks,
                                    "gen_tokens": c_toks,
                                    "capped": fin != "stop",
                                    "warm_ttft_ms": round(lat_ms, 1),
                                    "reasoning_chars": len(reasoning),
                                    "answer": content,
                                    "mode": "Unified_TwoTier_L1_Full52L_vLLM",
                                    "model_tag": args.model_tag,
                                }
                            )
                            async with lock:
                                with out_jsonl.open("a", encoding="utf-8") as f:
                                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                stats["done"] += 1
                                stats["gen_sum"] += c_toks
                                if fin != "stop":
                                    stats["capped"] += 1
                                if stats["done"] % 10 == 0 or stats["done"] == (total_q - len(done_idx)):
                                    dt = (time.perf_counter() - t0) / 60.0
                                    print(
                                        f"[vllm-full52l {args.suite}] {stats['done']}/{total_q - len(done_idx)} "
                                        f"| capped={stats['capped']} err={stats['err']} "
                                        f"| avg_gen={stats['gen_sum']/max(1,stats['done']):.0f} tok | {dt:.1f}m",
                                        flush=True,
                                    )
                            return
                        elif r.status_code == 400 and "maximum context length" in r.text.lower():
                            # Retry with slightly trimmed body if prompt + max_tokens exceeded max_model_len
                            payload["max_tokens"] = max(4096, payload["max_tokens"] - 4096)
                    except Exception:
                        pass
                    await asyncio.sleep(2.0 * (attempt + 1))
                async with lock:
                    stats["err"] += 1

        # Run q0 to populate prefix cache on this GPU, then fan out the rest of the group
        await run_one(todo_qs[0], 0)
        if len(todo_qs) > 1:
            await asyncio.gather(*(run_one(q, i + 1) for i, q in enumerate(todo_qs[1:])))

    # Process groups sequentially per GPU endpoint so prefix cache stays 100% hot per group!
    async def worker_loop(client: httpx.AsyncClient, ep_i: int) -> None:
        my_groups = [(gi, g) for gi, g in todo_groups if (gi % len(endpoints)) == ep_i]
        for gi, g in my_groups:
            await handle_group(client, gi, g)

    limits = httpx.Limits(max_connections=64, max_keepalive_connections=32)
    async with httpx.AsyncClient(limits=limits) as client:
        await asyncio.gather(*(worker_loop(client, ei) for ei in range(len(endpoints))))
    print(f"=== [vllm-full52l {args.suite}] COMPLETE -> {out_jsonl} | stats={stats} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["aa_lcr", "beam_128k"])
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--model-id", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--model-tag", default="v15_gold_c300_full52l")
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--per-gpu-concurrency", type=int, default=4)
    ap.add_argument("--max-groups", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--extract-dir", default="/tmp/aa_lcr_text")
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Wave 15 (`SpliceMem-v15-Gold`): Cross-Verify On-Policy Full-52L Base `Muse-Glimmer-30B`
Long-Context Deep-CoT Traces via DeepSeek-V4.1-Flash (Nebius Token Factory).

Inputs:
  - Raw harvested traces (`v15_longctx_onpolicy_raw.jsonl`) from `harvest_onpolicy_longctx_v15.py`
Verification gates:
  1. Structural hygiene: `base_finish_reason == "stop"`, non-empty `base_answer`,
     `base_prompt_tokens + base_gen_tokens <= max_total_tokens` (default 16000 so full CoT + EOS
     fits cleanly inside Halo FSDP2 `max_length: 16384` with ZERO truncation!).
  2. Anti-CoT-collapse gate: non-empty `base_reasoning` AND (`base_gen_tokens >= min_gen_tokens`
     OR `len(base_reasoning) >= min_reasoning_chars`), ensuring every kept long-context trace
     demonstrates genuine multi-step deep reasoning under `Reasoning strength: high`.
  3. Semantic equivalence + abstention consistency via `DeepSeek-V4.1-Flash-1017-fast`:
     - On positive rows: `base_answer` MUST semantically agree with `teacher_gold_answer`
       (all key numbers, entities, chronological order, or claims) AND MUST NOT falsely abstain.
     - On abstention rows: `base_answer` MUST explicitly abstain / state the info is missing.
  4. Exports clean Halo SpliceMem training rows (`v15_onpolicy_longctx_verified.jsonl`) +
     audit JSON summary.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import pathlib
import re
import statistics
import time
from typing import Any, Dict, List, Tuple

import httpx

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"

ABSTENTION_CUES = (
    "not mentioned",
    "not provided",
    "not stated",
    "not specified",
    "not disclosed",
    "not present in",
    "cannot be determined",
    "does not mention",
    "do not mention",
    "does not contain",
    "do not contain",
    "no information",
    "not included in",
    "unable to determine",
    "not found in",
    "insufficient information",
)


def looks_like_abstention(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return False
    return any(cue in low for cue in ABSTENTION_CUES)


def build_judge_prompt(question: str, gold: str, pred: str, is_abstention: bool) -> str:
    if is_abstention:
        return (
            "You are a strict grading judge verifying an abstention answer.\n"
            f"Question: {question}\n"
            f"Gold reference (unanswerable / abstention): {gold}\n"
            f"Candidate answer: {pred}\n\n"
            "Does the candidate answer clearly and accurately state that the requested information is not "
            "present/mentioned/disclosed in the provided documents or conversation (without hallucinating a specific "
            "fabricated value as the answer)?\n"
            'Respond ONLY with valid JSON: {"verdict": "PASS" or "FAIL", "reason": "short 1-sentence reason"}'
        )
    return (
        "You are a strict factual grading judge comparing a candidate answer against a reference answer.\n"
        f"Question: {question}\n"
        f"Reference answer: {gold}\n"
        f"Candidate answer: {pred}\n\n"
        "Judge whether the candidate answer is factually equivalent to or fully consistent with the reference answer:\n"
        "- All key numbers, dates, percentages, entities, comparisons, or chronological orderings must match "
        "(minor rounding or wording differences are fine).\n"
        "- If the candidate says the information is not found/not mentioned when the reference gives a real answer, "
        "return FAIL.\n"
        "- If the candidate gives a wrong number, wrong entity, wrong chronological order, or contradicts the reference, "
        "return FAIL.\n"
        'Respond ONLY with valid JSON: {"verdict": "PASS" or "FAIL", "reason": "short 1-sentence reason"}'
    )


def parse_verdict(text: str) -> Tuple[bool, str]:
    raw = (text or "").strip()
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            v = str(obj.get("verdict", "")).strip().upper()
            return (v == "PASS", str(obj.get("reason", ""))[:180])
        except Exception:
            pass
    up = raw.upper()
    if "PASS" in up and "FAIL" not in up:
        return True, raw[:180]
    return False, raw[:180]


async def verify_all(args: argparse.Namespace) -> None:
    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"{args.api_key_env} not set — run via ~/.local/bin/halo-exec")

    raw_rows = [json.loads(l) for l in pathlib.Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path = pathlib.Path(args.cache) if args.cache else out_path.with_suffix(".verdicts.jsonl")

    cached: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        for l in cache_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rec = json.loads(l)
                # Re-judge any legacy empty-reason failures caused by thinking-token truncation
                if (not rec.get("pass")) and (not str(rec.get("reason") or "").strip()):
                    continue
                cached[str(rec["id"])] = rec

    pre_ok: List[Dict[str, Any]] = []
    drop_counts: collections.Counter[str] = collections.Counter()
    for r in raw_rows:
        fin = str(r.get("base_finish_reason") or "")
        ans = str(r.get("base_answer") or "").strip()
        reas = str(r.get("base_reasoning") or "").strip()
        p_toks = int(r.get("base_prompt_tokens") or 0)
        g_toks = int(r.get("base_gen_tokens") or 0)
        pil = str(r.get("pillar_or_axis") or "")
        is_abs = "abstention" in pil

        if fin != "stop" or not ans:
            drop_counts["capped_or_empty"] += 1
            continue
        if p_toks + g_toks > args.max_total_tokens:
            drop_counts["over_max_total_tokens"] += 1
            continue
        if not reas:
            drop_counts["missing_reasoning"] += 1
            continue
        min_g = args.min_gen_tokens_abs if is_abs else args.min_gen_tokens
        if g_toks < min_g and len(reas) < args.min_reasoning_chars:
            drop_counts["too_short_cot"] += 1
            continue
        if (not is_abs) and looks_like_abstention(ans) and len(ans) < 260:
            # Quick guard against obvious false abstentions on positive packs; judge also checks longer ones
            drop_counts["fast_false_abstention"] += 1
            continue
        pre_ok.append(r)

    todo = [r for r in pre_ok if str(r["id"]) not in cached]
    print(
        f"[v15-verify] raw={len(raw_rows)} pre_ok={len(pre_ok)} dropped_pre={dict(drop_counts)} "
        f"cached={len(cached)} todo_judge={len(todo)} model={args.judge_model}",
        flush=True,
    )

    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    done_n = 0
    pass_n = 0
    t0 = time.perf_counter()

    async def judge_one(client: httpx.AsyncClient, r: Dict[str, Any]) -> None:
        nonlocal done_n, pass_n
        rid = str(r["id"])
        is_abs = "abstention" in str(r.get("pillar_or_axis") or "")
        prompt = build_judge_prompt(
            str(r.get("question") or ""),
            str(r.get("teacher_gold_answer") or ""),
            str(r.get("base_answer") or ""),
            is_abs,
        )
        payload = {
            "model": args.judge_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 1024,
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        verdict = False
        reason = "api_error"
        async with sem:
            for attempt in range(4):
                try:
                    resp = await client.post(args.api_url, json=payload, headers=headers, timeout=90.0)
                    if resp.status_code == 200:
                        txt = resp.json()["choices"][0]["message"]["content"]
                        verdict, reason = parse_verdict(txt)
                        break
                except Exception as e:
                    reason = f"exc:{type(e).__name__}"
                await asyncio.sleep(1.5 * (attempt + 1))

        rec = {"id": rid, "pass": verdict, "reason": reason, "pillar_or_axis": r.get("pillar_or_axis")}
        async with lock:
            cached[rid] = rec
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_n += 1
            if verdict:
                pass_n += 1
            if done_n % 50 == 0 or done_n == len(todo):
                dt = time.perf_counter() - t0
                print(
                    f"[v15-verify] judged {done_n}/{len(todo)} | pass={pass_n} ({100.0*pass_n/max(1,done_n):.1f}%) | {dt:.1f}s",
                    flush=True,
                )

    if todo:
        limits = httpx.Limits(max_connections=args.concurrency + 16, max_keepalive_connections=args.concurrency + 8)
        async with httpx.AsyncClient(limits=limits) as client:
            await asyncio.gather(*(judge_one(client, r) for r in todo))

    # Write clean verified Halo SpliceMem training rows
    kept: List[Dict[str, Any]] = []
    by_pil_total: collections.Counter[str] = collections.Counter()
    by_pil_pass: collections.Counter[str] = collections.Counter()
    gen_toks_kept: List[int] = []
    tot_toks_kept: List[int] = []

    for r in pre_ok:
        rid = str(r["id"])
        pil = str(r.get("pillar_or_axis") or "")
        by_pil_total[pil] += 1
        vrec = cached.get(rid)
        if not vrec or not vrec.get("pass"):
            drop_counts["judge_fail"] += 1
            continue
        by_pil_pass[pil] += 1
        g_toks = int(r.get("base_gen_tokens") or 0)
        p_toks = int(r.get("base_prompt_tokens") or 0)
        gen_toks_kept.append(g_toks)
        tot_toks_kept.append(p_toks + g_toks)

        # Clean Halo SpliceMem row schema (rewrite ID prefix to v15_ so audit cleanly tracks Wave 15 rows!)
        new_id = rid if rid.startswith("v15_") else f"v15_{rid}"
        out_row = {
            "id": new_id,
            "row_type": "splice",
            "origin": r.get("origin", f"v15_onpolicy_base_high:{pil}"),
            "pillar_or_axis": pil,
            "format_style": r.get("format_style"),
            "canonical_teacher_order": bool(r.get("canonical_teacher_order", True)),
            "evidence_block_indices": r.get("evidence_block_indices"),
            "prefix": r.get("prefix"),
            "blocks": r.get("blocks"),
            "question": r.get("question"),
            "query_suffix": r.get("query_suffix"),
            "prompt": r.get("prompt", ""),
            "raw_completion": r.get("raw_completion"),
            "concise_target": str(r.get("base_answer") or "").strip(),
            "base_prompt_tokens": p_toks,
            "base_gen_tokens": g_toks,
        }
        kept.append(out_row)

    with out_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_abs = sum(1 for r in kept if "abstention" in str(r.get("pillar_or_axis") or ""))
    summary = {
        "input": str(args.input),
        "output": str(out_path),
        "raw_rows": len(raw_rows),
        "pre_ok_rows": len(pre_ok),
        "verified_kept_rows": len(kept),
        "abstention_kept_rows": n_abs,
        "abstention_pct": round(100.0 * n_abs / max(1, len(kept)), 2),
        "drop_counts": dict(drop_counts),
        "gen_tokens_median": int(statistics.median(gen_toks_kept)) if gen_toks_kept else 0,
        "gen_tokens_mean": round(statistics.mean(gen_toks_kept), 1) if gen_toks_kept else 0.0,
        "gen_tokens_p90": int(sorted(gen_toks_kept)[int(0.9 * len(gen_toks_kept))]) if gen_toks_kept else 0,
        "total_tokens_max": max(tot_toks_kept) if tot_toks_kept else 0,
        "by_pillar": {
            k: {"pre_ok": by_pil_total[k], "pass": by_pil_pass[k], "rate_pct": round(100.0 * by_pil_pass[k] / max(1, by_pil_total[k]), 1)}
            for k in sorted(by_pil_total.keys())
        },
    }
    audit_path = pathlib.Path(args.audit) if args.audit else out_path.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== [v15-verify] COMPLETE ===")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--audit", default="")
    ap.add_argument("--judge-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017-fast")
    ap.add_argument("--api-url", default=NEBIUS_URL)
    ap.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-total-tokens", type=int, default=16000)
    ap.add_argument("--min-gen-tokens", type=int, default=250)
    ap.add_argument("--min-gen-tokens-abs", type=int, default=120)
    ap.add_argument("--min-reasoning-chars", type=int, default=500)
    args = ap.parse_args()
    asyncio.run(verify_all(args))


if __name__ == "__main__":
    main()

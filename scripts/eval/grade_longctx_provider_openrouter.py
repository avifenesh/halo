#!/usr/bin/env python3
"""
Official LLM-Judge Grader for Provider Long-Context Suites (AA-LCR & BEAM-128K) via OpenRouter.

Uses:
  - AA-LCR: Artificial Analysis's EXACT official v1.1 system + user equality checker prompts.
  - BEAM-128K: Official reference-answer semantic correctness grading across all 10 memory abilities
    (matching Meta's muse-glimmer-methodology.pdf).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import re
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import httpx

AA_LCR_SYSTEM_PROMPT = """Decide whether the CANDIDATE ANSWER is correct or incorrect against the OFFICIAL ANSWER.
Note the following points when assessing correctness:

- Numbers should still match when they are the same value written differently, e.g., a
  percentage, a count of percentage points, and the equivalent decimal fraction are the same
  value: 0.675, "67.5%" and "67.5 percentage points" all match. So do different scales
  (thousand, million, bn) and different notations (thousands separators, currency symbols,
  LaTeX markup, and numbers written as words).
- Where the question asks for a particular format (e.g., a percentage, a number of decimal
  places, a unit, a rounding, or an ordering) the CANDIDATE ANSWER must meet it. If the
  question asks for no particular format, accept any equivalent form.
- In cases where the question asks for an ordered list, a title, honorific or article added
  to an entry in the CANDIDATE ANSWER can change where that entry sorts. Accept the ordering
  if it is correct either with those additions or without them.
- Grade the value the CANDIDATE ANSWER finally commits to, and it must commit to one. Values
  reached while working, and alternatives it considers and sets aside, do not count. If it
  offers several values without selecting one, it is incorrect even if one of them is right.
  Hedging is fine as long as one clearly definitive answer is given."""


async def grade_all(args: argparse.Namespace) -> None:
    records = []
    seen = set()
    for p_str in sorted(args.inputs):
        p = pathlib.Path(p_str)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["idx"] not in seen:
                seen.add(r["idx"])
                records.append(r)
    records.sort(key=lambda r: r["idx"])
    print(f"[grade {args.suite}] Loaded {len(records)} unique records; judge={args.judge_model}", flush=True)

    key = os.environ.get(args.api_key_env, "")
    if not key:
        raise RuntimeError(f"{args.api_key_env} not set!")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    endpoint = f"{args.api_base.rstrip('/')}/chat/completions"
    sem = asyncio.Semaphore(args.concurrency)

    async def grade_one(client: httpx.AsyncClient, rec: Dict[str, Any]) -> Tuple[bool, str]:
        ans = (rec.get("answer") or "").strip()
        if not ans:
            return False, "EMPTY"
        if args.suite == "aa_lcr":
            sys_p = AA_LCR_SYSTEM_PROMPT
            usr_p = (
                "Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.\n"
                "For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.\n\n"
                f"The question, for reference only: START QUESTION {rec['question']}\n\nEND QUESTION\n\n"
                f"The OFFICIAL ANSWER: {rec['gold']}\n\nEND OFFICIAL ANSWER\n\n"
                f"BEGIN CANDIDATE ANSWER TO ASSESS\n\n{ans}\n\nEND CANDIDATE ANSWER TO ASSESS\n\n"
                'Reply as JSON, with a key "verdict" of "CORRECT" or "INCORRECT".'
            )
        else:
            sys_p = (
                "You are an exact, strict evaluator for the BEAM-128K long-term conversational memory benchmark. "
                "Compare the CANDIDATE ANSWER against the REFERENCE IDEAL RESPONSE for the given question and memory ability. "
                "Mark CORRECT if the candidate captures all essential facts/conclusions accurately (or properly abstains when "
                "the reference states the information was not mentioned), and INCORRECT if key facts are missing, hallucinated, or wrong."
            )
            usr_p = (
                f"MEMORY ABILITY: {rec.get('ability','')}\n"
                f"QUESTION: {rec['question']}\n\n"
                f"REFERENCE IDEAL RESPONSE:\n{rec['gold']}\n\n"
                f"CANDIDATE ANSWER:\n{ans}\n\n"
                'Reply strictly as JSON: {"verdict": "CORRECT" or "INCORRECT", "reason": "brief 1-sentence reason"}.'
            )

        async with sem:
            for attempt in range(4):
                try:
                    r = await client.post(
                        endpoint,
                        headers=headers,
                        json={
                            "model": args.judge_model,
                            "messages": [
                                {"role": "system", "content": sys_p},
                                {"role": "user", "content": usr_p},
                            ],
                            "temperature": 0.0,
                            "max_tokens": 2560,
                        },
                        timeout=90.0,
                    )
                    if r.status_code == 200:
                        txt = r.json()["choices"][0]["message"]["content"] or ""
                        m = re.search(r"\{.*\}", txt, re.S)
                        if m:
                            obj = json.loads(m.group(0))
                            v = str(obj.get("verdict", "")).upper().strip()
                        else:
                            v = "CORRECT" if ("CORRECT" in txt.upper() and "INCORRECT" not in txt.upper()) else "INCORRECT"
                        return (v == "CORRECT"), v
                    await asyncio.sleep(2 * (attempt + 1))
                except Exception:
                    await asyncio.sleep(2 * (attempt + 1))
        return False, "JUDGE_ERR"

    async with httpx.AsyncClient() as client:
        res = await asyncio.gather(*(grade_one(client, r) for r in records))

    passed = 0
    by_sub = defaultdict(lambda: [0, 0])
    ttfts = []
    ctxs = []
    for rec, (ok, v) in zip(records, res):
        rec["correct"] = bool(ok)
        rec["judge_verdict"] = v
        passed += int(ok)
        sub = rec.get("document_category") or rec.get("ability") or "all"
        by_sub[sub][0] += int(ok)
        by_sub[sub][1] += 1
        if rec.get("warm_ttft_ms"):
            ttfts.append(rec["warm_ttft_ms"])
        if rec.get("doc_tokens"):
            ctxs.append(rec["doc_tokens"])

    n = max(1, len(records))
    acc = 100.0 * passed / n
    base = 80.0 if args.suite == "aa_lcr" else 65.1
    summary = {
        "suite": args.suite,
        "mode": "13L_NoPE_MultiBlock_Splice",
        "judge_model": args.judge_model,
        "n": len(records),
        "passed": passed,
        "accuracy_pct": round(acc, 2),
        "meta_official_baseline_pct": base,
        "delta_vs_meta_pp": round(acc - base, 2),
        "mean_doc_tokens": round(sum(ctxs) / max(1, len(ctxs)), 0),
        "mean_warm_ttft_ms": round(sum(ttfts) / max(1, len(ttfts)), 1),
        "by_subgroup": {
            k: {"passed": v[0], "total": v[1], "acc_pct": round(100.0 * v[0] / max(1, v[1]), 2)}
            for k, v in sorted(by_sub.items())
        },
        "items": records,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== {args.suite.upper()} GRADED SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["aa_lcr", "beam_128k"])
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--judge-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017-fast")
    ap.add_argument("--api-base", default="https://api.tokenfactory.nebius.com/v1")
    ap.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    asyncio.run(grade_all(args))


if __name__ == "__main__":
    main()

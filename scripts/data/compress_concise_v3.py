#!/usr/bin/env python3
"""
Concise-CoT Compressor & Length-Disciplined Teacher Builder for Wave 3 (`Splice > Full`).

Root-cause finding from ho250 autopsy:
  - 10/10 (100%) of v2_final's regressions vs pilot_100 and 29/45 (64.4%) of its Hotpot+MuSiQue
    Splice failures hit the 384-token low-effort generation cap mid-thought because Spark-816B
    MuSiQue traces had p50=298 words (~410 tok) and p90=858 words (~1,150 tok)!

This script takes ONLY ALREADY-VERIFIED SpliceMem teacher traces (zero gold leakage: gold is never
shown to the compressor — only verified after generation!) and:
  1. Keeps traces already <= --max-words (default 145 words, ~195 tokens) verbatim.
  2. Compresses verbose traces (> --max-words) via Nebius `meta-models/muse-spark-open` into a crisp
     2-4 step bridge reasoning chain (< 90 words) + exact `\boxed{answer}`, strictly re-verified by
     `verify_item()` and gated on `word_count <= --max-words` and zero garbled tokens.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
from eval_splicemem_benchmark import SYSTEM_PREFIX, verify_item  # noqa: E402

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
DEFAULT_MODEL = "meta-models/muse-spark-open"

COMPRESS_SYS = (
    "You are an expert editor producing ultra-concise low-effort reasoning traces. "
    "Given a question and a verbose draft reasoning trace, rewrite the reasoning into 2 to 4 crisp, "
    "self-contained bullet lines (STRICTLY under 85 words total) that state ONLY the exact evidence facts "
    "and bridge hops needed to reach the answer, followed by ONLY \\boxed{...} as the final output. "
    "Do NOT add filler, repetition, or meta-commentary."
)


def split_raw_completion(raw: str) -> Tuple[str, str]:
    m_self = re.search(r"to=self<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|$)", raw, re.S)
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw, re.S)
    r = m_self.group(1).strip() if m_self else ""
    c = m_user.group(1).strip() if m_user else raw.strip()
    return r, c


def has_garbled(text: str) -> bool:
    if "\ufffd" in text:
        return True
    for bad in ("<|start|>", "<|eot|>", "<|end_of_text|>", "<|eom|>", "<|message|>"):
        if bad in text:
            return True
    return False


def format_muse(reasoning: str, content: str) -> str:
    r = (reasoning or "").strip()
    c = (content or "").strip()
    if r:
        return f" to=self<|message|>{r}<|eom|><|start|>assistant to=user<|message|>{c}<|eot|>"
    return f" to=user<|message|>{c}<|eot|>"


def call_nebius_compress(
    api_key: str, model: str, question: str, draft_reasoning: str, draft_answer: str
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    user_msg = (
        f"Question: {question}\n\n"
        f"Verbose draft reasoning:\n{draft_reasoning[:3500]}\n\n"
        f"Draft final answer: {draft_answer}\n\n"
        "Respond with JSON ONLY: {\"reasoning\": \"<2-4 crisp lines, <=85 words>\", \"answer\": \"\\\\boxed{...}\"}"
    )
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": COMPRESS_SYS},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.1,
        "max_tokens": 384,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")

    last_err = None
    for attempt in range(3):
        req = urllib.request.Request(
            NEBIUS_URL,
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            # Strip markdown fences if any
            if txt.startswith("```"):
                txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
            obj = json.loads(txt)
            return str(obj.get("reasoning") or "").strip(), str(obj.get("answer") or "").strip(), None
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (2 ** attempt))
    return None, None, last_err


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, help="Comma-separated verified JSONL paths")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-words", type=int, default=145, help="Hard word ceiling (~190 tokens)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY missing (run via ~/.local/bin/halo-exec)")

    all_rows: List[Dict[str, Any]] = []
    seen = set()
    for p_str in [x.strip() for x in args.inputs.split(",") if x.strip()]:
        for line in pathlib.Path(p_str).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            rid = r.get("id")
            if rid in seen:
                continue
            seen.add(rid)
            all_rows.append(r)

    keep_fast = []
    need_compress = []
    for r in all_rows:
        raw = r.get("raw_completion") or ""
        wc = len(raw.split())
        if wc <= args.max_words and raw:
            keep_fast.append(r)
        else:
            need_compress.append(r)

    print(
        f"Loaded {len(all_rows)} unique verified rows: {len(keep_fast)} already <= {args.max_words}w, "
        f"{len(need_compress)} to compress via {args.model}",
        flush=True,
    )

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = Counter()
    stats["kept_as_is"] = len(keep_fast)
    compressed_rows: List[Dict[str, Any]] = []

    def work(r: Dict[str, Any]) -> None:
        raw = r.get("raw_completion") or ""
        dr, da = split_raw_completion(raw)
        if not da:
            stats["skip_empty"] += 1
            return
        new_r, new_a, err = call_nebius_compress(api_key, args.model, r["question"], dr, da)
        if err or not new_r or not new_a:
            stats["api_or_parse_fail"] += 1
            return
        if "\\boxed{" not in new_a:
            new_a = f"\\boxed{{{new_a}}}"
        if has_garbled(new_r) or has_garbled(new_a):
            stats["garbled_drop"] += 1
            return
        new_raw = format_muse(new_r, new_a)
        wc = len(new_raw.split())
        if wc > args.max_words:
            stats["still_too_long"] += 1
            return
        ok, _ = verify_item(r, new_raw)
        if not ok:
            stats["verify_fail"] += 1
            return
        nr = dict(r)
        nr["prefix"] = nr.get("prefix") or SYSTEM_PREFIX
        nr["reasoning_content"] = new_r
        nr["answer"] = new_a
        nr["raw_completion"] = new_raw
        nr["concise_compressed"] = True
        with lock:
            compressed_rows.append(nr)
            stats["compressed_ok"] += 1
            done = stats["compressed_ok"] + stats["api_or_parse_fail"] + stats["garbled_drop"] + stats["still_too_long"] + stats["verify_fail"]
            if done % 50 == 0 or done == len(need_compress):
                print(f"[compress] {done}/{len(need_compress)} | {dict(stats)}", flush=True)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, r) for r in need_compress]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    final_rows = keep_fast + compressed_rows
    with out_path.open("w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lens = sorted(len((r.get("raw_completion") or "").split()) for r in final_rows)
    print(f"\n=== CONCISE V3 DATASET COMPLETE in {time.perf_counter()-t0:.1f}s ===", flush=True)
    print(f"Saved {len(final_rows)} verified concise rows -> {out_path}", flush=True)
    print(f"Stats: {dict(stats)}", flush=True)
    if lens:
        print(f"Word lengths: p50={lens[len(lens)//2]} p90={lens[int(0.9*len(lens))]} max={lens[-1]}", flush=True)
    print("Pillars:", dict(Counter(r.get("pillar") for r in final_rows)), flush=True)
    print("Block counts:", dict(Counter(len(r.get("blocks", [])) for r in final_rows)), flush=True)


if __name__ == "__main__":
    main()

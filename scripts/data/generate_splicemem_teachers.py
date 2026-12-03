#!/usr/bin/env python3
"""
Generate verified on-policy Full-Attention teacher traces for #3 SpliceMem training using wrx GPUs 2 & 3
(glimmer-vllm-2,3 at http://127.0.0.1:18003,18004).

Reads data/splicemem/train_raw.jsonl, runs Base Muse-Glimmer-30B under FULL ATTENTION (up to 2 attempts),
verifies every answer deterministically, and saves verified (reasoning_content, answer) traces to:
  - data/splicemem/train_verified_teachers.jsonl
  - data/splicemem/train_failed_teachers.jsonl

Zero external teacher needed — 100% pure on-policy Full-Attention -> SpliceMem self-distillation!
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import re
import string
import threading
import time
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

ROOT = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill")
DATA_DIR = ROOT / "data/splicemem"
MODEL_ID = "meta-models/Muse-Glimmer-30B"

SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "You are a precise memory-reading assistant. Read all memory blocks carefully and answer accurately.<|eot|>"
    "<|start|>user<|message|>Here are independently stored memory blocks:\n\n"
)


def extract_boxed(text: str) -> str:
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", text, re.S)
    seg = m_user.group(1) if m_user else text
    m = re.findall(r"\\boxed\{([^}]+)\}", seg)
    if m:
        return m[-1].strip()
    return seg.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()


def split_reasoning_answer(raw: str) -> Tuple[str, str]:
    reasoning = ""
    answer = raw
    m_self = re.search(r"to=self<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|$)", raw, re.S)
    if m_self:
        reasoning = m_self.group(1).strip()
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw, re.S)
    if m_user:
        answer = m_user.group(1).strip()
    elif m_self:
        answer = ""
    else:
        answer = raw.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()
    return reasoning, answer


def normalize_qa(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt = normalize_qa(pred).split()
    gt = normalize_qa(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    p = num_same / len(pt)
    r = num_same / len(gt)
    return 2 * p * r / (p + r)


def verify_splicemem(item: Dict[str, Any], raw: str) -> Tuple[bool, str]:
    pred = extract_boxed(raw)
    vtype = item["verifier_type"]
    gold = str(item["gold"]).strip()

    if vtype == "exact_int":
        nums = re.findall(r"-?\d+", pred)
        val = nums[-1] if nums else ""
        return (val == gold), val
    if vtype == "abstention":
        ok = "not_found" in pred.lower().replace(" ", "_") or "not found" in pred.lower()
        return ok, pred[:40]
    if vtype == "qa_norm":
        cands = [gold] + [str(a) for a in (item.get("aliases") or [])]
        for c in cands:
            if normalize_qa(pred) == normalize_qa(c) or token_f1(pred, c) >= 0.85:
                return True, pred[:80]
        return False, pred[:80]
    return (normalize_qa(pred) == normalize_qa(gold)), pred[:80]


def vllm_complete(endpoint: str, prompt: str, max_tokens: int, temperature: float, seed: int) -> Tuple[str, int]:
    payload = {
        "model": MODEL_ID,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 64,
        "seed": seed,
        "stop": ["<|eot|>", "<|end_of_text|>"],
        "skip_special_tokens": False,
        "include_stop_str_in_output": True,
    }
    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        body = json.loads(r.read().decode("utf-8"))
    txt = body["choices"][0]["text"]
    toks = body.get("usage", {}).get("completion_tokens", 0)
    return txt, toks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DATA_DIR / "train_raw.jsonl"))
    parser.add_argument("--endpoints", default="http://127.0.0.1:18003,http://127.0.0.1:18004")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--attempts", type=int, default=2)
    args = parser.parse_args()

    eps = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    out_ok = DATA_DIR / "train_verified_teachers.jsonl"
    out_fail = DATA_DIR / "train_failed_teachers.jsonl"

    done_ids: Set[str] = set()
    for p in (out_ok, out_fail):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass

    all_items = [json.loads(l) for l in pathlib.Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = [it for it in all_items if it["id"] not in done_ids]
    print(f"[splicemem-teachers] total={len(all_items)} already_done={len(done_ids)} remaining={len(todo)} endpoints={eps}", flush=True)

    lock = threading.Lock()
    ep_idx = [0]
    counts = Counter()

    def next_ep() -> str:
        with lock:
            e = eps[ep_idx[0] % len(eps)]
            ep_idx[0] += 1
            return e

    def process_one(item: Dict[str, Any]) -> str:
        prompt = SYSTEM_PREFIX + "".join(item["blocks"]) + f"\nQuestion: {item['question']}<|eot|><|start|>assistant"
        last_raw = ""
        last_ext = ""
        for att in range(args.attempts):
            try:
                raw, toks = vllm_complete(next_ep(), prompt, args.max_tokens, args.temperature, seed=17 + att * 1000)
                ok, ext = verify_splicemem(item, raw)
                last_raw, last_ext = raw, ext
                if ok:
                    reas, ans = split_reasoning_answer(raw)
                    rec = {
                        "id": item["id"],
                        "pillar": item["pillar"],
                        "prefix": SYSTEM_PREFIX,
                        "blocks": item["blocks"],
                        "question": item["question"],
                        "gold": item["gold"],
                        "verifier_type": item["verifier_type"],
                        "reasoning_content": reas,
                        "answer": ans,
                        "raw_completion": raw,
                        "completion_tokens": toks,
                        "attempt": att + 1,
                    }
                    with lock:
                        with out_ok.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    return "ok"
            except Exception as exc:
                last_ext = f"ERR:{exc}"
        with lock:
            with out_fail.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"id": item["id"], "pillar": item["pillar"], "gold": item["gold"], "extracted": last_ext, "tail": last_raw[-200:]}, ensure_ascii=False) + "\n")
        return "fail"

    t0 = time.perf_counter()
    done_now = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, it) for it in todo]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            counts[res] += 1
            done_now += 1
            if done_now % 20 == 0 or done_now == len(todo):
                dt = time.perf_counter() - t0
                rate = done_now / max(dt, 1e-6) * 60.0
                print(
                    f"[splicemem-teachers] {done_now}/{len(todo)} | ok={counts['ok']} fail={counts['fail']} "
                    f"({100.0*counts['ok']/max(1,done_now):.1f}% yield) | {rate:.1f} items/min",
                    flush=True,
                )

    print("=== SPLICEMEM FULL-ATTENTION TEACHER GENERATION COMPLETE ===", dict(counts), flush=True)


if __name__ == "__main__":
    main()

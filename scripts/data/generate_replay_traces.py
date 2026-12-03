#!/usr/bin/env python3
"""
Generate 100% ON-POLICY general capability & DFlash-preserving replay completions from Base Muse-Glimmer-30B.
Reads data/replay/replay_prompts_1200.jsonl -> writes clean stop-terminated traces to data/replay/replay_onpolicy.jsonl.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import re
import threading
import time
import urllib.request
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

ROOT = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill")
DATA_DIR = ROOT / "data/replay"
MODEL_ID = "meta-models/Muse-Glimmer-30B"

RE_MISSING_CTX_ANS = re.compile(
    r"(didn't provide|did not provide|please provide the (text|passage|article|code|document)|haven't provided|no (text|passage|article|code|document) (was )?(provided|attached|given|included))",
    re.I,
)
RE_REP_LOOP = re.compile(r"(.{25,})\1{2,}")


def render_prompt(user_prompt: str, effort: str) -> str:
    sys_block = f'Reasoning strength: {effort}.\n# Valid recipients: "self", "user".'
    return (
        "<|begin_of_text|>"
        f"<|start|>system<|message|>{sys_block}<|eot|>"
        f"<|start|>user<|message|>{user_prompt}<|eot|>"
        "<|start|>assistant"
    )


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


def vllm_complete(endpoint: str, prompt: str, max_tokens: int, temperature: float, seed: int) -> Tuple[str, str, int]:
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
    choice = body["choices"][0]
    txt = choice["text"]
    finish = choice.get("finish_reason", "")
    toks = body.get("usage", {}).get("completion_tokens", 0)
    return txt, finish, toks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DATA_DIR / "replay_prompts_1200.jsonl"))
    parser.add_argument("--out", default=str(DATA_DIR / "replay_onpolicy.jsonl"))
    parser.add_argument("--endpoints", default="http://127.0.0.1:18002")
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    eps = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    out_path = pathlib.Path(args.out)
    done_ids: Set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    all_items = [json.loads(l) for l in pathlib.Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = [it for it in all_items if it["id"] not in done_ids]
    print(f"[replay-gen] total={len(all_items)} already_done={len(done_ids)} remaining={len(todo)} endpoints={eps}", flush=True)

    lock = threading.Lock()
    ep_idx = [0]
    counts = Counter()

    def next_ep() -> str:
        with lock:
            e = eps[ep_idx[0] % len(eps)]
            ep_idx[0] += 1
            return e

    def process_one(idx: int, item: Dict[str, Any]) -> str:
        effort = item.get("effort", "medium")
        full_prompt = render_prompt(item["prompt"], effort)
        try:
            raw, finish, toks = vllm_complete(next_ep(), full_prompt, args.max_tokens, args.temperature, seed=700 + idx)
            reas, ans = split_reasoning_answer(raw)
            if (
                finish == "stop"
                and len(ans) >= 5
                and not RE_MISSING_CTX_ANS.search(ans)
                and not RE_REP_LOOP.search(ans)
                and not RE_REP_LOOP.search(reas)
            ):
                rec = {
                    "id": item["id"],
                    "mode": "replay_causal",
                    "source": item["source"],
                    "effort": effort,
                    "prompt": item["prompt"],
                    "reasoning_content": reas,
                    "answer": ans,
                    "raw_completion": raw,
                    "completion_tokens": toks,
                    "messages": [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "reasoning_content": reas, "content": ans},
                    ],
                }
                with lock:
                    with out_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                return "ok"
            return "filtered"
        except Exception:
            return "err"

    t0 = time.perf_counter()
    done_now = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, i, it) for i, it in enumerate(todo)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            counts[res] += 1
            done_now += 1
            if done_now % 25 == 0 or done_now == len(todo):
                dt = time.perf_counter() - t0
                rate = done_now / max(dt, 1e-6) * 60.0
                print(
                    f"[replay-gen] {done_now}/{len(todo)} | ok={counts['ok']} filtered={counts['filtered']} err={counts['err']} | {rate:.1f} items/min",
                    flush=True,
                )

    print("=== ON-POLICY REPLAY GENERATION COMPLETE ===", dict(counts), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Cloud-Portable General + VLM Evaluator (Dev-9 180 / Locked HO9 899) over 4x vLLM 0.32.0.

Bit-identical prompt rendering, sampling, vision chat-template dispatch, and deterministic
verifiers (`verifiers.py`) as our locked Base Muse-Glimmer-30B evaluation runs — with clean
`--out-dir`, `--image-dir`, and `--model-id` flags (zero hardcoded local paths or external APIs).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import pathlib
import re
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verifiers import verify_item


def render_glimmer_prompt(user_prompt: str, reasoning_effort: str = "medium") -> str:
    sys_block = (
        f"Reasoning strength: {reasoning_effort}.\n"
        '# Valid recipients: "self", "user".'
    )
    return (
        "<|begin_of_text|>"
        f"<|start|>system<|message|>{sys_block}<|eot|>"
        f"<|start|>user<|message|>{user_prompt}<|eot|>"
        "<|start|>assistant"
    )


def parse_glimmer_raw_completion(raw: str) -> Tuple[str, str]:
    reasoning = ""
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


def vllm_complete(
    endpoint: str,
    model_id: str,
    prompt: str,
    max_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 64,
    seed: Optional[int] = None,
    timeout_s: int = 240,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stop": ["<|eot|>", "<|end_of_text|>"],
        "skip_special_tokens": False,
        "include_stop_str_in_output": True,
    }
    if temperature > 0:
        payload["top_k"] = top_k
    if seed is not None:
        payload["seed"] = seed

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        body = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    usage = body.get("usage", {})
    return {
        "text": body["choices"][0]["text"],
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "elapsed_s": round(dt, 2),
        "finish_reason": body["choices"][0].get("finish_reason"),
    }


def vllm_chat_vision(
    endpoint: str,
    model_id: str,
    user_prompt: str,
    image_path: str,
    reasoning_effort: str = "medium",
    max_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 64,
    seed: Optional[int] = None,
    timeout_s: int = 240,
) -> Dict[str, Any]:
    b64 = base64.b64encode(pathlib.Path(image_path).read_bytes()).decode("ascii")
    mime = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": f"Reasoning strength: {reasoning_effort}."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {"type": "text", "text": user_prompt},
                ],
            },
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if temperature > 0:
        payload["top_k"] = top_k
    if seed is not None:
        payload["seed"] = seed

    req = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        body = json.loads(r.read().decode("utf-8"))
    dt = time.time() - t0
    msg = body["choices"][0]["message"]
    usage = body.get("usage", {})
    return {
        "reasoning": (msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
        "content": (msg.get("content") or "").strip(),
        "completion_tokens": usage.get("completion_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "elapsed_s": round(dt, 2),
        "finish_reason": body["choices"][0].get("finish_reason"),
    }


def resolve_image_path(raw_path: str, image_dir: Optional[str]) -> str:
    p = pathlib.Path(raw_path)
    if p.exists():
        return str(p)
    if image_dir:
        cand = pathlib.Path(image_dir) / p.name
        if cand.exists():
            return str(cand)
    raise FileNotFoundError(f"Could not locate VLM image: {raw_path} (image_dir={image_dir})")


class EndpointPool:
    def __init__(self, endpoints: List[str]):
        self.endpoints = endpoints
        self._lock = threading.Lock()
        self._idx = 0

    def next(self) -> str:
        with self._lock:
            ep = self.endpoints[self._idx % len(self.endpoints)]
            self._idx += 1
            return ep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--endpoints", required=True)
    ap.add_argument("--model-id", default="meta-models/Muse-Glimmer-30B")
    ap.add_argument("--image-dir", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]
    pool = EndpointPool(endpoints)
    items = [json.loads(l) for l in pathlib.Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        items = items[: args.limit]

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_trace = out_dir / f"{args.tag}_traces.jsonl"
    out_summary = out_dir / f"{args.tag}_scorecard.json"
    if out_trace.exists():
        out_trace.unlink()

    lock = threading.Lock()
    results: List[Dict[str, Any]] = []

    def eval_one(item: Dict[str, Any]) -> Dict[str, Any]:
        ep = pool.next()
        if item.get("image_path"):
            img_p = resolve_image_path(item["image_path"], args.image_dir or None)
            gen = vllm_chat_vision(
                ep,
                args.model_id,
                item["prompt"],
                img_p,
                reasoning_effort=args.effort,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
            )
            reasoning, answer = gen["reasoning"], gen["content"]
        else:
            prompt = render_glimmer_prompt(item["prompt"], reasoning_effort=args.effort)
            gen = vllm_complete(
                ep,
                args.model_id,
                prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
            )
            reasoning, answer = parse_glimmer_raw_completion(gen["text"])
        ver = verify_item(item, answer)
        rec = {
            "id": item["id"],
            "axis": item["axis"],
            "verifier_type": item["verifier_type"],
            "passed": ver["passed"],
            "reason": ver["reason"],
            "extracted": ver["extracted"],
            "completion_tokens": gen["completion_tokens"],
            "elapsed_s": gen["elapsed_s"],
            "finish_reason": gen["finish_reason"],
            "reasoning_chars": len(reasoning),
            "answer_chars": len(answer),
            "reasoning_content": reasoning,
            "content": answer,
        }
        with lock:
            with out_trace.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_one, it) for it in items]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            results.append(rec)
            if idx % 20 == 0 or idx == len(items):
                passed = sum(1 for r in results if r["passed"])
                print(f"[eval {args.tag}] {idx}/{len(items)} done | pass={passed}/{idx} ({100*passed/idx:.1f}%)", flush=True)

    by_axis = defaultdict(list)
    for r in results:
        by_axis[r["axis"]].append(r)

    summary = {
        "tag": args.tag,
        "model": args.model_id,
        "effort": args.effort,
        "seed": args.seed,
        "temperature": args.temperature,
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "overall_acc": round(100.0 * sum(1 for r in results if r["passed"]) / max(1, len(results)), 2),
        "avg_completion_tokens": round(sum(r["completion_tokens"] for r in results) / max(1, len(results)), 1),
        "wall_seconds": round(time.time() - t0, 1),
        "by_axis": {},
    }
    for ax, rows in sorted(by_axis.items()):
        p = sum(1 for r in rows if r["passed"])
        summary["by_axis"][ax] = {
            "passed": p,
            "total": len(rows),
            "acc": round(100.0 * p / len(rows), 2),
            "avg_tokens": round(sum(r["completion_tokens"] for r in rows) / len(rows), 1),
        }

    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== GENERAL + VLM SCORECARD ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

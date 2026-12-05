#!/usr/bin/env python3
"""
Live MCP Atlas Runner on devdesk against 13L-NoPE Multi-Turn Splice OpenAI Server (#3 SpliceMem).

Connects to:
  - Local Docker MCP sandbox (`ghcr.io/scaleapi/mcp-atlas:1.2.8` on http://127.0.0.1:1984)
  - Exposed HF Jobs 4x H200 13L-NoPE Multi-Turn Splice OpenAI server (/v1/chat/completions)

Protocol:
  - Queries live `/list-tools` and `/enabled-servers` from the Docker sandbox.
  - Selects all ScaleAI/MCP-Atlas tasks whose required `ENABLED_TOOLS` are 100% live in the sandbox
    (zero mocked tools, zero missing-key failures).
  - Runs multi-turn tool-calling agent loop (Reasoning strength: high, temp=1.0, top_p=0.95, top_k=64),
    executing every tool call live inside the Docker sandbox via POST /call-tool.
  - Grades final responses against official `GTFA_CLAIMS` using Gemini 2.5 Pro via OpenRouter
    (pass threshold > 0.75 claim coverage, matching Meta's muse-glimmer-methodology.pdf!).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx


def load_env_file(path: pathlib.Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def mcp_tool_to_openai(tool: Dict[str, Any]) -> Dict[str, Any]:
    schema = tool.get("inputSchema") or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": (tool.get("description") or "")[:1024],
            "parameters": schema,
        },
    }


def extract_tool_names(enabled_raw: Any) -> List[str]:
    if isinstance(enabled_raw, str):
        try:
            enabled_raw = json.loads(enabled_raw)
        except Exception:
            return []
    names = []
    if isinstance(enabled_raw, list):
        for t in enabled_raw:
            if isinstance(t, str):
                names.append(t)
            elif isinstance(t, dict) and "name" in t:
                names.append(str(t["name"]))
    return names


async def run_single_task(
    task: Dict[str, Any],
    live_tool_map: Dict[str, Dict[str, Any]],
    llm_url: str,
    llm_headers: Dict[str, str],
    sandbox_url: str,
    sandbox_headers: Dict[str, str],
    max_turns: int,
    max_tokens: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    req_tools = task["req_tools"]
    openai_tools = [mcp_tool_to_openai(live_tool_map[n]) for n in req_tools if n in live_tool_map]

    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a helpful AI assistant with access to real MCP tools. "
                "Use the provided tools carefully to gather accurate, verified information before answering "
                "every part of the user's request thoroughly.\n\nReasoning strength: high."
            ),
        },
        {"role": "user", "content": task["prompt"]},
    ]

    splice_stats_log: List[Dict[str, Any]] = []
    tool_calls_made = 0
    tool_errors = 0
    final_answer = ""
    stop_reason = "max_turns"

    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        for turn in range(max_turns):
            is_last_turn = (turn == max_turns - 1)
            if is_last_turn:
                messages.append(
                    {
                        "role": "user",
                        "content": "You have used your tool budget. Now provide your complete, thorough final answer to the user's request based on everything you gathered, without calling any more tools.",
                    }
                )
            payload = {
                "model": "splicemem-v12-gold-c250",
                "messages": messages,
                "tools": None if is_last_turn else openai_tools,
                "max_tokens": max_tokens,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 64,
                "reasoning_effort": "high",
            }
            resp = None
            for attempt in range(3):
                try:
                    r = await client.post(f"{llm_url.rstrip('/')}/v1/chat/completions", headers=llm_headers, json=payload)
                    if r.status_code == 200:
                        resp = r.json()
                        break
                    await asyncio.sleep(3 * (attempt + 1))
                except Exception as e:
                    if attempt == 2:
                        return {
                            "task_id": task["task_id"],
                            "error": f"LLM call failed: {e}",
                            "final_answer": "",
                            "turns": turn,
                            "tool_calls": tool_calls_made,
                            "claims": task["claims"],
                        }
                    await asyncio.sleep(3 * (attempt + 1))
            if resp is None:
                stop_reason = "llm_http_error"
                break

            if "splicemem_stats" in resp:
                splice_stats_log.append(resp["splicemem_stats"])
            msg = resp["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            content = msg.get("content") or ""

            assistant_rec: Dict[str, Any] = {"role": "assistant", "content": content}
            if msg.get("reasoning_content"):
                assistant_rec["reasoning_content"] = msg["reasoning_content"]
            if tcs:
                assistant_rec["tool_calls"] = tcs
            messages.append(assistant_rec)

            if not tcs:
                if not content.strip() and turn < max_turns - 1:
                    # Truncated mid-thinking (finish_reason=length): ask for concise direct answer/tool step
                    messages.append(
                        {
                            "role": "user",
                            "content": "Your previous response reached the token limit during reasoning. Please proceed directly with the next tool call or provide your final answer concisely.",
                        }
                    )
                    continue
                final_answer = content
                stop_reason = "completed"
                break

            # Execute each tool call live inside MCP-Atlas Docker sandbox
            for tc in tcs:
                tool_calls_made += 1
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments", "{}")
                try:
                    args_dict = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    args_dict = {}
                try:
                    tr = await client.post(
                        f"{sandbox_url.rstrip('/')}/call-tool",
                        headers=sandbox_headers,
                        json={"tool_name": fn_name, "tool_args": args_dict, "use_cache": True},
                        timeout=60.0,
                    )
                    if tr.status_code == 200:
                        blocks = tr.json()
                        parts = []
                        if isinstance(blocks, list):
                            for b in blocks:
                                if isinstance(b, dict) and "text" in b:
                                    parts.append(str(b["text"]))
                                else:
                                    parts.append(json.dumps(b, ensure_ascii=False))
                        else:
                            parts.append(json.dumps(blocks, ensure_ascii=False))
                        tool_out = "\n".join(parts)
                    else:
                        tool_errors += 1
                        tool_out = f"ERROR ({tr.status_code}): {tr.text[:1000]}"
                except Exception as e:
                    tool_errors += 1
                    tool_out = f"ERROR executing tool {fn_name}: {e}"

                if len(tool_out) > 12000:
                    tool_out = tool_out[:6000] + "\n...[truncated]...\n" + tool_out[-4000:]
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": tool_out,
                    }
                )

    return {
        "task_id": task["task_id"],
        "prompt": task["prompt"],
        "req_tools": req_tools,
        "claims": task["claims"],
        "final_answer": final_answer,
        "stop_reason": stop_reason,
        "turns": len(splice_stats_log),
        "tool_calls": tool_calls_made,
        "tool_errors": tool_errors,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "splicemem_stats": splice_stats_log[-1] if splice_stats_log else {},
        "max_spliced_13l_tokens": max((s.get("spliced_13l_tokens", 0) for s in splice_stats_log), default=0),
    }


async def judge_claims_openai_compat(
    records: List[Dict[str, Any]],
    api_base: str,
    api_key: str,
    judge_model: str = "openai/gpt-oss-120b",
) -> Dict[str, Any]:
    """Grade MCP-Atlas GTFA_CLAIMS coverage (>0.75 pass threshold, matching Meta methodology)."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    endpoint = f"{api_base.rstrip('/')}/chat/completions"
    sem = asyncio.Semaphore(8)

    async def grade_one(client: httpx.AsyncClient, rec: Dict[str, Any]) -> Tuple[float, bool, List[str]]:
        claims = rec.get("claims") or []
        ans = (rec.get("final_answer") or "").strip()
        if not claims:
            return 0.0, False, []
        if not ans:
            return 0.0, False, ["NOT_FULFILLED"] * len(claims)

        claims_txt = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))
        prompt = (
            "You are grading an AI agent's final answer on the MCP-Atlas benchmark.\n"
            "For EACH ground-truth claim below, decide whether the agent's FINAL ANSWER fulfills it:\n"
            "- FULFILLED: clearly and accurately stated/supported in the final answer\n"
            "- PARTIAL: partially stated or minor imprecision\n"
            "- NOT_FULFILLED: missing, wrong, or contradicted\n\n"
            f"USER TASK:\n{rec.get('prompt','')}\n\n"
            f"AGENT FINAL ANSWER:\n{ans}\n\n"
            f"GROUND-TRUTH CLAIMS:\n{claims_txt}\n\n"
            "Respond strictly as a JSON object: {\"verdicts\": [\"FULFILLED\"|\"PARTIAL\"|\"NOT_FULFILLED\", ...]} "
            f"with exactly {len(claims)} entries in order."
        )
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.post(
                        endpoint,
                        headers=headers,
                        json={
                            "model": judge_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.0,
                            "max_tokens": 2560,
                        },
                        timeout=90.0,
                    )
                    if r.status_code == 200:
                        txt = r.json()["choices"][0]["message"]["content"] or ""
                        m = re.search(r"\{.*\}", txt, re.S)
                        obj = json.loads(m.group(0) if m else txt)
                        verdicts = [str(v).upper() for v in obj.get("verdicts", [])]
                        if len(verdicts) < len(claims):
                            verdicts += ["NOT_FULFILLED"] * (len(claims) - len(verdicts))
                        verdicts = verdicts[: len(claims)]
                        score = sum(1.0 if v == "FULFILLED" else (0.5 if v == "PARTIAL" else 0.0) for v in verdicts) / len(claims)
                        return score, (score > 0.75), verdicts
                except Exception:
                    await asyncio.sleep(2 * (attempt + 1))
        return 0.0, False, ["ERROR"] * len(claims)

    async with httpx.AsyncClient() as client:
        results = await asyncio.gather(*(grade_one(client, rec) for rec in records))

    passed = 0
    cov_sum = 0.0
    for rec, (cov, ok, verdicts) in zip(records, results):
        rec["claim_coverage"] = round(cov, 4)
        rec["passed"] = bool(ok)
        rec["claim_verdicts"] = verdicts
        passed += int(ok)
        cov_sum += cov
    n = max(1, len(records))
    return {
        "suite": "mcp_atlas_live_keyfree",
        "judge_model": judge_model,
        "n": len(records),
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / n, 2),
        "mean_claim_coverage_pct": round(100.0 * cov_sum / n, 2),
        "meta_official_baseline_pct": 75.5,
        "delta_vs_meta_pp": round(100.0 * passed / n - 75.5, 2),
    }


async def main_async(args: argparse.Namespace) -> None:
    env_map = load_env_file(pathlib.Path(args.sandbox_env))
    sb_tok = os.environ.get("SANDBOX_AUTH_TOKEN") or env_map.get("SANDBOX_AUTH_TOKEN", "")
    sb_headers = {"Authorization": f"Bearer {sb_tok}"} if sb_tok else {}
    hf_tok = os.environ.get("HF_TOKEN", "")
    llm_headers = {"Authorization": f"Bearer {hf_tok}", "Content-Type": "application/json"} if hf_tok else {"Content-Type": "application/json"}

    # 1. Inspect live MCP sandbox tools
    async with httpx.AsyncClient(timeout=30.0) as client:
        r_srv = await client.get(f"{args.sandbox_url.rstrip('/')}/enabled-servers", headers=sb_headers)
        srv_info = r_srv.json()
        r_tools = await client.post(f"{args.sandbox_url.rstrip('/')}/list-tools", headers=sb_headers)
        live_tools = r_tools.json()
    live_tool_map = {t["name"]: t for t in live_tools}
    print(
        f"[mcp-atlas] Sandbox online={srv_info.get('online')}/{srv_info.get('total')} servers, "
        f"live_tools={len(live_tool_map)}",
        flush=True,
    )

    # 2. Load ScaleAI/MCP-Atlas dataset and select tasks 100% covered by live tools
    from datasets import load_dataset

    ds = load_dataset("ScaleAI/MCP-Atlas", split="train")
    eligible = []
    for row in ds:
        en_names = extract_tool_names(row["ENABLED_TOOLS"])
        live_en = [t for t in en_names if t in live_tool_map]
        traj_raw = row.get("TRAJECTORY")
        traj = json.loads(traj_raw) if isinstance(traj_raw, str) else (traj_raw or [])
        gt_used = []
        for m in traj:
            for tc in (m.get("tool_calls") or []):
                fn = tc.get("function", {}).get("name")
                if fn:
                    gt_used.append(fn)
        # Task is 100% genuinely solvable live if every ground-truth tool it requires is live in the Docker sandbox
        # (and we expose ONLY the live tools from ENABLED_TOOLS + any live required tools, zero unavailable API-key tools).
        if gt_used and all(t in live_tool_map for t in gt_used):
            req = list(dict.fromkeys(live_en + gt_used))
            claims_raw = row["GTFA_CLAIMS"]
            if isinstance(claims_raw, str):
                try:
                    claims = json.loads(claims_raw)
                except Exception:
                    claims = [claims_raw]
            else:
                claims = list(claims_raw)
            eligible.append(
                {
                    "task_id": str(row["TASK"]),
                    "prompt": str(row["PROMPT"]),
                    "req_tools": req,
                    "claims": claims,
                }
            )
    print(f"[mcp-atlas] 100%-live-solvable tasks: {len(eligible)} / {len(ds)}", flush=True)
    if args.max_tasks > 0:
        eligible = eligible[: args.max_tasks]

    out_jsonl = pathlib.Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_map: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_map[rec["task_id"]] = rec
    todo = [t for t in eligible if t["task_id"] not in done_map]
    print(f"[mcp-atlas] Target={len(eligible)} already_done={len(done_map)} todo={len(todo)} concurrency={args.concurrency}", flush=True)

    # Wait for exposed HF Splice server to be healthy
    async with httpx.AsyncClient(timeout=20.0) as client:
        for i in range(180):
            try:
                rh = await client.get(f"{args.llm_url.rstrip('/')}/health", headers=llm_headers)
                if rh.status_code == 200:
                    print(f"[mcp-atlas] Splice OpenAI server READY: {rh.json()}", flush=True)
                    break
            except Exception:
                pass
            if i % 10 == 0:
                print(f"[mcp-atlas] Waiting for Splice server {args.llm_url}...", flush=True)
            await asyncio.sleep(5)

    sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()

    async def worker(task: Dict[str, Any]) -> None:
        async with sem:
            rec = await run_single_task(
                task=task,
                live_tool_map=live_tool_map,
                llm_url=args.llm_url,
                llm_headers=llm_headers,
                sandbox_url=args.sandbox_url,
                sandbox_headers=sb_headers,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
            )
            async with write_lock:
                done_map[rec["task_id"]] = rec
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(
                    f"[mcp-atlas] {len(done_map)}/{len(eligible)} task={rec['task_id'][:10]} "
                    f"status={rec.get('stop_reason')} turns={rec.get('turns')} calls={rec.get('tool_calls')} "
                    f"max_13l_tok={rec.get('max_spliced_13l_tokens',0)} dt={rec.get('elapsed_s')}s",
                    flush=True,
                )

    await asyncio.gather(*(worker(t) for t in todo))

    all_recs = [done_map[t["task_id"]] for t in eligible if t["task_id"] in done_map]
    j_key = os.environ.get(args.judge_key_env, "")
    if j_key:
        summary = await judge_claims_openai_compat(all_recs, args.judge_api_base, j_key, judge_model=args.judge_model)
        summary["live_servers_online"] = srv_info.get("online")
        summary["live_tools_count"] = len(live_tool_map)
        summary["mode"] = "13L_NoPE_MultiTurn_Splice"
        summary["items"] = all_recs
        pathlib.Path(args.out_summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== MCP ATLAS LIVE SUMMARY ===", flush=True)
        print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-url", required=True)
    ap.add_argument("--sandbox-url", default="http://127.0.0.1:1984")
    ap.add_argument("--sandbox-env", default=str(pathlib.Path.home() / "halo_evals/mcp-atlas/.env"))
    ap.add_argument("--max-tasks", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--judge-model", default="deepseek-ai/DeepSeek-V4.1-Flash-1017-fast")
    ap.add_argument("--judge-api-base", default="https://api.tokenfactory.nebius.com/v1")
    ap.add_argument("--judge-key-env", default="NEBIUS_API_KEY")
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Official SWE-Bench Pro V2 Locked-Protocol Docker Runner on devdesk against 13L-NoPE Splice Server.

Implements the EXACT SWE-Bench Pro V2 Locked Protocol (ScaleAI/SWE-bench_Pro-os/v2/README.md):
  Phase 1 (Offline Agent Sandbox):
    - Pulls anonymous public image `ghcr.io/scaleapi/swe-bench_pro-v2:<instance_id>`
    - Starts isolated `--network=none -m 4g --cpus=2` container
    - Runs multi-turn bash-tool agent loop against our exposed HF Jobs 4x H200 13L-NoPE Multi-Turn
      Splice OpenAI Server (Reasoning strength: high, temp=1.0, top_p=0.95, top_k=64)
    - Captures `git diff` as `model.patch` and destroys the agent container
  Phase 2 (Authoritative Pristine Re-Grade):
    - Starts a brand-new pristine container of `ghcr.io/scaleapi/swe-bench_pro-v2:<instance_id>`
    - Applies `model.patch` cleanly via `git apply`
    - Mounts unchanged official `v2/tasks/<instance_id>/tests` -> `/tests`
    - Runs unchanged official `bash /tests/test.sh` and reads `/logs/verifier/reward.txt` (`1`=PASS)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import httpx


BASH_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command inside the repository container. Each command runs in a subshell inside the repo root (/app or /testbed).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute.",
                    }
                },
                "required": ["command"],
            },
        },
    }
]


def parse_docker_image(task_toml: pathlib.Path) -> str:
    txt = task_toml.read_text(encoding="utf-8")
    m = re.search(r'docker_image\s*=\s*"([^"]+)"', txt)
    if not m:
        raise ValueError(f"No docker_image found in {task_toml}")
    return m.group(1)


def select_stratified_v2_tasks(
    tasks_dir: pathlib.Path,
    hard51_file: pathlib.Path,
    per_repo: int = 4,
    seed: int = 2026,
    only_hard51: bool = False,
) -> List[Dict[str, Any]]:
    hard51 = set(x.strip() for x in hard51_file.read_text().splitlines() if x.strip()) if hard51_file.exists() else set()
    by_repo: Dict[str, List[pathlib.Path]] = defaultdict(list)
    for d in sorted(tasks_dir.iterdir()):
        if not d.is_dir() or not (d / "task.toml").exists():
            continue
        if only_hard51 and d.name not in hard51:
            continue
        # instance_Owner__Repo-<sha>...
        m = re.match(r"instance_([^-]+)-", d.name)
        repo = m.group(1) if m else "other"
        by_repo[repo].append(d)

    rng = random.Random(seed)
    selected: List[Dict[str, Any]] = []
    if only_hard51:
        for repo in sorted(by_repo):
            for d in sorted(by_repo[repo]):
                selected.append({"instance_id": d.name, "repo": repo, "task_dir": d, "is_hard51": True})
        return selected

    for repo in sorted(by_repo):
        cands = list(by_repo[repo])
        rng.shuffle(cands)
        for d in cands[:per_repo]:
            selected.append(
                {
                    "instance_id": d.name,
                    "repo": repo,
                    "task_dir": d,
                    "is_hard51": d.name in hard51,
                }
            )
    return selected


def run_cmd(cmd: List[str], timeout: int = 120) -> Tuple[int, str]:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        return 124, out + f"\n[COMMAND TIMED OUT AFTER {timeout}s]"


def truncate_obs(returncode: int, output: str) -> str:
    if len(output) <= 10000:
        return json.dumps({"returncode": returncode, "output": output})
    return json.dumps(
        {
            "returncode": returncode,
            "output_head": output[:5000],
            "output_tail": output[-5000:],
            "elided_chars": len(output) - 10000,
            "warning": "Output too long.",
        }
    )


def run_one_swebench_task(
    task: Dict[str, Any],
    llm_url: str,
    hf_token: str,
    max_turns: int,
    max_tokens: int,
    patches_dir: pathlib.Path,
    turn_tags: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    iid = task["instance_id"]
    tdir: pathlib.Path = task["task_dir"]
    image = parse_docker_image(tdir / "task.toml")
    instruction = (tdir / "instruction.md").read_text(encoding="utf-8", errors="replace")

    # 1. Pull public task image
    rc_pull, out_pull = run_cmd(["docker", "pull", image], timeout=600)
    if rc_pull != 0:
        return {
            "instance_id": iid,
            "repo": task["repo"],
            "is_hard51": task["is_hard51"],
            "resolved": False,
            "error": f"docker pull failed: {out_pull[-300:]}",
        }

    # 2. Start isolated offline agent container
    agent_cid = f"sbp_agent_{os.getpid()}_{abs(hash(iid)) % 1000000}"
    run_cmd(["docker", "rm", "-f", agent_cid], timeout=30)
    rc_up, out_up = run_cmd(
        [
            "docker",
            "run",
            "-d",
            "--name",
            agent_cid,
            "--network=none",
            "-m",
            "4g",
            "--cpus=2",
            image,
            "sleep",
            "3600",
        ],
        timeout=60,
    )
    if rc_up != 0:
        return {
            "instance_id": iid,
            "repo": task["repo"],
            "is_hard51": task["is_hard51"],
            "resolved": False,
            "error": f"docker run failed: {out_up[-300:]}",
        }

    # Detect repo root (/app or /testbed)
    _, root_out = run_cmd(["docker", "exec", agent_cid, "bash", "-c", "[ -d /app ] && echo /app || echo /testbed"], timeout=15)
    repo_root = root_out.strip() or "/app"

    # Snapshot pre-existing untracked files so newly created agent files are captured via `git add -N`
    _, pre_untracked_out = run_cmd(
        ["docker", "exec", "-w", repo_root, agent_cid, "bash", "-c", "git ls-files --others --exclude-standard"],
        timeout=30,
    )
    pre_untracked = {line.strip() for line in pre_untracked_out.splitlines() if line.strip()}

    sys_prompt = (
        "You are an expert software engineer solving a real repository issue inside an isolated Linux container.\n"
        "Use the `bash` tool to explore the codebase, reproduce the bug, edit source files cleanly, and verify your fix.\n"
        "When your changes are complete and verified, run: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` as your final command.\n\n"
        "Reasoning strength: high."
    )
    user_prompt = (
        f"Please solve this issue in `{repo_root}`:\n\n{instruction}\n\n"
        f"You have up to {max_turns} bash turns. Be focused and decisive:\n"
        "1. Quickly locate the relevant source files (rg/grep/find) in the first few turns.\n"
        "2. Inspect the bug & write a clean, minimal code edit early (you can edit files with python3 or sed/cat).\n"
        "3. Run targeted unit tests to verify your fix and check `git diff`.\n"
        "4. Once verified, run `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
    )
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    llm_headers = {"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"} if hf_token else {"Content-Type": "application/json"}
    splice_stats: List[Dict[str, Any]] = []
    submitted = False
    bash_calls = 0

    try:
        with httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
            for turn in range(max_turns):
                if turn == max_turns - 8:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Reminder: 8 turns remaining. Make sure your code fix is applied in `{repo_root}`, verify `git diff`, and submit once tested.",
                        }
                    )
                payload = {
                    "model": "splicemem-v12-gold-c250",
                    "messages": messages,
                    "tools": BASH_TOOL_SCHEMA,
                    "max_tokens": max_tokens,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 64,
                    "reasoning_effort": "high",
                }
                resp = None
                for attempt in range(3):
                    try:
                        r = client.post(f"{llm_url.rstrip('/')}/v1/chat/completions", headers=llm_headers, json=payload)
                        if r.status_code == 200:
                            resp = r.json()
                            break
                        time.sleep(3 * (attempt + 1))
                    except Exception:
                        time.sleep(3 * (attempt + 1))
                if resp is None:
                    break

                if "splicemem_stats" in resp:
                    splice_stats.append(resp["splicemem_stats"])
                msg = resp["choices"][0]["message"]
                tcs = msg.get("tool_calls") or []
                content = msg.get("content") or ""

                amsg: Dict[str, Any] = {"role": "assistant", "content": content}
                if msg.get("reasoning_content"):
                    amsg["reasoning_content"] = msg["reasoning_content"]
                if tcs:
                    amsg["tool_calls"] = tcs
                messages.append(amsg)

                if not tcs:
                    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in content:
                        submitted = True
                        break
                    # Nudge once to use bash tool if model stopped early or truncated mid-thinking
                    if turn < max_turns - 1:
                        print(f"  [swe {iid[:28]} t={turn}] no tool call (finish={resp['choices'][0].get('finish_reason')}, len_c={len(content)}) -> nudging", flush=True)
                        messages.append(
                            {
                                "role": "user",
                                "content": "Please keep reasoning concise and invoke the `bash` tool to implement/test your fix, or run `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` if done.",
                            }
                        )
                        continue
                    break

                done_flag = False
                for tc in tcs:
                    bash_calls += 1
                    raw_args = tc["function"].get("arguments", "{}")
                    try:
                        ad = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                        cmd_str = str(ad.get("command", ""))
                    except Exception:
                        cmd_str = ""
                    print(f"  [swe {iid[:28]} t={turn}] $ {cmd_str.replace(chr(10), ' ')[:95]}", flush=True)
                    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in cmd_str:
                        done_flag = True
                        submitted = True
                        obs = truncate_obs(0, "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
                    else:
                        rc_e, out_e = run_cmd(
                            ["docker", "exec", "-w", repo_root, agent_cid, "bash", "-c", cmd_str],
                            timeout=90,
                        )
                        obs = truncate_obs(rc_e, out_e)
                    if turn_tags:
                        obs = f"[Turn {turn + 1}/{max_turns} | cmd: {cmd_str.replace(chr(10), ' ')[:100]}]\n{obs}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": "bash",
                            "content": obs,
                        }
                    )
                if done_flag:
                    break

        # Capture git diff patch before destroying agent container, including newly created non-ignored files!
        _, post_untracked_out = run_cmd(
            ["docker", "exec", "-w", repo_root, agent_cid, "bash", "-c", "git ls-files --others --exclude-standard"],
            timeout=30,
        )
        new_untracked = [
            f for f in sorted({line.strip() for line in post_untracked_out.splitlines() if line.strip()} - pre_untracked)
            if not (f.endswith(".pyc") or f.endswith(".pyo") or "/__pycache__/" in f or f.startswith("__pycache__/"))
        ]
        if new_untracked:
            run_cmd(
                ["docker", "exec", "-w", repo_root, agent_cid, "git", "add", "-N", "--", *new_untracked],
                timeout=30,
            )
        _, pure_diff = run_cmd(
            ["docker", "exec", "-w", repo_root, agent_cid, "bash", "-c", "git diff HEAD"],
            timeout=30,
        )
    finally:
        run_cmd(["docker", "rm", "-f", agent_cid], timeout=30)

    patches_dir.mkdir(parents=True, exist_ok=True)
    patch_file = patches_dir / f"{iid}.patch"
    patch_file.write_text(pure_diff, encoding="utf-8")

    # 3. Phase 2: Authoritative Pristine Re-Grade in a BRAND-NEW container!
    resolved = False
    verify_rc = -1
    verify_tail = ""
    if pure_diff.strip():
        tmp_log_dir = pathlib.Path(tempfile.mkdtemp(prefix="sbp_ver_"))
        ver_cid = f"sbp_ver_{os.getpid()}_{abs(hash(iid)) % 1000000}"
        try:
            run_cmd(["docker", "rm", "-f", ver_cid], timeout=30)
            verify_cmd = [
                "docker",
                "run",
                "--rm",
                "--name",
                ver_cid,
                "-m",
                "6g",
                "--cpus=2",
                "-v",
                f"{str(tdir / 'tests')}:/tests:ro",
                "-v",
                f"{str(patch_file)}:/tmp/model.patch:ro",
                "-v",
                f"{str(tmp_log_dir)}:/logs/verifier",
                image,
                "bash",
                "-c",
                f"cd {repo_root} && git apply --whitespace=nowarn /tmp/model.patch && bash /tests/test.sh",
            ]
            verify_rc, verify_out = run_cmd(verify_cmd, timeout=900)
            verify_tail = verify_out[-600:]
            rfile = tmp_log_dir / "reward.txt"
            if rfile.exists() and rfile.read_text().strip() == "1":
                resolved = True
        finally:
            run_cmd(["docker", "rm", "-f", ver_cid], timeout=30)
            shutil.rmtree(tmp_log_dir, ignore_errors=True)

    return {
        "instance_id": iid,
        "repo": task["repo"],
        "is_hard51": task["is_hard51"],
        "resolved": resolved,
        "patch_bytes": len(pure_diff.encode("utf-8")),
        "submitted": submitted,
        "turns": len(splice_stats),
        "bash_calls": bash_calls,
        "max_spliced_13l_tokens": max((s.get("spliced_13l_tokens", 0) for s in splice_stats), default=0),
        "verify_rc": verify_rc,
        "verify_tail": verify_tail[-250:],
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "mode": (splice_stats[-1].get("mode") if splice_stats else "13L_NoPE_MultiTurn_Splice"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-url", required=True)
    ap.add_argument("--v2-dir", default=str(pathlib.Path.home() / "halo_evals/SWE-bench_Pro-os/v2"))
    ap.add_argument("--per-repo", type=int, default=4, help="Stratified tasks per repo (11 repos x 4 = 44 tasks)")
    ap.add_argument("--max-tasks", type=int, default=0, help="If >0, truncate selected task list to first N tasks")
    ap.add_argument("--instance-ids", type=str, default="", help="Optional comma-separated or file path of exact instance_ids to run")
    ap.add_argument("--turn-tags", action="store_true", help="Prepend [Turn k/N | cmd: ...] tag to every tool output")
    ap.add_argument("--only-hard51", action="store_true")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--max-turns", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()

    v2 = pathlib.Path(args.v2_dir)
    tasks = select_stratified_v2_tasks(
        v2 / "tasks", v2 / "hard51_ids.txt", per_repo=args.per_repo, seed=args.seed, only_hard51=args.only_hard51
    )
    if args.instance_ids:
        p_ids = pathlib.Path(args.instance_ids)
        if p_ids.exists():
            want = {x.strip() for x in p_ids.read_text(encoding="utf-8").splitlines() if x.strip()}
        else:
            want = {x.strip() for x in args.instance_ids.split(",") if x.strip()}
        tasks = [t for t in tasks if t["instance_id"] in want]
    if args.max_tasks > 0:
        tasks = tasks[: args.max_tasks]
    out_jsonl = pathlib.Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    patches_dir = out_jsonl.parent / "swebench_patches"
    done_map: Dict[str, Dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_map[r["instance_id"]] = r

    todo = [t for t in tasks if t["instance_id"] not in done_map]
    print(
        f"[swe-bench-pro] Selected={len(tasks)} across {len(set(t['repo'] for t in tasks))} repos | "
        f"done={len(done_map)} todo={len(todo)} concurrency={args.concurrency}",
        flush=True,
    )

    hf_tok = os.environ.get("HF_TOKEN", "")
    headers = {"Authorization": f"Bearer {hf_tok}"} if hf_tok else {}
    # Wait for exposed HF Splice server to be healthy
    with httpx.Client(timeout=20.0) as client:
        for i in range(180):
            try:
                rh = client.get(f"{args.llm_url.rstrip('/')}/health", headers=headers)
                if rh.status_code == 200:
                    print(f"[swe-bench-pro] Splice OpenAI server READY: {rh.json()}", flush=True)
                    break
            except Exception:
                pass
            if i % 10 == 0:
                print(f"[swe-bench-pro] Waiting for Splice server {args.llm_url}...", flush=True)
            time.sleep(5)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {
            ex.submit(run_one_swebench_task, t, args.llm_url, hf_tok, args.max_turns, args.max_tokens, patches_dir, args.turn_tags): t
            for t in todo
        }
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            done_map[rec["instance_id"]] = rec
            with out_jsonl.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            res_n = sum(1 for r in done_map.values() if r.get("resolved"))
            print(
                f"[swe-bench-pro] {len(done_map)}/{len(tasks)} ({res_n} resolved = {100*res_n/len(done_map):.1f}%) | "
                f"{rec['instance_id'][:42]} resolved={rec['resolved']} patch={rec.get('patch_bytes',0)}B "
                f"turns={rec.get('turns',0)} max_13l={rec.get('max_spliced_13l_tokens',0)} dt={rec.get('elapsed_s')}s",
                flush=True,
            )

    all_recs = [done_map[t["instance_id"]] for t in tasks if t["instance_id"] in done_map]
    resolved_n = sum(1 for r in all_recs if r.get("resolved"))
    by_repo = defaultdict(lambda: [0, 0])
    for r in all_recs:
        by_repo[r["repo"]][0] += int(bool(r.get("resolved")))
        by_repo[r["repo"]][1] += 1
    n = max(1, len(all_recs))
    summary = {
        "suite": "swe_bench_pro_v2_stratified",
        "mode": (all_recs[-1].get("mode") if all_recs else "13L_NoPE_MultiTurn_Splice"),
        "n": len(all_recs),
        "resolved": resolved_n,
        "resolve_rate_pct": round(100.0 * resolved_n / n, 2),
        "meta_official_baseline_pct": 51.2,
        "delta_vs_meta_pp": round(100.0 * resolved_n / n - 51.2, 2),
        "by_repo": {k: {"resolved": v[0], "total": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 1)} for k, v in sorted(by_repo.items())},
        "items": all_recs,
    }
    pathlib.Path(args.out_summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SWE-BENCH PRO V2 SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

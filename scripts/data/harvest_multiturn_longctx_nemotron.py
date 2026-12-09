"""4-GPU vLLM multi-turn & long-context harvester extending our multi-domain (`prose`, `software`, `agentic`,
`structured`) corpus with:
  1. Multi-turn conversations (2nd, 3rd, and 4th user prompts in the SAME evolving context, e.g. follow-up code
     refactors, agentic tool-output -> next-action loops, iterative JSON/SQL schema migrations, and prose critiques),
     where ALL assistant turns are generated on-policy by `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`!
  2. Multi-length context prefixes spanning short (`64–256` tokens), medium (`512–1,536` tokens), and long (`2,048–6,144+`
     tokens) contexts across `prose`, `software`, `agentic`, and `structured`."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from scripts.data.harvest_multidomain_nemotron_vllm import (
    _forbidden_benchmark_substrings,
    _is_clean_prompt,
    _prompt_digest,
)

_FOLLOWUP_TEMPLATES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "prose": (
        (
            "Good analysis. Now challenge two assumptions in your response above under a regional network partition and propose concrete quantitative guardrails.",
            "Turn that into an incident-response runbook with explicit trigger thresholds, blast-radius bounds, and rollback criteria.",
            "Finally, condense the entire discussion above into a crisp 6-bullet executive decision memo comparing cost, tail latency, and operational risk.",
        ),
        (
            "Expand on the second trade-off you identified above with a concrete numerical throughput and memory calculation.",
            "Suppose traffic spikes 5x while background compaction is running—walk through which bottleneck saturates first in the design above and how to mitigate it.",
            "Synthesize our full 3-turn architectural thread into a final prioritized engineering roadmap with verification milestones.",
        ),
    ),
    "software": (
        (
            "Now refactor the implementation you wrote above for high-concurrency thread safety and eliminate avoidable allocations on the hot path.",
            "Add a comprehensive deterministic unit & edge-case test suite (covering empty inputs, boundary overflows, cancellation, and contention) for the refactored code above.",
            "Profile the asymptotic time/space complexity of every method in the final module above and show a minimal benchmark harness measuring p50/p99 latency.",
        ),
        (
            "A production user reported a subtle race or corner-case bug under partial failure in the code above. Identify two plausible failure modes and patch the implementation cleanly.",
            "Extend the patched implementation above with typed configuration dataclasses, structured logging hooks, and graceful timeout handling.",
            "Write a clean CLI entrypoint and usage example wiring together everything we built in the turns above.",
        ),
    ),
    "agentic": (
        (
            'Tool Observation: `{"status": "ok", "latency_p99_ms": 389.4, "error_rate": 0.042, "throttled_shards": [2, 5], "quota_remaining": 4}`.\nBased on this observation and your previous step, emit the next structured JSON tool call (or parallel tool calls) and explain the updated state.',
            'Tool Observation: `{"status": "partial_conflict", "failed_shard": 5, "reason": "lease_held_by_compactor", "retry_after_ms": 1200}`.\nAdapt your plan to handle this tool failure without violating safety constraints, and emit the recovery JSON tool invocation.',
            'Tool Observation: `{"status": "healthy", "latency_p99_ms": 41.8, "error_rate": 0.0003, "all_shards_synced": true}`.\nVerify all post-conditions across our full multi-step session and emit the final structured JSON completion report.',
        ),
        (
            'Environment Feedback: `{"exit_code": 1, "stderr": "ValidationError: missing required field `idempotency_key` in payload", "attempt": 1}`.\nDiagnose the tool error from your previous call and emit the corrected JSON tool call.',
            'Environment Feedback: `{"exit_code": 0, "stdout": "{"records_matched": 148, "next_cursor": "cur_9f82a", "has_more": true}"}`.\nContinue the multi-step agent loop bypaginating/aggregating via the next tool call or state update.',
            'Environment Feedback: `{"exit_code": 0, "stdout": "{"records_matched": 37, "next_cursor": null, "has_more": false}"}`.\nClose out the agentic workflow with a validated JSON summary of all 185 records and actions taken.',
        ),
    ),
    "structured": (
        (
            "Evolve the schema/specification you just produced to v2: add multi-tenant partitioning, audit-trail timestamps, and backward-compatible default fields. Output strictly valid structured code/JSON/SQL.",
            "Generate three realistic edge-case structured payloads (including boundary values, nulls/optionals, and nested arrays) that validate cleanly against your v2 specification above.",
            "Write an automated migration & validation spec (SQL `ALTER TABLE` / transactional migration + JSON Schema diff summary) bridging v1 (Turn 1) to v2 (Turn 2).",
        ),
        (
            "Convert the structured specification from your previous reply into a companion Kubernetes + Prometheus YAML manifest with explicit resource quotas and alert rules.",
            "Now emit a strict JSON Schema (Draft 2020-12) that validates every field, enum, and numeric bound of the configuration we designed above.",
            "Produce a compact JSON diff & capacity table summarizing every constraint across Turns 1–3.",
        ),
    ),
}


def _collect_multiturn_and_longctx_seeds(
    num_multiturn: int,
    num_longctx: int,
    *,
    existing_eval_jsonl: str | None,
    existing_seed_jsonl: str | None,
    dataset_cache: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from datasets import load_dataset  # noqa: PLC0415 — optional data-harvest dependency

    forbidden_subs = _forbidden_benchmark_substrings()
    seen: set[str] = set()
    for pth in (existing_eval_jsonl, existing_seed_jsonl):
        if pth and Path(pth).exists():
            for line in Path(pth).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    seen.add(obj.get("sha256") or _prompt_digest(obj["prompt"]))

    ds_ultra = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, cache_dir=dataset_cache)
    ds_magi = load_dataset(
        "ise-uiuc/Magicoder-Evol-Instruct-110K", split="train", streaming=True, cache_dir=dataset_cache
    )
    ds_glaive = load_dataset(
        "glaiveai/glaive-function-calling-v2", split="train", streaming=True, cache_dir=dataset_cache
    )
    ds_hermes = load_dataset("NousResearch/Hermes-3-Dataset", split="train", streaming=True, cache_dir=dataset_cache)

    # 1. Multi-turn 2-, 3-, and 4-turn conversations across all 4 domains
    mt_per_dom = num_multiturn // 4
    mt_items: list[dict[str, Any]] = []

    # Authentic multi-turn user sequences from UltraChat (prose) and Hermes-3 (agentic/structured) + Magicoder/Glaive
    ultra_iter = iter(ds_ultra)
    hermes_iter = iter(ds_hermes)
    magi_iter = iter(ds_magi)
    glaive_iter = iter(ds_glaive)

    dom_buckets: dict[str, list[dict[str, Any]]] = {d: [] for d in ("prose", "software", "agentic", "structured")}

    # Prose multi-turn: pull real 2..4 user turns directly from UltraChat multi-turn threads (or template fallback)
    while len(dom_buckets["prose"]) < mt_per_dom:
        row = next(ultra_iter)
        msgs = row.get("messages") or []
        user_turns = [m["content"].strip() for m in msgs if m.get("role") == "user" and m.get("content")]
        if not user_turns or not _is_clean_prompt(user_turns[0], seen, forbidden_subs, min_chars=32, max_chars=2200):
            continue
        target_turns = 2 + (len(dom_buckets["prose"]) % 3)  # cycles 2, 3, 4 turns!
        if len(user_turns) >= target_turns and all(20 <= len(u) <= 1800 for u in user_turns[:target_turns]):
            chosen = user_turns[:target_turns]
        else:
            tmpl = _FOLLOWUP_TEMPLATES["prose"][len(dom_buckets["prose"]) % len(_FOLLOWUP_TEMPLATES["prose"])]
            chosen = [user_turns[0], *tmpl[: target_turns - 1]]
        d = _prompt_digest(chosen[0])
        seen.add(d)
        dom_buckets["prose"].append({"domain": "prose", "user_turns": chosen, "num_turns": len(chosen), "sha256": d})

    # Software multi-turn: 2, 3, and 4 turns
    while len(dom_buckets["software"]) < mt_per_dom:
        row = next(magi_iter)
        p0 = str(row.get("instruction") or "").strip()
        if not _is_clean_prompt(p0, seen, forbidden_subs, min_chars=32, max_chars=2400):
            continue
        target_turns = 2 + (len(dom_buckets["software"]) % 3)
        tmpl = _FOLLOWUP_TEMPLATES["software"][len(dom_buckets["software"]) % len(_FOLLOWUP_TEMPLATES["software"])]
        chosen = [p0, *tmpl[: target_turns - 1]]
        d = _prompt_digest(p0)
        seen.add(d)
        dom_buckets["software"].append(
            {"domain": "software", "user_turns": chosen, "num_turns": len(chosen), "sha256": d}
        )

    # Agentic multi-turn: 2, 3, and 4 turns (tool schema + user request -> tool observation -> recovery/next tool -> summary)
    while len(dom_buckets["agentic"]) < mt_per_dom:
        row = next(glaive_iter)
        sys_p = str(row.get("system") or "").replace("SYSTEM:", "").strip()
        chat = str(row.get("chat") or "")
        if "USER:" not in chat:
            continue
        raw_u_parts = [
            seg.split("ASSISTANT:", 1)[0].split("<|endoftext|>", 1)[0].strip() for seg in chat.split("USER:")[1:]
        ]
        raw_u_parts = [u for u in raw_u_parts if u]
        if not raw_u_parts:
            continue
        p0 = f"{sys_p}\n\nUser request: {raw_u_parts[0]}" if sys_p else raw_u_parts[0]
        if not _is_clean_prompt(p0, seen, forbidden_subs, min_chars=40, max_chars=2400):
            continue
        target_turns = 2 + (len(dom_buckets["agentic"]) % 3)
        tmpl = _FOLLOWUP_TEMPLATES["agentic"][len(dom_buckets["agentic"]) % len(_FOLLOWUP_TEMPLATES["agentic"])]
        if len(raw_u_parts) >= target_turns and all(16 <= len(u) <= 1500 for u in raw_u_parts[1:target_turns]):
            chosen = [p0, *raw_u_parts[1:target_turns]]
        else:
            chosen = [p0, *tmpl[: target_turns - 1]]
        d = _prompt_digest(p0)
        seen.add(d)
        dom_buckets["agentic"].append(
            {"domain": "agentic", "user_turns": chosen, "num_turns": len(chosen), "sha256": d}
        )

    # Structured multi-turn: 2, 3, and 4 turns
    struct_kw = ("json", "yaml", "sql", "schema", "xml", "table", "manifest", "ddl", "csv")
    while len(dom_buckets["structured"]) < mt_per_dom:
        try:
            row = next(hermes_iter)
            convs = row.get("conversations") or []
            u_turns = [
                str(m.get("value") or m.get("content") or "").strip()
                for m in convs
                if str(m.get("from") or m.get("role") or "").lower() in ("human", "user")
            ]
            u_turns = [u for u in u_turns if u]
            if not u_turns or not any(k in u_turns[0].lower() for k in struct_kw):
                continue
            p0 = u_turns[0]
        except StopIteration:
            row = next(ultra_iter)
            msgs = row.get("messages") or []
            u_turns = [m["content"].strip() for m in msgs if m.get("role") == "user" and m.get("content")]
            if not u_turns:
                continue
            p0 = u_turns[0] + "\n\nOutput strictly as a normalized JSON Schema and SQL DDL specification."
        if not _is_clean_prompt(p0, seen, forbidden_subs, min_chars=40, max_chars=2400):
            continue
        target_turns = 2 + (len(dom_buckets["structured"]) % 3)
        tmpl = _FOLLOWUP_TEMPLATES["structured"][
            len(dom_buckets["structured"]) % len(_FOLLOWUP_TEMPLATES["structured"])
        ]
        chosen = [p0, *tmpl[: target_turns - 1]]
        d = _prompt_digest(p0)
        seen.add(d)
        dom_buckets["structured"].append(
            {"domain": "structured", "user_turns": chosen, "num_turns": len(chosen), "sha256": d}
        )

    for i in range(mt_per_dom):
        for dom in ("prose", "software", "agentic", "structured"):
            mt_items.append(dom_buckets[dom][i])

    # 2. Long-context single & 2-turn items (2,048 to 6,144+ tokens!) by concatenating cohesive domain documents/files
    lc_per_dom = num_longctx // 4
    lc_items: list[dict[str, Any]] = []
    for dom in ("prose", "software", "agentic", "structured"):
        pool_texts: list[str] = [it["user_turns"][0] for it in dom_buckets[dom]]
        for idx in range(lc_per_dom):
            # Vary target char length across ~6,000 chars (~1.8K tok), ~12,000 chars (~3.5K tok), and ~18,000 chars (~5.2K tok)
            target_chars = (6500, 12500, 18500)[idx % 3]
            acc_chunks: list[str] = []
            cur_chars = 0
            k = 0
            while cur_chars < target_chars:
                piece = pool_texts[(idx * 7 + k * 13) % len(pool_texts)]
                acc_chunks.append(f"--- Context Document #{k + 1} ---\n{piece}")
                cur_chars += len(piece)
                k += 1
            synthesis_q = {
                "prose": "Cross-reference all context documents above: synthesize their common architectural principles, resolve contradictions, and provide an integrated operational recommendation.",
                "software": "Integrate the modules and specifications across all context files above into a unified, well-typed Python library with cohesive interfaces and error handling.",
                "agentic": "Review all prior tool schemas and session logs above, identify unresolved tasks, and emit the consolidated JSON `tool_calls` execution plan.",
                "structured": "Unify all specifications above into a single normalized enterprise JSON Schema + PostgreSQL DDL migration script with zero naming collisions.",
            }[dom]
            long_p0 = "\n\n".join(acc_chunks) + f"\n\n=== Master Task ===\n{synthesis_q}"
            follow = _FOLLOWUP_TEMPLATES[dom][idx % len(_FOLLOWUP_TEMPLATES[dom])][0]
            turns = [long_p0, follow] if (idx % 2 == 0) else [long_p0]
            d = _prompt_digest(long_p0[:512] + f"_lc_{dom}_{idx}")
            lc_items.append(
                {"domain": dom, "user_turns": turns, "num_turns": len(turns), "sha256": d, "long_context": True}
            )

    print(
        f"[multiturn-harvest] Prepared {len(mt_items)} multi-turn (2..4 turns) + {len(lc_items)} long-context items."
    )
    return mt_items, lc_items


def _assistant_dict_from_raw(raw_reply: str, *, uses_reasoning_field: bool = True) -> dict[str, str]:
    if not uses_reasoning_field:
        return {"role": "assistant", "content": raw_reply}
    if "</think>" in raw_reply:
        reasoning, _, answer = raw_reply.partition("</think>")
        return {"role": "assistant", "reasoning_content": reasoning, "content": answer}
    return {"role": "assistant", "reasoning_content": raw_reply, "content": ""}


def _worker_multiturn(
    gpu_id: int,
    model_path: str,
    shard_items: list[dict[str, Any]],
    shard_out: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    from vllm import LLM, SamplingParams  # noqa: PLC0415 — optional vLLM-image dependency

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    uses_reasoning_field = "reasoning_content" in str(getattr(tokenizer, "chat_template", "") or "")
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_model_len=8192,
        max_num_seqs=128,
        trust_remote_code=True,
        enforce_eager=False,
    )

    # Track live conversation histories across up to 4 turns in batched waves!
    histories: list[list[dict[str, str]]] = [[] for _ in shard_items]
    active: list[bool] = [True] * len(shard_items)
    max_turns = max((len(it["user_turns"]) for it in shard_items), default=0)

    for turn_idx in range(max_turns):
        batch_indices: list[int] = []
        batch_rendered: list[str] = []
        for i, it in enumerate(shard_items):
            if not active[i] or turn_idx >= len(it["user_turns"]):
                continue
            cand_msgs = [*histories[i], {"role": "user", "content": it["user_turns"][turn_idx]}]
            rendered = tokenizer.apply_chat_template(cand_msgs, tokenize=False, add_generation_prompt=True)
            n_tok = len(tokenizer(rendered, add_special_tokens=False).input_ids)
            # Leave at least 512 tokens of room inside 8192 context
            if n_tok > 7550:
                active[i] = False
                continue
            histories[i] = cand_msgs
            batch_indices.append(i)
            batch_rendered.append(rendered)

        if not batch_indices:
            break

        # Cap per-turn tokens to 448 on multi-turn waves so 4 turns (4 * ~450 + prompts) span 1,200..7,800 tokens cleanly
        per_turn_max = 448 if turn_idx < max_turns - 1 else 512
        outs = llm.generate(batch_rendered, SamplingParams(temperature=0.0, max_tokens=per_turn_max))
        for i, out in zip(batch_indices, outs, strict=True):
            if not out.outputs or not out.outputs[0].text.strip():
                active[i] = False
                continue
            histories[i].append(
                _assistant_dict_from_raw(out.outputs[0].text, uses_reasoning_field=uses_reasoning_field)
            )

    out_file = Path(shard_out)
    written = 0
    with out_file.open("w", encoding="utf-8") as handle:
        for it, msgs in zip(shard_items, histories, strict=True):
            n_asst = sum(1 for m in msgs if m["role"] == "assistant")
            if n_asst < 1:
                continue
            row = {
                "messages": msgs,
                "domain": it["domain"],
                "num_turns": n_asst,
                "long_context": bool(it.get("long_context", False)),
                "prompt_sha256": it["sha256"],
            }
            handle.write(json.dumps(row) + "\n")
            written += 1
        handle.flush()
    print(f"[GPU {gpu_id}] Wrote {written} multi-turn / long-context conversations -> {shard_out}", flush=True)
    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--existing-eval-jsonl", default=None)
    parser.add_argument("--existing-seed-jsonl", default=None)
    parser.add_argument("--num-multiturn", type=int, default=1600)
    parser.add_argument("--num-longctx", type=int, default=800)
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--extract-seeds-only", action="store_true")
    parser.add_argument("--run-vllm-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_path = out_dir / "seed_multiturn_longctx.jsonl"

    if not args.run_vllm_only:
        mt_items, lc_items = _collect_multiturn_and_longctx_seeds(
            args.num_multiturn,
            args.num_longctx,
            existing_eval_jsonl=args.existing_eval_jsonl,
            existing_seed_jsonl=args.existing_seed_jsonl,
            dataset_cache=str(out_dir / "ds_cache"),
        )
        all_items = mt_items + lc_items
        with seed_path.open("w", encoding="utf-8") as handle:
            for idx, item in enumerate(all_items):
                handle.write(json.dumps({"id": idx, **item}) + "\n")
        if args.extract_seeds_only:
            print(f"MULTITURN_SEEDS_EXTRACTED: total={len(all_items)}")
            return
    else:
        all_items = [json.loads(line) for line in seed_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    ctx = mp.get_context("spawn")
    procs = []
    shard_paths = []
    for gpu_id in range(args.num_gpus):
        shard = all_items[gpu_id :: args.num_gpus]
        sp = str(out_dir / f"multiturn_shard_{gpu_id}.jsonl")
        shard_paths.append(sp)
        p = ctx.Process(target=_worker_multiturn, args=(gpu_id, args.model_path, shard, sp))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Multi-turn vLLM worker failed with exit code {p.exitcode}")

    merged = out_dir / "train_multiturn_longctx_onpolicy.jsonl"
    cnt = 0
    turn_hist: dict[int, int] = {}
    with merged.open("w", encoding="utf-8") as out_h:
        for sp in shard_paths:
            for line in Path(sp).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                t = int(obj.get("num_turns", 1))
                turn_hist[t] = turn_hist.get(t, 0) + 1
                out_h.write(line + "\n")
                cnt += 1
    print(f"MULTITURN_LONGCTX_COMPLETE: total={cnt} turn_distribution={turn_hist} -> {merged}")


if __name__ == "__main__":
    main()

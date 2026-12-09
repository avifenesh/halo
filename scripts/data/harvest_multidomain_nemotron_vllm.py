"""4-GPU data-parallel vLLM multi-domain harvester generating SHA-256-disjoint on-policy greedy completions from
NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 across four balanced production domains:
  1. `prose`      (technical writing, architecture analysis, summarization, reasoning QA — UltraChat 200k + Llama-Nemotron chat/science)
  2. `software`   (Python/Rust/C++/TypeScript/Go algorithms, systems refactoring, debugging — Llama-Nemotron code + Magicoder-Evol-Instruct)
  3. `agentic`    (multi-tool function calling, ReAct/tool traces, JSON tool schemas & arguments — Glaive Function Calling v2 + Hermes-3 agentic/tool)
  4. `structured` (strict JSON Schema, SQL DDL/query plans, Kubernetes/Prometheus YAML, tabular extraction — Hermes-3 structured + curated schema synthesis)

Guarantees zero SHA-256 prompt overlap against BOTH `eval_holdout_64.jsonl` AND all prompts produced by `domain_prompt_builder.py`."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from scripts.inference.domain_prompt_builder import _CODE_CORPUS, _DOMAIN_TASKS, _PROSE_CORPUS, _STRUCTURED_CORPUS


def _prompt_digest(text: str) -> str:
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _forbidden_benchmark_substrings() -> tuple[str, ...]:
    pieces: list[str] = []
    for s in (*_PROSE_CORPUS, *_CODE_CORPUS, *_STRUCTURED_CORPUS):
        pieces.append(" ".join(s.strip().lower().split())[:80])
    for tasks in _DOMAIN_TASKS.values():
        for t in tasks:
            pieces.append(" ".join(t.strip().lower().split())[:80])
    return tuple(p for p in pieces if p)


def _is_clean_prompt(
    text: str, seen: set[str], forbidden_subs: tuple[str, ...], *, min_chars: int = 48, max_chars: int = 8000
) -> bool:
    s = text.strip()
    if len(s) < min_chars or len(s) > max_chars:
        return False
    norm = " ".join(s.lower().split())
    for sub in forbidden_subs:
        if sub in norm:
            return False
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
    return digest not in seen


def _extract_first_user_from_messages(msgs: Any) -> str:
    if not isinstance(msgs, list):
        return ""
    sys_txt = ""
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = (m.get("role") or m.get("from") or "").lower()
        val = (m.get("content") or m.get("value") or "").strip()
        if role == "system" and val:
            sys_txt = val
        elif role in ("user", "human") and val:
            return f"{sys_txt}\n\n{val}".strip() if sys_txt else val
    return ""


def _collect_multidomain_prompts(
    total_train: int,
    *,
    existing_eval_jsonl: str | None,
    dataset_cache: str | None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    from datasets import load_dataset  # noqa: PLC0415

    forbidden_subs = _forbidden_benchmark_substrings()
    seen: set[str] = set()
    eval_rows: list[dict[str, str]] = []

    if existing_eval_jsonl and Path(existing_eval_jsonl).exists():
        for line in Path(existing_eval_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            p = obj["prompt"]
            d = _prompt_digest(p)
            seen.add(d)
            eval_rows.append({"prompt": p, "domain": obj.get("domain", "prose"), "sha256": d})

    per_domain = total_train // 4
    quotas = {
        "prose": per_domain,
        "software": per_domain,
        "agentic": per_domain,
        "structured": total_train - 3 * per_domain,
    }
    collected: dict[str, list[dict[str, str]]] = {k: [] for k in quotas}

    def _try_add(domain: str, text: str) -> bool:
        if len(collected[domain]) >= quotas[domain]:
            return False
        if not _is_clean_prompt(text, seen, forbidden_subs):
            return False
        d = _prompt_digest(text)
        seen.add(d)
        collected[domain].append({"prompt": text.strip(), "domain": domain, "sha256": d})
        return True

    # 1. SOFTWARE: nvidia/Llama-Nemotron-Post-Training-Dataset (code) + ise-uiuc/Magicoder-Evol-Instruct-110K
    print("[harvest] Streaming software prompts...")
    try:
        ds_nem_code = load_dataset(
            "nvidia/Llama-Nemotron-Post-Training-Dataset", split="code", streaming=True, cache_dir=dataset_cache
        )
        for row in ds_nem_code:
            inp = row.get("input")
            p = _extract_first_user_from_messages(inp) if isinstance(inp, list) else str(inp or "").strip()
            _try_add("software", p)
            if len(collected["software"]) >= quotas["software"] // 2:
                break
    except Exception as exc:
        print(f"[harvest] warn Llama-Nemotron code: {exc}")

    ds_magi = load_dataset(
        "ise-uiuc/Magicoder-Evol-Instruct-110K", split="train", streaming=True, cache_dir=dataset_cache
    )
    for row in ds_magi:
        if len(collected["software"]) >= quotas["software"]:
            break
        _try_add("software", str(row.get("instruction") or ""))

    # 2. AGENTIC (tool/function-calling, multi-step planning, environment observations) & STRUCTURED (JSON/YAML/SQL/XML):
    print("[harvest] Streaming agentic & structured prompts...")
    ds_glaive = load_dataset(
        "glaiveai/glaive-function-calling-v2", split="train", streaming=True, cache_dir=dataset_cache
    )
    for row in ds_glaive:
        if len(collected["agentic"]) >= (quotas["agentic"] * 2) // 3:
            break
        sys_p = str(row.get("system") or "").replace("SYSTEM:", "").strip()
        chat = str(row.get("chat") or "")
        if "USER:" not in chat:
            continue
        first_turn = chat.split("USER:", 1)[1]
        for sep in ("ASSISTANT:", "<|endoftext|>"):
            if sep in first_turn:
                first_turn = first_turn.split(sep, 1)[0]
        user_q = first_turn.strip()
        if not user_q:
            continue
        full_agent_prompt = (
            f"{sys_p}\n\nUser request: {user_q}\n"
            "If a tool call is appropriate, emit the structured JSON tool invocation and arguments cleanly; otherwise answer directly."
            if sys_p
            else user_q
        )
        _try_add("agentic", full_agent_prompt)

    ds_hermes = load_dataset("NousResearch/Hermes-3-Dataset", split="train", streaming=True, cache_dir=dataset_cache)
    structured_keywords = (
        "json",
        "yaml",
        "sql",
        "schema",
        "csv",
        "xml",
        "table",
        "toml",
        "graphql",
        "manifest",
        "ddl",
    )
    agentic_keywords = ("tool", "function", "agent", "action:", "observation:", "api", "endpoint", "plan", "workflow")
    for row in ds_hermes:
        if len(collected["agentic"]) >= quotas["agentic"] and len(collected["structured"]) >= quotas["structured"]:
            break
        p = _extract_first_user_from_messages(row.get("conversations"))
        if not p:
            continue
        low = p.lower()
        if len(collected["structured"]) < quotas["structured"] and any(k in low for k in structured_keywords):
            _try_add("structured", p)
        elif len(collected["agentic"]) < quotas["agentic"] and any(k in low for k in agentic_keywords):
            _try_add("agentic", p)

    # 3. PROSE (+ top up structured/agentic if needed from UltraChat 200k with explicit structured formatting directives)
    print("[harvest] Streaming prose & topping up quotas from UltraChat 200k...")
    ds_ultra = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, cache_dir=dataset_cache)
    struct_wrappers = (
        "\n\nRespond strictly as a valid, nested JSON object with explicit typed fields and no markdown prose outside the JSON.",
        "\n\nRespond strictly with a valid YAML configuration manifest and a companion PostgreSQL DDL schema.",
        "\n\nRespond with a normalized SQL schema (`CREATE TABLE`, indexes, and two analytical `WITH` CTE queries) plus a JSON summary.",
    )
    s_idx = 0
    for row in ds_ultra:
        if all(len(collected[k]) >= quotas[k] for k in quotas):
            break
        p = _extract_first_user_from_messages(row.get("messages"))
        if not p:
            continue
        low = p.lower()
        if len(collected["structured"]) < quotas["structured"]:
            if any(k in low for k in structured_keywords):
                _try_add("structured", p)
            else:
                wrapped = p + struct_wrappers[s_idx % len(struct_wrappers)]
                if _try_add("structured", wrapped):
                    s_idx += 1
        elif len(collected["agentic"]) < quotas["agentic"] and any(k in low for k in agentic_keywords):
            _try_add("agentic", p)
        elif len(collected["prose"]) < quotas["prose"]:
            _try_add("prose", p)

    # Interleave domains round-robin so every GPU shard and training epoch sees balanced batches
    interleaved: list[dict[str, str]] = []
    max_len = max(len(v) for v in collected.values())
    for i in range(max_len):
        for dom in ("prose", "software", "agentic", "structured"):
            if i < len(collected[dom]):
                interleaved.append(collected[dom][i])

    counts = {k: len(v) for k, v in collected.items()}
    print(f"[harvest] Collected {len(interleaved)} balanced prompts: {counts}")
    return interleaved, eval_rows


def _worker_run(
    gpu_id: int,
    model_path: str,
    shard_items: list[dict[str, str]],
    max_new_tokens: int,
    shard_out: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    from vllm import LLM, SamplingParams  # noqa: PLC0415 — optional vLLM-image dependency

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    rendered: list[str] = []
    kept_items: list[dict[str, str]] = []
    for item in shard_items:
        r = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        # Keep prompts <= 3072 tokens so prompt + 768 completion fits cleanly in 4096 context
        if len(tokenizer(r, add_special_tokens=False).input_ids) <= 3072:
            rendered.append(r)
            kept_items.append(item)

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_model_len=4096,
        max_num_seqs=192,
        trust_remote_code=True,
        enforce_eager=False,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = llm.generate(rendered, sampling)

    uses_reasoning_field = "reasoning_content" in str(getattr(tokenizer, "chat_template", "") or "")
    out_file = Path(shard_out)
    with out_file.open("w", encoding="utf-8") as handle:
        for item, out in zip(kept_items, outputs, strict=True):
            if not out.outputs:
                continue
            raw_reply = out.outputs[0].text
            if not raw_reply.strip():
                continue
            if not uses_reasoning_field:
                assistant_msg = {"role": "assistant", "content": raw_reply}
            elif "</think>" in raw_reply:
                reasoning, _, answer = raw_reply.partition("</think>")
                assistant_msg = {"role": "assistant", "reasoning_content": reasoning, "content": answer}
            else:
                assistant_msg = {"role": "assistant", "reasoning_content": raw_reply, "content": ""}
            row = {
                "messages": [{"role": "user", "content": item["prompt"]}, assistant_msg],
                "domain": item["domain"],
                "prompt_sha256": item["sha256"],
                "closed_think": "</think>" in raw_reply,
            }
            handle.write(json.dumps(row) + "\n")
        handle.flush()
    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--existing-eval-jsonl", default=None)
    parser.add_argument("--num-train", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--extract-prompts-only", action="store_true")
    parser.add_argument("--run-vllm-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_train_path = out_dir / "seed_multidomain_prompts.jsonl"
    eval_path = out_dir / "eval_holdout_64.jsonl"

    if not args.run_vllm_only:
        train_items, eval_items = _collect_multidomain_prompts(
            args.num_train,
            existing_eval_jsonl=args.existing_eval_jsonl,
            dataset_cache=str(out_dir / "ds_cache"),
        )
        if eval_items and not eval_path.exists():
            with eval_path.open("w", encoding="utf-8") as handle:
                for idx, item in enumerate(eval_items):
                    handle.write(json.dumps({"id": idx, **item}) + "\n")
        with seed_train_path.open("w", encoding="utf-8") as handle:
            for idx, item in enumerate(train_items):
                handle.write(json.dumps({"id": idx, **item}) + "\n")
        if args.extract_prompts_only:
            print(f"MULTIDOMAIN_PROMPTS_EXTRACTED: train={len(train_items)}")
            return
    else:
        train_items = [
            json.loads(line) for line in seed_train_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        eval_items = (
            [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if eval_path.exists()
            else []
        )

    ctx = mp.get_context("spawn")
    procs = []
    shard_paths = []
    for gpu_id in range(args.num_gpus):
        shard = train_items[gpu_id :: args.num_gpus]
        shard_path = str(out_dir / f"train_shard_{gpu_id}.jsonl")
        shard_paths.append(shard_path)
        proc = ctx.Process(
            target=_worker_run,
            args=(gpu_id, args.model_path, shard, args.max_new_tokens, shard_path),
        )
        proc.start()
        procs.append(proc)

    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"vLLM harvester worker exited with code {proc.exitcode}")

    merged_train = out_dir / "train_multidomain_onpolicy.jsonl"
    eval_hashes = {item["sha256"] for item in eval_items}
    domain_counts: dict[str, int] = {}
    count = 0
    with merged_train.open("w", encoding="utf-8") as out_handle:
        for sp in shard_paths:
            for line in Path(sp).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                assert obj["prompt_sha256"] not in eval_hashes, "Eval prompt leak detected!"
                dom = obj.get("domain", "unknown")
                domain_counts[dom] = domain_counts.get(dom, 0) + 1
                out_handle.write(line + "\n")
                count += 1
    print(f"MULTIDOMAIN_HARVEST_COMPLETE: total={count} domains={domain_counts} -> {merged_train}")


if __name__ == "__main__":
    main()

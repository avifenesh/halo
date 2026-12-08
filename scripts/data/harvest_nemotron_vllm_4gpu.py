"""4-GPU data-parallel vLLM offline harvester generating SHA-256-disjoint on-policy greedy completions from
NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 across code, math, reasoning, and technical QA prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path


def _prompt_digest(text: str) -> str:
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _collect_disjoint_prompts(num_train: int, num_eval: int, *, dataset_cache: str | None) -> tuple[list[str], list[str]]:
    from datasets import load_dataset

    ds_eval = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True, cache_dir=dataset_cache)
    eval_prompts: list[str] = []
    eval_hashes: set[str] = set()
    for row in ds_eval:
        msgs = row.get("messages") or []
        first_user = next((m["content"].strip() for m in msgs if m.get("role") == "user" and m.get("content")), "")
        if len(first_user) < 48 or len(first_user) > 3000:
            continue
        digest = _prompt_digest(first_user)
        if digest in eval_hashes:
            continue
        eval_hashes.add(digest)
        eval_prompts.append(first_user)
        if len(eval_prompts) >= num_eval:
            break

    ds_train = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True, cache_dir=dataset_cache)
    train_prompts: list[str] = []
    seen = set(eval_hashes)
    for row in ds_train:
        msgs = row.get("messages") or []
        first_user = next((m["content"].strip() for m in msgs if m.get("role") == "user" and m.get("content")), "")
        if len(first_user) < 48 or len(first_user) > 3000:
            continue
        digest = _prompt_digest(first_user)
        if digest in seen:
            continue
        seen.add(digest)
        train_prompts.append(first_user)
        if len(train_prompts) >= num_train:
            break

    assert not (eval_hashes & {_prompt_digest(p) for p in train_prompts}), "Train/eval SHA-256 overlap!"
    return train_prompts, eval_prompts


def _worker_run(
    gpu_id: int,
    model_path: str,
    shard_prompts: list[str],
    max_new_tokens: int,
    shard_out: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    rendered = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in shard_prompts
    ]
    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.88,
        max_model_len=4096,
        trust_remote_code=True,
        enforce_eager=False,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    outputs = llm.generate(rendered, sampling)

    out_file = Path(shard_out)
    with out_file.open("w", encoding="utf-8") as handle:
        for prompt, rendered_prompt, out in zip(shard_prompts, rendered, outputs, strict=True):
            if not out.outputs:
                continue
            raw_reply = out.outputs[0].text
            if not raw_reply.strip():
                continue
            if "</think>" in raw_reply:
                reasoning, _, answer = raw_reply.partition("</think>")
                assistant_msg = {"role": "assistant", "reasoning_content": reasoning, "content": answer}
            else:
                # Truncated mid-thought: close cleanly so apply_chat_template reproduces the exact prefix tokens.
                assistant_msg = {"role": "assistant", "reasoning_content": raw_reply, "content": ""}
            messages = [{"role": "user", "content": prompt}, assistant_msg]
            rendered_full = tokenizer.apply_chat_template(messages, tokenize=False)
            if "</think>" in raw_reply and not rendered_full.startswith(rendered_prompt + raw_reply):
                raise AssertionError("Chat template round-trip mismatch against vLLM generation stream!")
            row = {
                "messages": messages,
                "prompt_sha256": _prompt_digest(prompt),
                "closed_think": "</think>" in raw_reply,
            }
            handle.write(json.dumps(row) + "\n")
        handle.flush()
    os._exit(0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-train", type=int, default=1024)
    parser.add_argument("--num-eval", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--extract-prompts-only", action="store_true")
    parser.add_argument("--run-vllm-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_train_path = out_dir / "seed_train_prompts.jsonl"
    eval_path = out_dir / "eval_holdout_64.jsonl"

    if not args.run_vllm_only:
        train_prompts, eval_prompts = _collect_disjoint_prompts(
            args.num_train, args.num_eval, dataset_cache=str(out_dir / "ds_cache")
        )
        with eval_path.open("w", encoding="utf-8") as handle:
            for idx, p in enumerate(eval_prompts):
                handle.write(json.dumps({"id": idx, "prompt": p, "sha256": _prompt_digest(p)}) + "\n")
        with seed_train_path.open("w", encoding="utf-8") as handle:
            for idx, p in enumerate(train_prompts):
                handle.write(json.dumps({"id": idx, "prompt": p, "sha256": _prompt_digest(p)}) + "\n")
        if args.extract_prompts_only:
            print(f"PROMPTS_EXTRACTED: train={len(train_prompts)}, eval={len(eval_prompts)}")
            return
    else:
        train_prompts = [
            json.loads(line)["prompt"]
            for line in seed_train_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        eval_prompts = [
            json.loads(line)["prompt"]
            for line in eval_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    ctx = mp.get_context("spawn")
    procs = []
    shard_paths = []
    for gpu_id in range(args.num_gpus):
        shard = train_prompts[gpu_id :: args.num_gpus]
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
            raise RuntimeError(f"vLLM worker exited with code {proc.exitcode}")

    merged_train = out_dir / "train_onpolicy_1024.jsonl"
    eval_hashes = {_prompt_digest(p) for p in eval_prompts}
    count = 0
    with merged_train.open("w", encoding="utf-8") as out_handle:
        for sp in shard_paths:
            for line in Path(sp).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                assert obj["prompt_sha256"] not in eval_hashes, "Leak detected!"
                out_handle.write(line + "\n")
                count += 1
    print(f"HARVEST_COMPLETE: train={count} -> {merged_train}, eval={len(eval_prompts)} -> {eval_path}")


if __name__ == "__main__":
    main()

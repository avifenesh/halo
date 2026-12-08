"""Generate domain-disjoint on-policy prompt + Nemotron-3.5-Lightning target completion rows for Zero-KV Dual-State
speculative drafter post-training and held-out verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

from datasets import load_dataset
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.models.families.nemotron_h import apply_nemotron_h_patches

logger = logging.getLogger(__name__)


def _prompt_digest(text: str) -> str:
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _collect_seed_prompts(limit: int, *, split: str, holdout_hashes: set[str]) -> list[str]:
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
    prompts: list[str] = []
    seen = set(holdout_hashes)
    for row in ds:
        messages = row.get("messages") or []
        first_user = next((m["content"].strip() for m in messages if m.get("role") == "user" and m.get("content")), "")
        if len(first_user) < 40:
            continue
        digest = _prompt_digest(first_user)
        if digest in seen:
            continue
        seen.add(digest)
        prompts.append(first_user)
        if len(prompts) >= limit:
            break
    return prompts


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
    parser.add_argument("--revision", default="a9904d24bcc1d289a1950fa9d2b978c47cf903b9")
    parser.add_argument("--train-out", required=True, help="Output JSONL path for on-policy training conversations.")
    parser.add_argument("--eval-out", required=True, help="Output JSONL path for zero-overlap held-out eval prompts.")
    parser.add_argument("--num-train", type=int, default=512)
    parser.add_argument("--num-eval", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    apply_nemotron_h_patches()

    eval_prompts = _collect_seed_prompts(args.num_eval, split="test_sft", holdout_hashes=set())
    eval_hashes = {_prompt_digest(p) for p in eval_prompts}
    train_prompts = _collect_seed_prompts(args.num_train, split="train_sft", holdout_hashes=eval_hashes)
    assert not (eval_hashes & {_prompt_digest(p) for p in train_prompts}), "Train/eval prompt hash collision!"

    eval_path = Path(args.eval_out)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with eval_path.open("w", encoding="utf-8") as handle:
        for idx, prompt in enumerate(eval_prompts):
            handle.write(json.dumps({"id": idx, "prompt": prompt, "sha256": _prompt_digest(prompt)}) + "\n")
    logger.info(f"Wrote {len(eval_prompts)} disjoint held-out prompts to {eval_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=dtype).to(device).eval()

    train_path = Path(args.train_out)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with train_path.open("w", encoding="utf-8") as handle:
        for start in range(0, len(train_prompts), args.batch_size):
            batch_prompts = train_prompts[start : start + args.batch_size]
            rendered = [
                tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                for p in batch_prompts
            ]
            enc = tokenizer(rendered, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
            prompt_len = enc.input_ids.shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for p_text, seq in zip(batch_prompts, gen, strict=True):
                reply = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                if not reply:
                    continue
                row = {
                    "messages": [
                        {"role": "user", "content": p_text},
                        {"role": "assistant", "content": reply},
                    ],
                    "prompt_sha256": _prompt_digest(p_text),
                }
                handle.write(json.dumps(row) + "\n")
                written += 1
            handle.flush()
            logger.info(f"Generated {written}/{len(train_prompts)} on-policy Nemotron rows")


if __name__ == "__main__":
    main()

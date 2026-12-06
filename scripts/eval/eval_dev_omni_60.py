#!/usr/bin/env python3
"""
Fast deterministic zero-leak evaluator for `artifacts/splicemem/dev_omni_60.jsonl` in TRUE 13L-NoPE Splice mode
(blocks randomly permuted on chrono/multidoc so positional cheating is impossible; Two-Tier L1-SWA over query_suffix
on coding items!).

Supports both merged BF16 model paths and base + LoRA adapter (--adapter-path).
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys
import time
from typing import Any, Dict, List

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "hf"))

from eval_splicemem_longctx import encode_blocks_fast, greedy_decode_from_cache, splice_blocks
from serve_splicemem_openai import parse_atem_completion


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9> ]+", " ", str(s).lower())).strip()


def extract_user_answer(raw: str) -> str:
    m = re.findall(r"<\|start\|>assistant\s+to=user<\|message\|>(.*?)(?=<\|eot\|>|<\|end_of_text\|>|$)", raw, re.S)
    if m:
        return m[-1].strip()
    if "<|eom|>" in raw:
        tail = raw.split("<|eom|>")[-1]
        tail = re.sub(r"^.*?<\|message\|>", "", tail, count=1, flags=re.S)
        return tail.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()
    return raw.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()


def score_row(row: Dict[str, Any], raw: str) -> bool:
    et = row["eval_type"]
    if et == "atem_cmd_contains":
        _, _, tcs = parse_atem_completion(raw)
        cmds = []
        for tc in tcs:
            try:
                ad = json.loads(tc["function"]["arguments"])
                cmds.append(str(ad.get("command", "")))
            except Exception:
                pass
        cmd_all = "\n".join(cmds)
        if not cmd_all:
            return False
        ok_all = all(k in cmd_all for k in row.get("must_contain_all", []))
        any_list = row.get("must_contain_any", [])
        ok_any = (not any_list) or any(k in cmd_all for k in any_list)
        return ok_all and ok_any

    ans = extract_user_answer(raw)
    ans_low = ans.lower()
    if et == "exact_norm":
        return norm(row["gold"]) in norm(ans)
    if et == "exact_number":
        gold_num = re.sub(r"[^0-9-]", "", str(row["gold"]))
        nums = re.findall(r"-?\d[\d,]*", ans)
        cleaned = [n.replace(",", "") for n in nums]
        return gold_num in cleaned
    if et == "all_substrings":
        ok_pos = all(str(k).lower() in ans_low for k in row.get("must_contain", []))
        ok_neg = not any(str(k).lower() in ans_low for k in row.get("must_not_contain", []))
        return ok_pos and ok_neg
    if et == "abstain":
        return any(k in ans_low for k in ("not mentioned", "never mentioned", "no mention", "not provided", "not stated"))
    return False


@torch.no_grad()
def run_splice_generate(
    model,
    lm,
    tok,
    prefix: str,
    blocks: List[str],
    query_suffix: str,
    global_layers: List[int],
    n_layers: int,
    max_new: int = 768,
) -> str:
    device = next(lm.parameters()).device
    p_ids = tok(prefix, add_special_tokens=False).input_ids
    p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
    p_len = len(p_ids)

    blk_ids_list = []
    for blk in blocks:
        b_ids = tok(blk, add_special_tokens=False).input_ids
        if b_ids:
            blk_ids_list.append(torch.tensor([b_ids], dtype=torch.long, device=device))

    prefix_cache, per_blk = encode_blocks_fast(lm, p_t, blk_ids_list, global_layers, batch_size=8)
    cache = splice_blocks(prefix_cache, per_blk, global_layers, list(range(len(blk_ids_list))))
    del prefix_cache, per_blk

    q_ids = tok(query_suffix, add_special_tokens=False).input_ids
    q_t = torch.tensor([q_ids], dtype=torch.long, device=device)

    stop_ids = {tok.eos_token_id}
    for s in ("<|eot|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    gen, _ = greedy_decode_from_cache(model, lm, q_t, cache, p_len, max_new, stop_ids, is_spliced=True)
    del cache
    return tok.decode(gen, skip_special_tokens=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--adapter-path", default="")
    ap.add_argument("--dataset", default=str(REPO_ROOT / "artifacts" / "splicemem" / "dev_omni_60.jsonl"))
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0", local_files_only=True
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload()
    model.eval()
    lm = model.model.language_model
    n_layers = int(lm.config.num_hidden_layers)
    global_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "full_attention"]

    rows = [json.loads(l) for l in pathlib.Path(args.dataset).open(encoding="utf-8") if l.strip()]
    rng = random.Random(args.seed)
    results = []
    by_bucket: Dict[str, List[int]] = collections.defaultdict(list)
    by_cat: Dict[str, List[int]] = collections.defaultdict(list)

    for idx, r in enumerate(rows):
        blks = list(r["blocks"])
        # Shuffle blocks on eval too so positional shortcuts are IMPOSSIBLE!
        rng.shuffle(blks)
        raw = run_splice_generate(model, lm, tok, r["prefix"], blks, r["query_suffix"], global_layers, n_layers, args.max_new)
        ok = score_row(r, raw)
        cat = r["category"]
        bucket = "chrono" if cat.startswith("chrono_") else ("multidoc" if cat.startswith("multidoc_") else "twotier_code")
        by_bucket[bucket].append(int(ok))
        by_cat[cat].append(int(ok))
        results.append({"id": r["id"], "category": cat, "bucket": bucket, "ok": ok, "pred_tail": raw[-280:]})
        if (idx + 1) % 10 == 0 or (idx + 1) == len(rows):
            acc = 100.0 * sum(x["ok"] for x in results) / len(results)
            print(f"[dev_omni_60] {idx + 1}/{len(rows)} acc={acc:.1f}% ({time.time() - t0:.1f}s)", flush=True)

    summary = {
        "model_path": args.model_path,
        "adapter_path": args.adapter_path,
        "n": len(results),
        "overall_acc": round(100.0 * sum(x["ok"] for x in results) / max(1, len(results)), 2),
        "buckets": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_bucket.items())},
        "categories": {k: round(100.0 * sum(v) / len(v), 2) for k, v in sorted(by_cat.items())},
        "elapsed_s": round(time.time() - t0, 1),
        "results": results,
    }
    out_p = pathlib.Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

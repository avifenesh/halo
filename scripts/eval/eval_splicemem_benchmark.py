#!/usr/bin/env python3
"""
Official Competition-Grade #3 SpliceMem Evaluator (5-Pillar Real Non-Toy + OOD Block Scaling + Paired Stats).

Runs cleanly inside halo:blackwell-1.3.0 with zero extra packages and zero API keys!
Evaluates any SpliceMem JSONL dataset (dev_fast.jsonl, heldout_real.jsonl, etc.) across 3 arms per item:
  1. Full Attention (end-to-end prefill with exact sliding_window=2048 & global position_ids)
  2. True SpliceMem Order A ([0..m-1] independently encoded 13-NoPE-layer KV splice, 0 local block KV!)
  3. True SpliceMem Order B ([m-1..0] reversed block order to verify order-free invariance!)

Also supports:
  --merge-shards s0.json s1.json ... --out merged.json
  --compare base.json cand.json (exact Paired McNemar p-value + 10,000-resample Paired Bootstrap 95% CI!)
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import string
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Set, Tuple

SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "You are a precise memory-reading assistant. Read all memory blocks carefully and answer accurately.<|eot|>"
    "<|start|>user<|message|>Here are independently stored memory blocks:\n\n"
)


# ---------------------------------------------------------------------------
# Deterministic Pillar Verifiers (matches generate_splicemem_teachers.py)
# ---------------------------------------------------------------------------
def extract_boxed(text: str) -> str:
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", text, re.S)
    seg = m_user.group(1) if m_user else text
    m = re.findall(r"\\boxed\{([^}]+)\}", seg)
    if m:
        return m[-1].strip()
    return seg.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()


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


def verify_item(item: Dict[str, Any], raw: str) -> Tuple[bool, str]:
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
    if vtype == "exact_case":
        return (pred.strip() == gold.strip()), pred[:80]
    return (normalize_qa(pred) == normalize_qa(gold)), pred[:80]


# ---------------------------------------------------------------------------
# Summary, Shard Merger & Paired Statistical Comparator (McNemar + Bootstrap)
# ---------------------------------------------------------------------------
def build_summary(results: List[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    n = max(1, len(results))
    full_ok = sum(r["ok_full"] for r in results)
    sp_a_ok = sum(r["ok_splice_a"] for r in results)
    sp_b_ok = sum(r["ok_splice_b"] for r in results)
    perm_ok = sum(r["perm_same"] for r in results)
    avg_full_ttft = sum(r["pure_full_ttft_ms"] for r in results) / n
    avg_sp_ttft = sum(r["splice_ttft_ms"] for r in results) / n

    def agg_group(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        m = max(1, len(sub))
        fo = sum(r["ok_full"] for r in sub)
        sa = sum(r["ok_splice_a"] for r in sub)
        sb = sum(r["ok_splice_b"] for r in sub)
        pe = sum(r["perm_same"] for r in sub)
        return {
            "n": len(sub),
            "full_acc": round(100.0 * fo / m, 2),
            "splice_acc": round(100.0 * sa / m, 2),
            "splice_rev_acc": round(100.0 * sb / m, 2),
            "gap_pp": round(100.0 * (fo - sa) / m, 2),
            "perm_agree_pct": round(100.0 * pe / m, 2),
        }

    by_pillar_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_blocks_map: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_pillar_map[r["pillar"]].append(r)
        by_blocks_map[str(r["num_blocks"])].append(r)

    return {
        **meta,
        "completed_tasks": len(results),
        "full_acc": round(100.0 * full_ok / n, 2),
        "splice_acc": round(100.0 * sp_a_ok / n, 2),
        "splice_rev_acc": round(100.0 * sp_b_ok / n, 2),
        "gap_pp": round(100.0 * (full_ok - sp_a_ok) / n, 2),
        "perm_agree_pct": round(100.0 * perm_ok / n, 2),
        "avg_full_ttft_ms": round(avg_full_ttft, 1),
        "avg_splice_ttft_ms": round(avg_sp_ttft, 1),
        "ttft_speedup_x": round(avg_full_ttft / max(1e-6, avg_sp_ttft), 2),
        "avg_gen_tokens_full": round(sum(r["gen_tokens_full"] for r in results) / n, 1),
        "avg_gen_tokens_splice": round(sum(r["gen_tokens_splice_a"] for r in results) / n, 1),
        "by_pillar": {k: agg_group(v) for k, v in sorted(by_pillar_map.items())},
        "by_num_blocks": {k: agg_group(v) for k, v in sorted(by_blocks_map.items(), key=lambda kv: int(kv[0]))},
    }


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * p)


def paired_bootstrap_ci(diffs: List[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_d = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return mean_d, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def run_compare(base_path: str, cand_path: str) -> None:
    b_data = json.loads(pathlib.Path(base_path).read_text(encoding="utf-8"))
    c_data = json.loads(pathlib.Path(cand_path).read_text(encoding="utf-8"))
    b_map = {r["id"]: r for r in b_data["results"]}
    c_map = {r["id"]: r for r in c_data["results"]}
    common = sorted(set(b_map) & set(c_map))

    def score_ids(ids: List[str], label: str) -> Dict[str, Any]:
        b_ok = [1.0 if b_map[i]["ok_splice_a"] else 0.0 for i in ids]
        c_ok = [1.0 if c_map[i]["ok_splice_a"] else 0.0 for i in ids]
        b_full = [1.0 if b_map[i]["ok_full"] else 0.0 for i in ids]
        c_full = [1.0 if c_map[i]["ok_full"] else 0.0 for i in ids]
        wins = sum(1 for x, y in zip(b_ok, c_ok) if y > x)
        losses = sum(1 for x, y in zip(b_ok, c_ok) if x > y)
        p = exact_mcnemar_p(wins, losses)
        md, lo, hi = paired_bootstrap_ci([y - x for x, y in zip(b_ok, c_ok)])
        return {
            "label": label,
            "n": len(ids),
            "base_full": round(100.0 * sum(b_full) / max(1, len(ids)), 2),
            "cand_full": round(100.0 * sum(c_full) / max(1, len(ids)), 2),
            "base_splice": round(100.0 * sum(b_ok) / max(1, len(ids)), 2),
            "cand_splice": round(100.0 * sum(c_ok) / max(1, len(ids)), 2),
            "delta_pp": round(100.0 * md, 2),
            "ci95_lo_pp": round(100.0 * lo, 2),
            "ci95_hi_pp": round(100.0 * hi, 2),
            "wins": wins,
            "losses": losses,
            "mcnemar_p": p,
        }

    out = {"overall": score_ids(common, "OVERALL"), "by_pillar": {}, "by_num_blocks": {}}
    pillars = sorted({b_map[i]["pillar"] for i in common})
    for pl in pillars:
        out["by_pillar"][pl] = score_ids([i for i in common if b_map[i]["pillar"] == pl], pl)
    blks = sorted({b_map[i]["num_blocks"] for i in common})
    for bk in blks:
        out["by_num_blocks"][str(bk)] = score_ids([i for i in common if b_map[i]["num_blocks"] == bk], f"{bk}_blocks")

    print(json.dumps(out, indent=2))


# ---------------------------------------------------------------------------
# GPU Evaluation Engine (lazy torch/transformers imports so merge/compare runs anywhere!)
# ---------------------------------------------------------------------------
def run_eval(args: argparse.Namespace) -> None:
    import sys
    import torch
    from transformers.cache_utils import DynamicCache

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from splicemem_model_loader import load_glimmer_model_and_tokenizer

    def cache_kv(cache: DynamicCache, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        layer = cache.layers[idx]
        return layer.keys, layer.values

    def clone_cache(cache: DynamicCache) -> DynamicCache:
        out = DynamicCache()
        for i in range(len(cache.layers)):
            k, v = cache_kv(cache, i)
            out.update(k.clone(), v.clone(), i)
        return out

    def build_full_causal_masks(seq_len: int, sliding_window: int, device: torch.device, dtype: torch.dtype):
        neg_inf = torch.finfo(dtype).min
        idx = torch.arange(seq_len, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mg = torch.full((1, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
        mg[0, 0].masked_fill_(diff >= 0, 0.0)
        ml = torch.full((1, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
        ml[0, 0].masked_fill_((diff >= 0) & (diff < sliding_window), 0.0)
        return {"full_attention": mg, "sliding_attention": ml}

    @torch.no_grad()
    def encode_blocks(lm, prefix_ids, block_ids_list, global_layers):
        p_len = prefix_ids.shape[1]
        prefix_cache = lm(input_ids=prefix_ids, use_cache=True).past_key_values
        per_block_global = []
        for b_ids in block_ids_list:
            c = clone_cache(prefix_cache)
            b_len = b_ids.shape[1]
            pos_b = torch.arange(p_len, p_len + b_len, device=prefix_ids.device).unsqueeze(0)
            c_b = lm(input_ids=b_ids, position_ids=pos_b, past_key_values=c, use_cache=True).past_key_values
            g_dict = {}
            for li in global_layers:
                ka, va = cache_kv(c_b, li)
                g_dict[li] = (ka[:, :, p_len:, :].clone(), va[:, :, p_len:, :].clone())
            per_block_global.append(g_dict)
        return prefix_cache, per_block_global

    @torch.no_grad()
    def splice_blocks(prefix_cache, per_block_global, global_layers, order):
        spliced = DynamicCache()
        for li in range(len(prefix_cache.layers)):
            kp, vp = cache_kv(prefix_cache, li)
            if li in global_layers:
                ks = [kp] + [per_block_global[idx][li][0] for idx in order]
                vs = [vp] + [per_block_global[idx][li][1] for idx in order]
                spliced.update(torch.cat(ks, dim=2), torch.cat(vs, dim=2), li)
            else:
                spliced.update(kp.clone(), vp.clone(), li)
        return spliced

    def sample_next_token(logits_1d, temperature, top_p, top_k, generator):
        if temperature <= 0.0:
            return int(logits_1d.argmax(dim=-1).item())
        logits = logits_1d.float() / temperature
        if top_k > 0 and top_k < logits.shape[-1]:
            vals, _ = torch.topk(logits, top_k)
            logits = torch.where(logits < vals[-1], torch.full_like(logits, float("-inf")), logits)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            remove = cumprobs > top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(0, sorted_idx, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=generator).item())

    @torch.no_grad()
    def decode_from_cache(model, lm, query_ids, cache, p_len, max_new_tokens, stop_ids, is_spliced, temperature, top_p, top_k, seed):
        device = query_ids.device
        q_len = query_ids.shape[1]
        gen = torch.Generator(device=device).manual_seed(seed) if temperature > 0.0 else None
        dtype = next(lm.parameters()).dtype
        neg_inf = torch.finfo(dtype).min
        sw = lm.config.sliding_window
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        g_past = cache_kv(cache, 3)[0].shape[2]
        l_past = cache_kv(cache, 0)[0].shape[2]
        tri_q = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
        mg = torch.full((1, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
        mg[0, 0, :, :g_past] = 0.0
        mg[0, 0, :, g_past:].masked_fill_(tri_q, 0.0)
        ml = torch.full((1, 1, q_len, l_past + q_len), neg_inf, device=device, dtype=dtype)
        ml[0, 0, :, :l_past] = 0.0
        ml[0, 0, :, l_past:].masked_fill_(tri_q, 0.0)
        if is_spliced:
            pos_q = torch.arange(p_len, p_len + q_len, device=device).unsqueeze(0)
            next_pos = p_len + q_len
        else:
            pos_q = torch.arange(g_past, g_past + q_len, device=device).unsqueeze(0)
            next_pos = g_past + q_len

        out = lm(
            input_ids=query_ids,
            position_ids=pos_q,
            attention_mask={"full_attention": mg, "sliding_attention": ml},
            past_key_values=cache,
            use_cache=True,
        )
        h = out.last_hidden_state[:, -1:, :]
        logits = model.lm_head(h) * lm.config.output_multiplier
        logits = lm.config.final_logit_softcapping * torch.tanh(logits / lm.config.final_logit_softcapping)
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids = []
        tok_id = sample_next_token(logits[0, 0], temperature, top_p, top_k, gen)
        cache = out.past_key_values
        for _ in range(max_new_tokens):
            gen_ids.append(tok_id)
            if tok_id in stop_ids:
                break
            inp = torch.tensor([[tok_id]], device=device, dtype=torch.long)
            pos_t = torch.tensor([[next_pos]], device=device, dtype=torch.long)
            g_len = cache_kv(cache, 3)[0].shape[2] + 1
            l_len = min(cache_kv(cache, 0)[0].shape[2] + 1, sw)
            mg1 = torch.zeros((1, 1, 1, g_len), device=device, dtype=dtype)
            ml1 = torch.zeros((1, 1, 1, l_len), device=device, dtype=dtype)
            out_step = lm(
                input_ids=inp,
                position_ids=pos_t,
                attention_mask={"full_attention": mg1, "sliding_attention": ml1},
                past_key_values=cache,
                use_cache=True,
            )
            h_s = out_step.last_hidden_state[:, -1:, :]
            lg = model.lm_head(h_s) * lm.config.output_multiplier
            lg = lm.config.final_logit_softcapping * torch.tanh(lg / lm.config.final_logit_softcapping)
            tok_id = sample_next_token(lg[0, 0], temperature, top_p, top_k, gen)
            cache = out_step.past_key_values
            next_pos += 1
        return gen_ids, ttft_ms

    t_load = time.perf_counter()
    print(
        f"Loading {args.model_path} (lora={args.lora_path or 'auto'}) shard {args.shard_idx}/{args.num_shards}...",
        flush=True,
    )
    tok, model = load_glimmer_model_and_tokenizer(
        args.model_path,
        revision=args.revision,
        lora_path=args.lora_path,
        lora_revision=args.lora_revision,
        local_files_only=args.local_files_only,
    )
    lm = model.model.language_model
    global_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "full_attention"]
    stop_ids: Set[int] = {
        tid for tid in [tok.eos_token_id, tok.convert_tokens_to_ids("<|eot|>"), tok.convert_tokens_to_ids("<|end_of_text|>")]
        if tid is not None and tid >= 0
    }
    print(f"Loaded in {time.perf_counter() - t_load:.1f}s | stop_ids={sorted(stop_ids)}", flush=True)

    all_items = [json.loads(l) for l in pathlib.Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    items = [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_idx]
    if args.limit > 0:
        items = items[: args.limit]
    print(f"Evaluating {len(items)} items (shard {args.shard_idx}/{args.num_shards} of {len(all_items)})", flush=True)

    prefix_ids = tok(SYSTEM_PREFIX, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
    p_len = prefix_ids.shape[1]

    meta = {
        "status": "running",
        "model_path": args.model_path,
        "lora_path": args.lora_path or None,
        "data": args.data,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "seed": args.seed,
    }
    results: List[Dict[str, Any]] = []
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(items):
        b_ids_list = [tok(b, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0") for b in item["blocks"]]
        q_txt = f"\nQuestion: {item['question']}<|eot|><|start|>assistant"
        q_ids = tok(q_txt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
        m = len(b_ids_list)

        # 1. Full Attention (optional when --splice-only is set)
        if args.splice_only:
            ok_full, pred_full, pure_full_ttft_ms, gen_full = False, "", 0.0, []
        else:
            concat_ids = torch.cat([prefix_ids] + b_ids_list + [q_ids], dim=1)
            full_masks = build_full_causal_masks(concat_ids.shape[1] - 1, lm.config.sliding_window, concat_ids.device, torch.bfloat16)
            torch.cuda.synchronize()
            t_pf = time.perf_counter()
            with torch.no_grad():
                out_full = lm(input_ids=concat_ids[:, :-1], attention_mask=full_masks, use_cache=True)
            torch.cuda.synchronize()
            full_pf_ms = (time.perf_counter() - t_pf) * 1000.0
            del full_masks
            gen_full, q_last_ms = decode_from_cache(
                model, lm, concat_ids[:, -1:], out_full.past_key_values, p_len, args.max_new_tokens, stop_ids, False,
                args.temperature, args.top_p, args.top_k, args.seed + idx,
            )
            pure_full_ttft_ms = full_pf_ms + q_last_ms
            del out_full
            torch.cuda.empty_cache()

            txt_full = tok.decode(gen_full, skip_special_tokens=False)
            ok_full, pred_full = verify_item(item, txt_full)

        # 2. True SpliceMem Order A & Order B
        p_cache, per_block = encode_blocks(lm, prefix_ids, b_ids_list, global_layers)

        spl_a = splice_blocks(p_cache, per_block, global_layers, list(range(m)))
        gen_a, sp_ttft_ms = decode_from_cache(
            model, lm, q_ids, spl_a, p_len, args.max_new_tokens, stop_ids, True,
            args.temperature, args.top_p, args.top_k, args.seed + idx,
        )
        del spl_a
        torch.cuda.empty_cache()
        txt_a = tok.decode(gen_a, skip_special_tokens=False)
        ok_a, pred_a = verify_item(item, txt_a)

        spl_b = splice_blocks(p_cache, per_block, global_layers, list(reversed(range(m))))
        gen_b, _ = decode_from_cache(
            model, lm, q_ids, spl_b, p_len, args.max_new_tokens, stop_ids, True,
            args.temperature, args.top_p, args.top_k, args.seed + idx,
        )
        del spl_b, p_cache, per_block
        torch.cuda.empty_cache()
        txt_b = tok.decode(gen_b, skip_special_tokens=False)
        ok_b, pred_b = verify_item(item, txt_b)
        perm_same = (normalize_qa(pred_a) == normalize_qa(pred_b)) or (ok_a and ok_b)

        results.append({
            "id": item["id"],
            "pillar": item["pillar"],
            "num_blocks": m,
            "gold": str(item["gold"]),
            "pred_full": pred_full,
            "ok_full": ok_full,
            "pred_splice_a": pred_a,
            "ok_splice_a": ok_a,
            "pred_splice_b": pred_b,
            "ok_splice_b": ok_b,
            "perm_same": perm_same,
            "pure_full_ttft_ms": round(pure_full_ttft_ms, 1),
            "splice_ttft_ms": round(sp_ttft_ms, 1),
            "gen_tokens_full": len(gen_full),
            "gen_tokens_splice_a": len(gen_a),
        })

        if (idx + 1) % 5 == 0 or idx == len(items) - 1:
            fo = sum(r["ok_full"] for r in results)
            sa = sum(r["ok_splice_a"] for r in results)
            pe = sum(r["perm_same"] for r in results)
            print(
                f"[s{args.shard_idx} {idx+1:3d}/{len(items)}] Full={fo}/{idx+1} ({100*fo/(idx+1):.1f}%) | "
                f"Splice={sa}/{idx+1} ({100*sa/(idx+1):.1f}%) | Perm={pe}/{idx+1} | "
                f"TTFT {pure_full_ttft_ms:.0f}ms vs {sp_ttft_ms:.0f}ms ({pure_full_ttft_ms/max(sp_ttft_ms,1):.1f}x)",
                flush=True,
            )
        if (idx + 1) % 10 == 0 or idx == len(items) - 1:
            st = "complete" if idx == len(items) - 1 else "running"
            summary = build_summary(results, {**meta, "status": st})
            out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2))

    summary = build_summary(results, {**meta, "status": "complete"})
    print("\n=== SHARD SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="#3 SpliceMem 5-Pillar Held-Out Evaluator + Merger + Paired Stats")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--model-path", type=str, default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", type=str, default="1297fd7dfeac4598948a5d15886968435c81c2b7")
    parser.add_argument("--lora-path", type=str, default="")
    parser.add_argument("--lora-revision", type=str, default="")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--splice-only", action="store_true", help="Skip Full 52L prefill and run 13L-NoPE Splice Order A + Order B only")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=str, default="/tmp/splicemem_eval.json")
    parser.add_argument("--merge-shards", nargs="+", default=None)
    parser.add_argument("--compare", nargs=2, default=None, metavar=("BASE_JSON", "CAND_JSON"))
    args = parser.parse_args()

    if args.merge_shards:
        all_res = []
        meta = {}
        for p in args.merge_shards:
            d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
            all_res.extend(d["results"])
            meta = {k: v for k, v in d["summary"].items() if k in ("model_path", "lora_path", "data", "temperature", "top_p", "top_k", "seed")}
        all_res.sort(key=lambda r: r["id"])
        summary = build_summary(all_res, {**meta, "status": "complete", "merged_shards": len(args.merge_shards)})
        pathlib.Path(args.out).write_text(json.dumps({"summary": summary, "results": all_res}, indent=2))
        print(json.dumps(summary, indent=2))
        return

    if args.compare:
        run_compare(args.compare[0], args.compare[1])
        return

    run_eval(args)


if __name__ == "__main__":
    main()

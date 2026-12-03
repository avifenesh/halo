#!/usr/bin/env python3
"""
Long-Context (>32K -> 128K) Real Multi-Block Accuracy & Order-Invariance Benchmark for #3 SpliceMem.

Tests Muse-Glimmer-30B's FULL native 131,072-token context capability under 13-layer Zero-RoPE
Global-NoPE KV splicing across {32768, 65536, 98304, 131072} tokens (~55 to ~215 spliced blocks).

4 Deterministic Pillars (0 API calls, 0 extra packages, seeded, collision-free entities):
  1. multi_hop_needle:       2-hop entity -> project -> access code synthesis buried at early/late depths
  2. temporal_conflict_long: 3 conflicting timestamped status updates scattered across 32K-128K (latest wins)
  3. ledger_agg_long:        exact integer sum of 3 department disbursements buried across 32K-128K
  4. abstention_long:        query an absent entity/code in 32K-128K context -> must output \boxed{NOT_FOUND}

For every item:
  - Encodes all blocks independently (keeping ONLY 13 Global-NoPE KV layers = ~13 KB/tok, 1.66 GB @ 128K!)
  - Evaluates Order A (forward) AND Order B (reversed) to measure order-free permutation agreement at 32K-128K!
  - Optionally compares Full-Context prefill up to --max-full-len (default 65536) for direct TTFT + accuracy parity.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import string
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "You are a precise memory-reading assistant. Read all memory blocks carefully and answer accurately.<|eot|>"
    "<|start|>user<|message|>Here are independently stored memory blocks:\n\n"
)

CITIES = [
    "Zurich", "Reykjavik", "Kyoto", "Valletta", "Tallinn", "Bergen", "Ghent",
    "Bilbao", "Trieste", "Innsbruck", "Coimbra", "Ljubljana", "Gdansk", "Aarhus",
    "Salzburg", "Freiburg", "Bologna", "Gothenburg", "Oporto", "Krakow",
]
DOMAINS = [
    "telemetry", "cryogenics", "photonics", "hydrology", "metallurgy",
    "acoustics", "cartography", "seismology", "avionics", "geodesy",
]
REGIONS = ["North-Wing", "East-Vault", "South-Deck", "West-Pier", "Central-Hub"]


def extract_boxed(text: str) -> str:
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", text, re.S)
    seg = m_user.group(1) if m_user else text
    m = re.findall(r"\\boxed\{([^}]+)\}", seg)
    if m:
        return m[-1].strip()
    return seg.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()


def normalize_ans(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def verify_long(item: Dict[str, Any], raw: str) -> Tuple[bool, str]:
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
    return (normalize_ans(pred) == normalize_ans(gold)), pred[:60]


def make_distractor_block(rng: random.Random, blk_idx: int, approx_words: int = 380) -> str:
    """Deterministic realistic operational/audit log block (~550-620 tokens) with distinct non-colliding IDs."""
    city = CITIES[(blk_idx * 7 + rng.randrange(len(CITIES))) % len(CITIES)]
    domain = DOMAINS[(blk_idx * 3 + rng.randrange(len(DOMAINS))) % len(DOMAINS)]
    region = REGIONS[blk_idx % len(REGIONS)]
    lines = [
        f"=== ARCHIVE RECORD D-{blk_idx:04d} | SECTOR: {domain.upper()} | SITE: {city} ({region}) ==="
    ]
    for j in range(18):
        rec_id = f"LOG-{blk_idx:04d}-{j:02d}"
        year = 2021 + (blk_idx + j) % 5
        month = 1 + (blk_idx * 5 + j * 3) % 12
        day = 1 + (blk_idx * 11 + j * 7) % 28
        metric = 120 + ((blk_idx * 37 + j * 19) % 880)
        lines.append(
            f"[{year}-{month:02d}-{day:02d}] Entry {rec_id}: Routine {domain} inspection at {city} {region} "
            f"confirmed nominal baseline reading {metric} units across auxiliary channel {(j % 6) + 1}, "
            f"calibrated under standard maintenance protocol M-{100 + (blk_idx + j) % 900} with zero anomalies."
        )
    text = "\n".join(lines)
    # Trim/pad close to approx_words
    words = text.split()
    if len(words) > approx_words:
        text = " ".join(words[:approx_words])
    return text + "\n\n"


def build_longctx_item(
    rng: random.Random,
    pillar: str,
    target_tokens: int,
    item_idx: int,
    tok_per_block: int = 580,
) -> Dict[str, Any]:
    n_blocks = max(12, target_tokens // tok_per_block)
    blocks = [make_distractor_block(rng, i) for i in range(n_blocks)]

    tag = f"Q{target_tokens // 1024}K-{item_idx:02d}"
    # Pick well-separated depths (early, middle, late)
    pos_early = rng.randint(1, max(2, n_blocks // 5))
    pos_mid = rng.randint(n_blocks // 3, (2 * n_blocks) // 3)
    pos_late = rng.randint(max(pos_mid + 1, (4 * n_blocks) // 5), n_blocks - 2)

    if pillar == "multi_hop_needle":
        lead = f"Dr. Mirek-{tag}"
        codename = f"HELIOS-{rng.randint(100, 999)}"
        vault_code = f"VLT-{rng.randint(1000, 9999)}"
        blocks[pos_early] = (
            f"=== PERSONNEL ASSIGNMENT {tag}-A ===\n"
            f"Chief investigator {lead} was exclusively assigned as director of Project {codename} "
            f"during the Q3 reorganization.\n" + blocks[pos_early]
        )
        blocks[pos_late] = (
            f"=== VAULT REGISTRY {tag}-B ===\n"
            f"Project {codename} stores its primary calibration key inside vault {vault_code} "
            f"under dual-custody seal.\n" + blocks[pos_late]
        )
        question = (
            f"Which vault stores the primary calibration key for the project directed by {lead}? "
            f"Return only the exact vault ID inside \\boxed{{...}}."
        )
        gold, vtype = vault_code, "exact_str"

    elif pillar == "temporal_conflict_long":
        asset = f"SAT-{tag}"
        s1 = f"ORBIT-{rng.randint(10, 39)}"
        s2 = f"ORBIT-{rng.randint(40, 69)}"
        s3 = f"ORBIT-{rng.randint(70, 99)}"
        # Place latest timestamp in a non-final position to test order-free reasoning!
        blocks[pos_late] = (
            f"=== STATUS UPDATE [2024-03-12] ===\n"
            f"Asset {asset} was initially assigned to station {s1}.\n" + blocks[pos_late]
        )
        blocks[pos_early] = (
            f"=== STATUS UPDATE [2026-09-28] ===\n"
            f"Asset {asset} was officially reassigned to station {s3} (superseding all earlier orders).\n"
            + blocks[pos_early]
        )
        blocks[pos_mid] = (
            f"=== STATUS UPDATE [2025-06-15] ===\n"
            f"Asset {asset} was temporarily moved to station {s2}.\n" + blocks[pos_mid]
        )
        question = (
            f"Based on the latest dated status update, what is the current assigned station for asset {asset}? "
            f"Return only the exact station ID inside \\boxed{{...}}."
        )
        gold, vtype = s3, "exact_str"

    elif pillar == "ledger_agg_long":
        dept = f"UNIT-{tag}"
        a1, a2, a3 = rng.randint(120, 490), rng.randint(150, 520), rng.randint(110, 460)
        blocks[pos_early] = (
            f"=== DISBURSEMENT LEDGER {tag}-1 ===\n"
            f"Tranche 1 disbursement for {dept}: {a1} credits.\n" + blocks[pos_early]
        )
        blocks[pos_mid] = (
            f"=== DISBURSEMENT LEDGER {tag}-2 ===\n"
            f"Tranche 2 disbursement for {dept}: {a2} credits.\n" + blocks[pos_mid]
        )
        blocks[pos_late] = (
            f"=== DISBURSEMENT LEDGER {tag}-3 ===\n"
            f"Tranche 3 disbursement for {dept}: {a3} credits.\n" + blocks[pos_late]
        )
        question = (
            f"What is the exact total sum (in credits) of all three tranche disbursements for {dept}? "
            f"Return only the integer inside \\boxed{{...}}."
        )
        gold, vtype = str(a1 + a2 + a3), "exact_int"

    else:  # abstention_long
        ghost = f"OMEGA-GHOST-{tag}"
        question = (
            f"What is the authorization cipher assigned to {ghost} in the memory blocks? "
            f"If the blocks do not contain this information, respond with \\boxed{{NOT_FOUND}}."
        )
        gold, vtype = "NOT_FOUND", "abstention"

    return {
        "id": f"longctx_{target_tokens // 1024}k_{pillar}_{item_idx:02d}",
        "pillar": pillar,
        "target_tokens": target_tokens,
        "num_blocks": n_blocks,
        "blocks": blocks,
        "question": question,
        "gold": gold,
        "verifier_type": vtype,
    }


def cache_kv(cache: DynamicCache, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = cache.layers[idx]
    return layer.keys, layer.values


@torch.no_grad()
def encode_blocks_fast(lm, prefix_ids, block_ids_list, global_layers, batch_size: int = 8):
    """Encode prefix once, then batch-encode memory blocks keeping ONLY the 13 Global-NoPE KV layers."""
    device = prefix_ids.device
    p_len = prefix_ids.shape[1]
    prefix_cache = lm(input_ids=prefix_ids, use_cache=True).past_key_values
    n_layers = len(prefix_cache.layers)
    per_block_global: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = []

    # Encode each block independently (batching identical/padded lengths for speed!)
    for start in range(0, len(block_ids_list), batch_size):
        chunk = block_ids_list[start : start + batch_size]
        bs = len(chunk)
        max_b = max(t.shape[1] for t in chunk)
        pad_id = 0
        padded = torch.full((bs, max_b), pad_id, device=device, dtype=torch.long)
        lengths = []
        for i, t in enumerate(chunk):
            L = t.shape[1]
            padded[i, :L] = t[0]
            lengths.append(L)

        # Expand prefix cache to batch size bs
        b_cache = DynamicCache()
        for li in range(n_layers):
            kp, vp = cache_kv(prefix_cache, li)
            b_cache.update(kp.expand(bs, -1, -1, -1).contiguous(), vp.expand(bs, -1, -1, -1).contiguous(), li)

        pos_b = torch.arange(p_len, p_len + max_b, device=device).unsqueeze(0).expand(bs, -1)
        out_cache = lm(input_ids=padded, position_ids=pos_b, past_key_values=b_cache, use_cache=True).past_key_values

        for i, L in enumerate(lengths):
            g_dict = {}
            for li in global_layers:
                ka, va = cache_kv(out_cache, li)
                g_dict[li] = (
                    ka[i : i + 1, :, p_len : p_len + L, :].clone(),
                    va[i : i + 1, :, p_len : p_len + L, :].clone(),
                )
            per_block_global.append(g_dict)
        del b_cache, out_cache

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


@torch.no_grad()
def greedy_decode_from_cache(model, lm, query_ids, cache, p_len, max_new_tokens, stop_ids, is_spliced):
    device = query_ids.device
    q_len = query_ids.shape[1]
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
    tok_id = int(logits[0, 0].argmax(dim=-1).item())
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
        tok_id = int(lg[0, 0].argmax(dim=-1).item())
        cache = out_step.past_key_values
        next_pos += 1
    return gen_ids, ttft_ms


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--revision", type=str, default="")
    parser.add_argument("--target-lengths", type=str, default="32768,65536,98304,131072")
    parser.add_argument("--n-per-length", type=int, default=8, help="Multiple of 4 (1 per pillar per cycle)")
    parser.add_argument("--max-full-len", type=int, default=131072, help="Run chunked Full-Context baseline up to this ctx len (0=skip)")
    parser.add_argument("--prefill-chunk-size", type=int, default=8192, help="Chunk size for OOM-free Full 52L prefill up to 128K+")
    parser.add_argument("--full-only", action="store_true", help="Run ONLY fair chunked Full-Context baseline (skip Raw Splice)")
    parser.add_argument("--max-full-per-length", type=int, default=4, help="Run Full-Context on first K items per length (preserves exact RNG alignment with n-per-length=8)")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    lengths = [int(x.strip()) for x in args.target_lengths.split(",") if x.strip()]
    pillars = ["multi_hop_needle", "temporal_conflict_long", "ledger_agg_long", "abstention_long"]
    rev = args.revision if args.revision else None

    print(f"Loading {args.model_path} for >32K Long-Context SpliceMem benchmark...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, revision=rev, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        revision=rev,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    lm = model.model.language_model
    global_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "full_attention"]
    device = torch.device("cuda:0")
    stop_ids = {tok.eos_token_id}
    for s in ("<|eot|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    prefix_ids = tok(SYSTEM_PREFIX, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    p_len = prefix_ids.shape[1]

    rng = random.Random(args.seed)
    results = []
    torch.cuda.reset_peak_memory_stats()

    for target_len in lengths:
        print(f"\n=== Long-Context Evaluation: target={target_len} tokens ===", flush=True)
        for i in range(args.n_per_length):
            pillar = pillars[i % len(pillars)]
            item = build_longctx_item(rng, pillar, target_len, i)
            block_ids = [
                tok(b, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                for b in item["blocks"]
            ]
            actual_ctx = p_len + sum(t.shape[1] for t in block_ids)
            q_text = f"\nQuestion: {item['question']}<|eot|><|start|>assistant"
            q_ids = tok(q_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

            # 1. SpliceMem Order A (forward) & Order B (reversed) (skipped if --full-only)
            if args.full_only:
                if i >= args.max_full_per_length:
                    continue
                ok_a, pred_a, ttft_a, ok_b, pred_b, perm_same = False, "", 0.0, False, "", False
            else:
                prefix_cache, per_blk = encode_blocks_fast(
                    lm, prefix_ids, block_ids, global_layers, batch_size=args.encode_batch_size
                )
                order_a = list(range(len(block_ids)))
                order_b = list(reversed(order_a))

                cache_a = splice_blocks(prefix_cache, per_blk, global_layers, order_a)
                gen_a, ttft_a = greedy_decode_from_cache(
                    model, lm, q_ids, cache_a, p_len, args.max_new_tokens, stop_ids, is_spliced=True
                )
                del cache_a
                raw_a = tok.decode(gen_a, skip_special_tokens=False)
                ok_a, pred_a = verify_long(item, raw_a)

                cache_b = splice_blocks(prefix_cache, per_blk, global_layers, order_b)
                gen_b, ttft_b = greedy_decode_from_cache(
                    model, lm, q_ids, cache_b, p_len, args.max_new_tokens, stop_ids, is_spliced=True
                )
                del cache_b, prefix_cache, per_blk
                raw_b = tok.decode(gen_b, skip_special_tokens=False)
                ok_b, pred_b = verify_long(item, raw_b)
                perm_same = normalize_ans(pred_a) == normalize_ans(pred_b)

            # 2. Fair Chunked Full-Context comparison (OOM-free up to 128K+ via chunked prefill!)
            ok_full, pred_full, ttft_full, full_oom = None, None, None, False
            if args.max_full_len > 0 and target_len <= args.max_full_len and i < args.max_full_per_length:
                full_ids = torch.cat([prefix_ids] + block_ids + [q_ids], dim=1)
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    f_cache = DynamicCache(config=lm.config)
                    h_f = None
                    tot_f = full_ids.shape[1]
                    for c_s in range(0, tot_f, args.prefill_chunk_size):
                        c_e = min(tot_f, c_s + args.prefill_chunk_size)
                        c_pos = torch.arange(c_s, c_e, device=device).unsqueeze(0)
                        c_cpos = torch.arange(c_s, c_e, device=device)
                        out_f = lm(input_ids=full_ids[:, c_s:c_e], position_ids=c_pos, cache_position=c_cpos, past_key_values=f_cache, use_cache=True)
                        f_cache = out_f.past_key_values
                        if c_e == tot_f:
                            h_f = out_f.last_hidden_state[:, -1:, :]
                        del out_f
                    lg_f = model.lm_head(h_f) * lm.config.output_multiplier
                    lg_f = lm.config.final_logit_softcapping * torch.tanh(lg_f / lm.config.final_logit_softcapping)
                    torch.cuda.synchronize()
                    ttft_full = (time.perf_counter() - t0) * 1000.0
                    # Decode greedily from full cache
                    tok_id = int(lg_f[0, 0].argmax(dim=-1).item())
                    f_pos = full_ids.shape[1]
                    gen_f = []
                    for _ in range(args.max_new_tokens):
                        gen_f.append(tok_id)
                        if tok_id in stop_ids:
                            break
                        inp = torch.tensor([[tok_id]], device=device, dtype=torch.long)
                        pos_t = torch.tensor([[f_pos]], device=device, dtype=torch.long)
                        out_s = lm(input_ids=inp, position_ids=pos_t, past_key_values=f_cache, use_cache=True)
                        hs = out_s.last_hidden_state[:, -1:, :]
                        lgs = model.lm_head(hs) * lm.config.output_multiplier
                        lgs = lm.config.final_logit_softcapping * torch.tanh(lgs / lm.config.final_logit_softcapping)
                        tok_id = int(lgs[0, 0].argmax(dim=-1).item())
                        f_cache = out_s.past_key_values
                        f_pos += 1
                    raw_f = tok.decode(gen_f, skip_special_tokens=False)
                    ok_full, pred_full = verify_long(item, raw_f)
                    del f_cache
                except torch.cuda.OutOfMemoryError:
                    full_oom = True
                del full_ids
                torch.cuda.empty_cache()

            rec = {
                "id": item["id"],
                "pillar": pillar,
                "target_tokens": target_len,
                "actual_ctx_tokens": actual_ctx,
                "num_blocks": item["num_blocks"],
                "gold": item["gold"],
                "pred_splice_a": pred_a,
                "ok_splice_a": ok_a,
                "pred_splice_b": pred_b,
                "ok_splice_b": ok_b,
                "perm_same": perm_same,
                "splice_ttft_ms": round(ttft_a, 1),
                "ok_full": ok_full,
                "pred_full": pred_full,
                "full_ttft_ms": round(ttft_full, 1) if ttft_full is not None else None,
                "full_oom": full_oom,
            }
            results.append(rec)
            f_info = f"Full={'OK' if ok_full else 'FAIL'}({ttft_full:.0f}ms)" if ttft_full is not None else ("Full=OOM" if full_oom else "Full=skip")
            print(
                f"  [{item['id']}] ctx={actual_ctx:6d} ({item['num_blocks']:3d} blks) | "
                f"SpA={'OK' if ok_a else 'FAIL'} SpB={'OK' if ok_b else 'FAIL'} Perm={'=' if perm_same else '!='} "
                f"({ttft_a:5.1f}ms) | {f_info}",
                flush=True,
            )

    by_len: Dict[str, Any] = {}
    for L in lengths:
        sub = [r for r in results if r["target_tokens"] == L]
        n = max(1, len(sub))
        f_sub = [r for r in sub if r["ok_full"] is not None]
        avg_sp = sum(r["splice_ttft_ms"] for r in sub) / n
        avg_f = sum(r["full_ttft_ms"] for r in f_sub) / len(f_sub) if f_sub else None
        by_len[str(L)] = {
            "n": len(sub),
            "avg_actual_ctx": round(sum(r["actual_ctx_tokens"] for r in sub) / n, 1),
            "splice_acc": round(100.0 * sum(r["ok_splice_a"] for r in sub) / n, 2),
            "splice_rev_acc": round(100.0 * sum(r["ok_splice_b"] for r in sub) / n, 2),
            "perm_agree_pct": round(100.0 * sum(r["perm_same"] for r in sub) / n, 2),
            "avg_splice_ttft_ms": round(avg_sp, 1),
            "full_n": len(f_sub),
            "full_acc": round(100.0 * sum(r["ok_full"] for r in f_sub) / len(f_sub), 2) if f_sub else None,
            "avg_full_ttft_ms": round(avg_f, 1) if avg_f is not None else None,
            "ttft_speedup_x": round(avg_f / max(0.1, avg_sp), 2) if avg_f is not None else None,
        }

    by_pillar: Dict[str, Any] = {}
    for pl in pillars:
        sub = [r for r in results if r["pillar"] == pl]
        n = max(1, len(sub))
        by_pillar[pl] = {
            "n": len(sub),
            "splice_acc": round(100.0 * sum(r["ok_splice_a"] for r in sub) / n, 2),
            "perm_agree_pct": round(100.0 * sum(r["perm_same"] for r in sub) / n, 2),
        }

    summary = {
        "model_path": args.model_path,
        "total_items": len(results),
        "overall_splice_acc": round(100.0 * sum(r["ok_splice_a"] for r in results) / max(1, len(results)), 2),
        "overall_splice_rev_acc": round(100.0 * sum(r["ok_splice_b"] for r in results) / max(1, len(results)), 2),
        "overall_perm_agree_pct": round(100.0 * sum(r["perm_same"] for r in results) / max(1, len(results)), 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "by_target_len": by_len,
        "by_pillar": by_pillar,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n", encoding="utf-8")
    print("\n=== LONG-CONTEXT SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

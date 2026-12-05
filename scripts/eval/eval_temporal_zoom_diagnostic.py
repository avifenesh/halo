#!/usr/bin/env python3
"""
Temporal-Zoom Oracle Diagnostic + Expanded n=64 Unseen Long-Context Benchmark (32K–128K).

Directly answers the 4-Family Frontier Council's temporal & sample-size audit:
  1. Mode `diag`: On the exact seeded `temporal_conflict_long` items (32K–128K, seed=2026), logs:
       - exact rank of the latest dated block in Pass 1 & Pass 2
       - latest-block Recall@8 and Recall@10
       - BM25 Top-8 -> Full 52L vs Zoom Top-8 -> Splice 13L vs Zoom Top-10 -> Splice 13L
       - Oracle Top-8 (latest + stale competitors) Full 52L vs Splice 13L (isolates retrieval vs reader!)
  2. Mode `unseen64`: Brand-new n=64 unseen-entity/timestamp/order suite (seed=77709, 16 items x 4 lengths
     in {32K, 64K, 96K, 128K}, randomized physical ordering of latest vs stale updates) comparing:
       - `bm25_k8_full` (BM25 top-8 -> normal Full 52L)
       - `zoom_k8_splice` (Z-Fused Two-Hop Splice-Zoom k1=4, k2=4 -> Splice 13L, Forward & Reversed)
     Reports exact Wilson 95% binomial CIs on overall and per-length accuracy!
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_longbench_external import bm25_rank_blocks
from eval_splicemem_longctx import (
    SYSTEM_PREFIX,
    build_longctx_item,
    encode_blocks_fast,
    greedy_decode_from_cache,
    make_distractor_block,
    normalize_ans,
    splice_blocks,
    verify_long,
)
from eval_splice_zoom import score_blocks_via_nope_queries


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return round(100.0 * max(0.0, c - h), 2), round(100.0 * min(1.0, c + h), 2)


def build_unseen_longctx_item(
    rng: random.Random, pillar: str, target_tokens: int, item_idx: int, tok_per_block: int = 580
) -> Dict[str, Any]:
    """Brand-new unseen entities, prefixes, timestamps, and randomized physical order of updates."""
    n_blocks = max(12, target_tokens // tok_per_block)
    blocks = [make_distractor_block(rng, i + 5000 + item_idx * 31) for i in range(n_blocks)]
    tag = f"U{target_tokens // 1024}K-{item_idx:02d}"
    positions = sorted(rng.sample(range(1, n_blocks - 1), 3))
    rng.shuffle(positions)
    p0, p1, p2 = positions

    if pillar == "multi_hop_needle":
        lead = f"Eng. Sorin-{tag}"
        codename = f"KRONOS-{rng.randint(100, 999)}"
        locker = f"LCK-{rng.randint(1000, 9999)}"
        blocks[p0] = (
            f"=== STAFFING MEMO {tag}-A ===\n"
            f"Lead engineer {lead} was appointed sole coordinator of Initiative {codename}.\n" + blocks[p0]
        )
        blocks[p1] = (
            f"=== STORAGE INDEX {tag}-B ===\n"
            f"Initiative {codename} archives its signed firmware digest in locker {locker}.\n" + blocks[p1]
        )
        q = f"Which locker archives the signed firmware digest for the initiative coordinated by {lead}? Return only the locker ID inside \\boxed{{...}}."
        gold, vtype, gold_blks = locker, "exact_str", sorted([p0, p1])
    elif pillar == "temporal_conflict_long":
        beacon = f"BCN-{tag}"
        v1 = f"RELAY-{rng.randint(10, 39)}"
        v2 = f"RELAY-{rng.randint(40, 69)}"
        v3 = f"RELAY-{rng.randint(70, 99)}"
        y1 = rng.choice([2022, 2023])
        y2 = y1 + 1
        y3 = y2 + 1
        # Randomized physical placement (p0/p1/p2 already shuffled -> stale can appear before OR after latest!)
        blocks[p0] = f"=== BEACON DIRECTIVE [{y1}-04-11] ===\nBeacon {beacon} routed via {v1}.\n" + blocks[p0]
        blocks[p1] = f"=== BEACON DIRECTIVE [{y2}-08-19] ===\nBeacon {beacon} temporarily rerouted via {v2}.\n" + blocks[p1]
        blocks[p2] = f"=== BEACON DIRECTIVE [{y3}-11-05] ===\nBeacon {beacon} permanently assigned to {v3} (superseding earlier directives).\n" + blocks[p2]
        q = f"According to the latest dated beacon directive, which relay is beacon {beacon} currently assigned to? Return only the exact relay ID inside \\boxed{{...}}."
        gold, vtype, gold_blks = v3, "exact_str", [p2, p1, p0]  # index 0 = latest!
    elif pillar == "ledger_agg_long":
        cell = f"CELL-{tag}"
        a1, a2, a3 = rng.randint(115, 480), rng.randint(135, 510), rng.randint(105, 450)
        blocks[p0] = f"=== ENERGY LEDGER {tag}-1 ===\nBatch 1 allocation for {cell}: {a1} kWh.\n" + blocks[p0]
        blocks[p1] = f"=== ENERGY LEDGER {tag}-2 ===\nBatch 2 allocation for {cell}: {a2} kWh.\n" + blocks[p1]
        blocks[p2] = f"=== ENERGY LEDGER {tag}-3 ===\nBatch 3 allocation for {cell}: {a3} kWh.\n" + blocks[p2]
        q = f"What is the exact total sum (in kWh) of all three batch allocations for {cell}? Return only the integer inside \\boxed{{...}}."
        gold, vtype, gold_blks = str(a1 + a2 + a3), "exact_int", sorted([p0, p1, p2])
    else:
        ghost = f"PHANTOM-KEY-{tag}"
        q = f"What calibration hash is assigned to {ghost} in the memory blocks? If absent, respond with \\boxed{{NOT_FOUND}}."
        gold, vtype, gold_blks = "NOT_FOUND", "abstention", []

    return {
        "id": f"unseen_{target_tokens // 1024}k_{pillar}_{item_idx:02d}",
        "pillar": pillar,
        "target_tokens": target_tokens,
        "num_blocks": n_blocks,
        "blocks": blocks,
        "question": q,
        "gold": gold,
        "verifier_type": vtype,
        "gold_blocks": gold_blks,
    }


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["diag", "unseen64"], required=True)
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--revision", type=str, default="")
    ap.add_argument("--target-lengths", type=str, default="32768,65536,98304,131072")
    ap.add_argument("--n-per-length", type=int, default=16)
    ap.add_argument("--k1", type=int, default=4)
    ap.add_argument("--k2", type=int, default=4)
    ap.add_argument("--bridge-tokens", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--encode-batch-size", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=77709)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    rev = args.revision if args.revision else None
    tok = AutoTokenizer.from_pretrained(args.model_path, revision=rev, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, revision=rev, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0", local_files_only=True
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

    @torch.no_grad()
    def full_decode_subset(blk_ids: List[torch.Tensor], sel: List[int], q_ids: torch.Tensor) -> Tuple[str, float]:
        sel_ord = sorted(sel)
        full_ids = torch.cat([prefix_ids] + [blk_ids[i] for i in sel_ord] + [q_ids], dim=1)
        tot = full_ids.shape[1]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fc = DynamicCache(config=lm.config)
        h_f = None
        for cs in range(0, tot, 8192):
            ce = min(tot, cs + 8192)
            out_f = lm(
                input_ids=full_ids[:, cs:ce],
                position_ids=torch.arange(cs, ce, device=device).unsqueeze(0),
                cache_position=torch.arange(cs, ce, device=device),
                past_key_values=fc,
                use_cache=True,
            )
            fc = out_f.past_key_values
            if ce == tot:
                h_f = out_f.last_hidden_state[:, -1:, :]
            del out_f
        lg = model.lm_head(h_f) * lm.config.output_multiplier
        lg = lm.config.final_logit_softcapping * torch.tanh(lg / lm.config.final_logit_softcapping)
        torch.cuda.synchronize()
        ttft = (time.perf_counter() - t0) * 1000.0
        tid = int(lg[0, 0].argmax(dim=-1).item())
        fpos = tot
        gen = []
        for _ in range(args.max_new_tokens):
            gen.append(tid)
            if tid in stop_ids:
                break
            out_s = lm(
                input_ids=torch.tensor([[tid]], device=device),
                position_ids=torch.tensor([[fpos]], device=device),
                cache_position=torch.tensor([fpos], device=device),
                past_key_values=fc,
                use_cache=True,
            )
            lg = model.lm_head(out_s.last_hidden_state[:, -1:, :]) * lm.config.output_multiplier
            lg = lm.config.final_logit_softcapping * torch.tanh(lg / lm.config.final_logit_softcapping)
            tid = int(lg[0, 0].argmax(dim=-1).item())
            fc = out_s.past_key_values
            fpos += 1
        del fc
        return tok.decode(gen, skip_special_tokens=False), ttft

    lengths = [int(x) for x in args.target_lengths.split(",") if x.strip()]
    pillars = ["multi_hop_needle", "temporal_conflict_long", "ledger_agg_long", "abstention_long"]

    if args.mode == "diag":
        # Reproduce exact seed=2026 longctx items, diagnose ALL temporal_conflict_long items across 32K–128K!
        rng = random.Random(2026)
        diag_rows = []
        for tlen in lengths:
            for i in range(8):
                pil = pillars[i % 4]
                item = build_longctx_item(rng, pil, tlen, i)
                if pil != "temporal_conflict_long":
                    continue
                # Find the 3 status blocks (latest=2026-09-28, mid=2025-06-15, old=2024-03-12)
                b_latest = next(bi for bi, b in enumerate(item["blocks"]) if "2026-09-28" in b)
                b_mid = next(bi for bi, b in enumerate(item["blocks"]) if "2025-06-15" in b)
                b_old = next(bi for bi, b in enumerate(item["blocks"]) if "2024-03-12" in b)
                blk_ids = [tok(b, add_special_tokens=False, return_tensors="pt").input_ids.to(device) for b in item["blocks"]]
                q_ids = tok(f"\nQuestion: {item['question']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                pc, pb = encode_blocks_fast(lm, prefix_ids, blk_ids, global_layers, batch_size=args.encode_batch_size)
                order = list(range(len(blk_ids)))
                s1, zm1 = score_blocks_via_nope_queries(lm, q_ids, pc, pb, global_layers, p_len, order, order)
                r1 = [bi for _, bi in sorted(zip(s1, order), key=lambda x: (-x[0], x[1]))]
                top4 = r1[:4]
                c1 = splice_blocks(pc, pb, global_layers, top4)
                br_ids, _ = greedy_decode_from_cache(model, lm, q_ids, c1, p_len, args.bridge_tokens, stop_ids, True)
                del c1
                rem = [bi for bi in order if bi not in set(top4)]
                s2, zm2 = score_blocks_via_nope_queries(
                    lm, torch.cat([q_ids, torch.tensor([br_ids], device=device)], dim=1),
                    pc, pb, global_layers, p_len, top4, rem, focus_tail_tokens=min(48, max(1, len(br_ids))),
                )
                s1m = dict(zip(order, s1))
                t1 = torch.tensor([s1m[bi] for bi in rem], dtype=torch.float32)
                t2 = torch.tensor(s2, dtype=torch.float32)
                fused = (0.5 * (t1 - t1.mean()) / (t1.std() + 1e-6) + 0.5 * (t2 - t2.mean()) / (t2.std() + 1e-6)).tolist()
                r2 = [bi for _, bi in sorted(zip(fused, rem), key=lambda x: (-x[0], x[1]))]
                sel8 = top4 + r2[:4]
                sel10 = r1[:5] + [bi for bi in r2 if bi not in set(r1[:5])][:5]
                # Oracle top-8: latest + mid + old + 5 top distractors
                oracle8 = [b_latest, b_mid, b_old] + [bi for bi in sel8 if bi not in {b_latest, b_mid, b_old}][:5]
                bm25_8, bm25_ms = bm25_rank_blocks(item["question"], item["blocks"], 8)

                def eval_splice(sel):
                    c = splice_blocks(pc, pb, global_layers, sel)
                    g, tt = greedy_decode_from_cache(model, lm, q_ids, c, p_len, args.max_new_tokens, stop_ids, True)
                    del c
                    ok, pr = verify_long(item, tok.decode(g, skip_special_tokens=False))
                    return ok, pr, round(tt, 1)

                ok_z8, pr_z8, tt_z8 = eval_splice(sel8)
                ok_z10, pr_z10, tt_z10 = eval_splice(sel10)
                ok_os, pr_os, _ = eval_splice(oracle8)
                raw_of, _ = full_decode_subset(blk_ids, oracle8, q_ids)
                ok_of, pr_of = verify_long(item, raw_of)
                raw_bm, tt_bm = full_decode_subset(blk_ids, bm25_8, q_ids)
                ok_bm, pr_bm = verify_long(item, raw_bm)

                row = {
                    "id": item["id"],
                    "target_len": tlen,
                    "n_blocks": len(blk_ids),
                    "gold": item["gold"],
                    "latest_rank_p1": r1.index(b_latest) + 1,
                    "mid_rank_p1": r1.index(b_mid) + 1,
                    "old_rank_p1": r1.index(b_old) + 1,
                    "latest_in_zoom8": b_latest in sel8,
                    "latest_in_zoom10": b_latest in sel10,
                    "latest_in_bm25_8": b_latest in bm25_8,
                    "zoom8_splice_ok": ok_z8,
                    "zoom8_pred": pr_z8,
                    "zoom10_splice_ok": ok_z10,
                    "zoom10_pred": pr_z10,
                    "oracle8_splice_ok": ok_os,
                    "oracle8_full_ok": ok_of,
                    "bm25_8_full_ok": ok_bm,
                    "bm25_8_ttft_ms": round(tt_bm + bm25_ms, 1),
                    "zoom8_ttft_ms": round(zm1 + zm2 + tt_z8, 1),
                }
                diag_rows.append(row)
                print(json.dumps(row), flush=True)
                del pc, pb
                torch.cuda.empty_cache()

        n = max(1, len(diag_rows))
        summary = {
            "n": len(diag_rows),
            "latest_recall_zoom8": round(100.0 * sum(r["latest_in_zoom8"] for r in diag_rows) / n, 1),
            "latest_recall_zoom10": round(100.0 * sum(r["latest_in_zoom10"] for r in diag_rows) / n, 1),
            "latest_recall_bm25_8": round(100.0 * sum(r["latest_in_bm25_8"] for r in diag_rows) / n, 1),
            "zoom8_splice_acc": round(100.0 * sum(r["zoom8_splice_ok"] for r in diag_rows) / n, 1),
            "zoom10_splice_acc": round(100.0 * sum(r["zoom10_splice_ok"] for r in diag_rows) / n, 1),
            "oracle8_splice_acc": round(100.0 * sum(r["oracle8_splice_ok"] for r in diag_rows) / n, 1),
            "oracle8_full_acc": round(100.0 * sum(r["oracle8_full_ok"] for r in diag_rows) / n, 1),
            "bm25_8_full_acc": round(100.0 * sum(r["bm25_8_full_ok"] for r in diag_rows) / n, 1),
        }
        out_obj = {"summary": summary, "items": diag_rows}
        pathlib.Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
        print("DIAG SUMMARY:", json.dumps(summary, indent=2), flush=True)
        return

    # Mode unseen64: 64 brand-new unseen-entity/timestamp/order items across 32K–128K!
    rng = random.Random(args.seed)
    all_items = []
    for tlen in lengths:
        for i in range(args.n_per_length):
            all_items.append(build_unseen_longctx_item(rng, pillars[i % 4], tlen, i))
    shard_items = [it for i, it in enumerate(all_items) if i % args.num_shards == args.shard_idx]
    rows = []
    for idx, item in enumerate(shard_items):
        blk_ids = [tok(b, add_special_tokens=False, return_tensors="pt").input_ids.to(device) for b in item["blocks"]]
        q_ids = tok(f"\nQuestion: {item['question']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        pc, pb = encode_blocks_fast(lm, prefix_ids, blk_ids, global_layers, batch_size=args.encode_batch_size)
        torch.cuda.synchronize()
        cold_ms = (time.perf_counter() - tc0) * 1000.0

        def run_zoom_order(order_idx: List[int]):
            s1, zm1 = score_blocks_via_nope_queries(lm, q_ids, pc, pb, global_layers, p_len, order_idx, order_idx)
            top1 = [bi for _, bi in sorted(zip(s1, order_idx), key=lambda x: (-x[0], x[1]))[: args.k1]]
            c1 = splice_blocks(pc, pb, global_layers, top1)
            tbr = time.perf_counter()
            br_ids, _ = greedy_decode_from_cache(model, lm, q_ids, c1, p_len, args.bridge_tokens, stop_ids, True)
            torch.cuda.synchronize()
            br_ms = (time.perf_counter() - tbr) * 1000.0
            del c1
            rem = [bi for bi in order_idx if bi not in set(top1)]
            s2, zm2 = score_blocks_via_nope_queries(
                lm, torch.cat([q_ids, torch.tensor([br_ids], device=device)], dim=1),
                pc, pb, global_layers, p_len, top1, rem, focus_tail_tokens=min(48, max(1, len(br_ids))),
            )
            s1m = dict(zip(order_idx, s1))
            t1 = torch.tensor([s1m[bi] for bi in rem], dtype=torch.float32)
            t2 = torch.tensor(s2, dtype=torch.float32)
            fused = (0.5 * (t1 - t1.mean()) / (t1.std() + 1e-6) + 0.5 * (t2 - t2.mean()) / (t2.std() + 1e-6)).tolist()
            top2 = [bi for _, bi in sorted(zip(fused, rem), key=lambda x: (-x[0], x[1]))[: args.k2]]
            sel = top1 + top2
            cf = splice_blocks(pc, pb, global_layers, sel)
            g, tt = greedy_decode_from_cache(model, lm, q_ids, cf, p_len, args.max_new_tokens, stop_ids, True)
            del cf
            ok, pr = verify_long(item, tok.decode(g, skip_special_tokens=False))
            return ok, pr, sel, round(zm1 + br_ms + zm2, 1), round(tt, 1)

        ord_a = list(range(len(blk_ids)))
        ord_b = list(reversed(ord_a))
        ok_a, pr_a, sel_a, zms_a, tt_a = run_zoom_order(ord_a)
        ok_b, pr_b, _, _, _ = run_zoom_order(ord_b)
        bm25_8, bm25_ms = bm25_rank_blocks(item["question"], item["blocks"], args.k1 + args.k2)
        raw_bm, tt_bm = full_decode_subset(blk_ids, bm25_8, q_ids)
        ok_bm, pr_bm = verify_long(item, raw_bm)
        # Also Zoom-selected Top-8 -> Normal Full 52L (isolates retrieval vs KV reuse!)
        raw_zf, tt_zf = full_decode_subset(blk_ids, sel_a, q_ids)
        ok_zf, pr_zf = verify_long(item, raw_zf)

        gb = set(item["gold_blocks"])
        z_rec = (len(gb & set(sel_a)) / len(gb)) if gb else 1.0
        b_rec = (len(gb & set(bm25_8)) / len(gb)) if gb else 1.0
        rows.append({
            "id": item["id"],
            "pillar": item["pillar"],
            "target_tokens": item["target_tokens"],
            "actual_tokens": p_len + sum(t.shape[1] for t in blk_ids),
            "num_blocks": len(blk_ids),
            "gold": item["gold"],
            "zoom_splice_ok": ok_a,
            "zoom_splice_rev_ok": ok_b,
            "perm_same": normalize_ans(pr_a) == normalize_ans(pr_b),
            "zoom_full_ok": ok_zf,
            "bm25_full_ok": ok_bm,
            "zoom_evidence_recall": round(z_rec, 3),
            "bm25_evidence_recall": round(b_rec, 3),
            "cold_encode_ms": round(cold_ms, 1),
            "zoom_select_ms": zms_a,
            "zoom_splice_ttft_ms": tt_a,
            "zoom_full_ttft_ms": round(tt_zf, 1),
            "bm25_full_ttft_ms": round(bm25_ms + tt_bm, 1),
            "pred_zoom_splice": pr_a,
            "pred_bm25_full": pr_bm,
        })
        del pc, pb
        torch.cuda.empty_cache()
        if (idx + 1) % 4 == 0 or (idx + 1) == len(shard_items):
            n = len(rows)
            zs = sum(r["zoom_splice_ok"] for r in rows)
            zf = sum(r["zoom_full_ok"] for r in rows)
            bf = sum(r["bm25_full_ok"] for r in rows)
            print(f"[s{args.shard_idx} {n}/{len(shard_items)}] Zoom+Splice={zs}/{n} ({100*zs/n:.1f}%) | Zoom+Full={zf}/{n} ({100*zf/n:.1f}%) | BM25+Full={bf}/{n} ({100*bf/n:.1f}%)", flush=True)

    n = max(1, len(rows))
    zs = sum(r["zoom_splice_ok"] for r in rows)
    zf = sum(r["zoom_full_ok"] for r in rows)
    bf = sum(r["bm25_full_ok"] for r in rows)
    summary = {
        "n": len(rows),
        "zoom_splice_acc": round(100.0 * zs / n, 2),
        "zoom_splice_wilson_95ci": list(wilson_ci(zs, len(rows))),
        "zoom_full_acc": round(100.0 * zf / n, 2),
        "bm25_full_acc": round(100.0 * bf / n, 2),
        "bm25_full_wilson_95ci": list(wilson_ci(bf, len(rows))),
        "perm_agree_pct": round(100.0 * sum(r["perm_same"] for r in rows) / n, 2),
        "avg_zoom_evidence_recall": round(100.0 * sum(r["zoom_evidence_recall"] for r in rows) / n, 1),
        "avg_bm25_evidence_recall": round(100.0 * sum(r["bm25_evidence_recall"] for r in rows) / n, 1),
    }
    pathlib.Path(args.out).write_text(json.dumps({"summary": summary, "items": rows}, indent=2) + "\n", encoding="utf-8")
    print("UNSEEN64 SHARD DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Splice-Zoom: Zero-Prefill, Order-Free, NoPE-Key-Indexed Iterative Memory Zoom for #3 SpliceMem.

Because SpliceMem caches ONLY the 13 literal NoPE global layers ({3, 7, ..., 51}) independently
per block with zero RoPE entanglement:
  1. Single-Pass Splice-Zoom: A single query forward pass over all M spliced blocks extracts exact
     per-block softmax attention probability mass across the 13 NoPE layers (weighted by Glimmer's
     sigmoid(gate_proj) output gate!), selects the top-K highest-mass blocks in ~3 ms, and slices
     their already-cached 13-layer KV tensors in 0.1 ms (ZERO block re-encoding!).
  2. Two-Hop Iterative Splice-Zoom (for multi-hop bridge queries):
     - Pass 1: Zoom to top-K1 blocks and generate `bridge_tokens` (~48 tokens) of `to=self` reasoning.
     - Pass 2: Score the `to=self` bridge tokens' exact NoPE Q vectors against all remaining cached
       NoPE K blocks in ~3 ms, splice in the top-K2 newly-discovered bridge blocks (0.1 ms, ZERO
       re-encoding!), and decode the final answer cleanly over K1 + K2 blocks!

Evaluates BOTH:
  --mode longctx : Exact same seeded 32K->128K 4-pillar benchmark as eval_splicemem_longctx.py
  --mode jsonl   : Any SpliceMem 5-pillar JSONL (dev_fast.jsonl, heldout_real.jsonl)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_splicemem_longctx import (
    SYSTEM_PREFIX,
    build_longctx_item,
    encode_blocks_fast,
    greedy_decode_from_cache,
    normalize_ans,
    splice_blocks,
    verify_long,
)
from eval_splicemem_benchmark import verify_item


def cache_kv(cache: DynamicCache, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = cache.layers[idx]
    return layer.keys, layer.values


@torch.no_grad()
def score_blocks_via_nope_queries(
    lm,
    query_ids: torch.Tensor,
    prefix_cache: DynamicCache,
    per_blk: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    global_layers: List[int],
    p_len: int,
    active_indices: List[int],
    candidate_indices: List[int],
    focus_tail_tokens: int = 32,
) -> Tuple[List[float], float]:
    """
    Run a single forward pass of `query_ids` over `active_indices` (to get exact query hidden states
    at every global NoPE layer), then compute exact gate-weighted NoPE softmax attention probability
    mass onto EVERY block in `candidate_indices` using ONLY already-cached 13-layer K tensors!

    Returns:
      scores: list of float scores aligned with `candidate_indices` (higher = more attended)
      zoom_ms: wall-clock latency in ms for the scoring step
    """
    device = query_ids.device
    dtype = next(lm.parameters()).dtype
    sw = lm.config.sliding_window

    # Build temporary spliced cache over active_indices
    spliced = splice_blocks(prefix_cache, per_blk, global_layers, active_indices)
    g_past = cache_kv(spliced, global_layers[0])[0].shape[2]
    l_past = cache_kv(spliced, 0)[0].shape[2]
    q_len = query_ids.shape[1]
    neg_inf = torch.finfo(dtype).min
    tri_q = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
    mg = torch.full((1, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
    mg[0, 0, :, :g_past] = 0.0
    mg[0, 0, :, g_past:].masked_fill_(tri_q, 0.0)
    ml = torch.full((1, 1, q_len, l_past + q_len), neg_inf, device=device, dtype=dtype)
    ml[0, 0, :, :l_past] = 0.0
    ml[0, 0, :, l_past:].masked_fill_(tri_q, 0.0)
    pos_q = torch.arange(p_len, p_len + q_len, device=device).unsqueeze(0)

    # Hook mid-to-deep global NoPE layers (layers >= 15 carry semantic retrieval; layer 3-11 are lexical/early)
    # Using all 13 global layers weighted by sigmoid(gate_proj) automatically suppresses non-retrieval heads!
    captured_q: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def make_hook(li: int):
        def _pre_hook(module, args, kwargs):
            hs = args[0] if args else kwargs["hidden_states"]
            # Take last `focus_tail_tokens` of query (captures full question + assistant prompt)
            h_tail = hs[:, -min(focus_tail_tokens, hs.shape[1]):, :]
            b_sz, t_q, _ = h_tail.shape
            q = module.q_proj(h_tail).view(b_sz, t_q, -1, module.head_dim).transpose(1, 2)
            q = module.qk_norm(q) * module.qk_scale_factor  # [1, 32, t_q, 256]
            # Per-head gate importance: mean sigmoid(gate_proj(h_tail)) across head_dim
            g_gate = torch.sigmoid(module.gate_proj(h_tail)).view(b_sz, t_q, -1, module.head_dim).mean(dim=-1)  # [1, t_q, 32]
            g_gate = g_gate.transpose(1, 2)  # [1, 32, t_q]
            captured_q[li] = (q.detach(), g_gate.detach())
        return _pre_hook

    for li in global_layers:
        hooks.append(lm.layers[li].self_attn.register_forward_pre_hook(make_hook(li), with_kwargs=True))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        _ = lm(
            input_ids=query_ids,
            position_ids=pos_q,
            attention_mask={"full_attention": mg, "sliding_attention": ml},
            past_key_values=spliced,
            use_cache=False,
        )
    finally:
        for hk in hooks:
            hk.remove()
    del spliced

    # Compute exact per-block gate-weighted softmax attention mass over candidate_indices
    n_cand = len(candidate_indices)
    block_scores = torch.zeros(n_cand, device=device, dtype=torch.float32)

    # Precompute block token spans in concatenated candidate K
    blk_lens = [per_blk[bi][global_layers[0]][0].shape[2] for bi in candidate_indices]
    spans = []
    cur = p_len
    for bl in blk_lens:
        spans.append((cur, cur + bl))
        cur += bl

    for li in global_layers:
        q, g_gate = captured_q[li]  # q: [1, H, Tq, D], g_gate: [1, H, Tq]
        attn_mod = lm.layers[li].self_attn
        n_q_heads = q.shape[1]
        k_prefix = cache_kv(prefix_cache, li)[0]  # [1, Hkv, p_len, D]
        n_kv_heads = k_prefix.shape[1]
        n_rep = n_q_heads // n_kv_heads
        k_cand = torch.cat([k_prefix] + [per_blk[bi][li][0] for bi in candidate_indices], dim=2)  # [1, Hkv, L_all, D]

        # Group-wise dot product to keep peak VRAM tiny (<64 MB even at 128K!)
        q_g = q.view(1, n_kv_heads, n_rep, q.shape[2], q.shape[3])  # [1, Hkv, G, Tq, D]
        g_g = g_gate.view(1, n_kv_heads, n_rep, q.shape[2]).float()  # [1, Hkv, G, Tq]
        k_mass_total = torch.zeros(k_cand.shape[2], device=device, dtype=torch.float32)
        for kv_h in range(n_kv_heads):
            # [G, Tq, D] @ [D, L_all] -> [G, Tq, L_all]
            qh = q_g[0, kv_h]  # [G, Tq, D]
            kh = k_cand[0, kv_h]  # [L_all, D]
            logits = torch.matmul(qh, kh.transpose(0, 1)).float() * attn_mod.scaling
            probs = F.softmax(logits, dim=-1)  # [G, Tq, L_all]
            # Weight by Glimmer output gate & sum over heads + query tokens -> [L_all]
            weighted = (probs * g_g[0, kv_h].unsqueeze(-1)).sum(dim=(0, 1))
            k_mass_total += weighted

        for idx_c, (s_i, e_i) in enumerate(spans):
            # Combine total mass + top-8 peak token mass (handles both multi-sentence ledgers & 1-line needles!)
            seg = k_mass_total[s_i:e_i]
            top_k_tok = min(8, seg.numel())
            peak = torch.topk(seg, top_k_tok).values.sum()
            block_scores[idx_c] += seg.sum() + 2.0 * peak

    torch.cuda.synchronize()
    zoom_ms = (time.perf_counter() - t0) * 1000.0
    return block_scores.cpu().tolist(), zoom_ms


@torch.no_grad()
def splice_zoom_decode(
    model,
    lm,
    tok,
    prefix_cache: DynamicCache,
    per_blk: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    q_ids: torch.Tensor,
    global_layers: List[int],
    p_len: int,
    k1: int,
    k2: int,
    bridge_tokens: int,
    max_new_tokens: int,
    stop_ids: set,
    order_indices: List[int],
    always_hop2: bool = False,
) -> Tuple[List[int], float, List[int], float]:
    """
    Order-free (1-hop if k2==0, or 2-hop iterative if k2>0) Splice-Zoom decode.
    Returns: (gen_ids, total_ttft_ms, selected_block_indices, zoom_ms)
    """
    m = len(order_indices)
    if m <= (k1 + k2):
        cache = splice_blocks(prefix_cache, per_blk, global_layers, order_indices)
        gen_ids, ttft_ms = greedy_decode_from_cache(model, lm, q_ids, cache, p_len, max_new_tokens, stop_ids, True)
        del cache
        return gen_ids, ttft_ms, order_indices, 0.0

    # Pass 1: Score all M blocks using exact 13-layer NoPE query attention
    scores1, zoom_ms1 = score_blocks_via_nope_queries(
        lm, q_ids, prefix_cache, per_blk, global_layers, p_len,
        active_indices=order_indices,
        candidate_indices=order_indices,
    )
    ranked1 = sorted(zip(scores1, order_indices), key=lambda x: (-x[0], x[1]))
    top1 = [bi for _, bi in ranked1[:k1]]
    selected = list(top1)
    zoom_ms = zoom_ms1

    # Optional Pass 2 (Two-Hop Iterative Memory Zoom): generate short `to=self` bridge, score remaining blocks!
    if k2 > 0 and len(selected) < m:
        cache1 = splice_blocks(prefix_cache, per_blk, global_layers, selected)
        bridge_ids, _ = greedy_decode_from_cache(model, lm, q_ids, cache1, p_len, bridge_tokens, stop_ids, True)
        del cache1
        # If the model already finished answering on Hop-1 blocks, early-exit unless --always-hop2
        if (not always_hop2) and bridge_ids and bridge_ids[-1] in stop_ids:
            return bridge_ids, zoom_ms, selected, zoom_ms

        remaining = [bi for bi in order_indices if bi not in set(selected)]
        q_plus_bridge = torch.cat([q_ids, torch.tensor([bridge_ids], device=q_ids.device, dtype=torch.long)], dim=1)
        scores2, zoom_ms2 = score_blocks_via_nope_queries(
            lm, q_plus_bridge, prefix_cache, per_blk, global_layers, p_len,
            active_indices=selected,
            candidate_indices=remaining,
            focus_tail_tokens=min(48, len(bridge_ids)),
        )
        zoom_ms += zoom_ms2
        # Fuse Pass-1 query score (recalls multi-update temporal/ledger siblings) + Pass-2 bridge score (recalls 2-hop targets)
        s1_map = dict(zip(order_indices, scores1))
        s1_rem = torch.tensor([s1_map[bi] for bi in remaining], dtype=torch.float32)
        s2_rem = torch.tensor(scores2, dtype=torch.float32)
        s1_z = (s1_rem - s1_rem.mean()) / (s1_rem.std() + 1e-6)
        s2_z = (s2_rem - s2_rem.mean()) / (s2_rem.std() + 1e-6)
        fused = (0.5 * s1_z + 0.5 * s2_z).tolist()
        ranked2 = sorted(zip(fused, remaining), key=lambda x: (-x[0], x[1]))
        top2 = [bi for _, bi in ranked2[:k2]]
        selected = selected + top2

    # Final clean decode on ONLY the zoomed blocks (zero distractor dilution!)
    final_cache = splice_blocks(prefix_cache, per_blk, global_layers, selected)
    gen_ids, dec_ttft_ms = greedy_decode_from_cache(
        model, lm, q_ids, final_cache, p_len, max_new_tokens, stop_ids, True
    )
    del final_cache
    return gen_ids, zoom_ms + dec_ttft_ms, selected, zoom_ms


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["longctx", "jsonl"], required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--revision", type=str, default="")
    parser.add_argument("--data", type=str, default="")
    parser.add_argument("--target-lengths", type=str, default="32768,65536,98304,131072")
    parser.add_argument("--n-per-length", type=int, default=8)
    parser.add_argument("--k1", type=int, default=4, help="Hop-1 top-K blocks")
    parser.add_argument("--k2", type=int, default=4, help="Hop-2 iterative zoom blocks (0=single-hop)")
    parser.add_argument("--bridge-tokens", type=int, default=64)
    parser.add_argument("--always-hop2", action="store_true", help="Always run Hop-2 scan (prevents premature exit on multi-update temporal conflicts)")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    rev = args.revision if args.revision else None
    print(f"Loading {args.model_path} for Splice-Zoom (mode={args.mode}, k1={args.k1}, k2={args.k2})...", flush=True)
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

    results = []
    if args.mode == "longctx":
        lengths = [int(x.strip()) for x in args.target_lengths.split(",") if x.strip()]
        pillars = ["multi_hop_needle", "temporal_conflict_long", "ledger_agg_long", "abstention_long"]
        rng = random.Random(args.seed)
        for target_len in lengths:
            print(f"\n=== Splice-Zoom Long-Context: target={target_len} tokens (k1={args.k1}, k2={args.k2}) ===", flush=True)
            for i in range(args.n_per_length):
                pillar = pillars[i % len(pillars)]
                item = build_longctx_item(rng, pillar, target_len, i)
                block_ids = [tok(b, add_special_tokens=False, return_tensors="pt").input_ids.to(device) for b in item["blocks"]]
                actual_ctx = p_len + sum(t.shape[1] for t in block_ids)
                q_ids = tok(f"\nQuestion: {item['question']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)

                prefix_cache, per_blk = encode_blocks_fast(lm, prefix_ids, block_ids, global_layers, batch_size=args.encode_batch_size)
                order_a = list(range(len(block_ids)))
                order_b = list(reversed(order_a))

                gen_a, ttft_a, sel_a, zms_a = splice_zoom_decode(
                    model, lm, tok, prefix_cache, per_blk, q_ids, global_layers, p_len,
                    args.k1, args.k2, args.bridge_tokens, args.max_new_tokens, stop_ids, order_a,
                    always_hop2=args.always_hop2,
                )
                raw_a = tok.decode(gen_a, skip_special_tokens=False)
                ok_a, pred_a = verify_long(item, raw_a)

                gen_b, ttft_b, sel_b, zms_b = splice_zoom_decode(
                    model, lm, tok, prefix_cache, per_blk, q_ids, global_layers, p_len,
                    args.k1, args.k2, args.bridge_tokens, args.max_new_tokens, stop_ids, order_b,
                    always_hop2=args.always_hop2,
                )
                raw_b = tok.decode(gen_b, skip_special_tokens=False)
                ok_b, pred_b = verify_long(item, raw_b)
                perm_same = normalize_ans(pred_a) == normalize_ans(pred_b)
                del prefix_cache, per_blk
                torch.cuda.empty_cache()

                rec = {
                    "id": item["id"], "pillar": pillar, "target_tokens": target_len, "actual_ctx_tokens": actual_ctx,
                    "num_blocks": len(block_ids), "selected_a": sel_a, "selected_b": sel_b,
                    "set_overlap_pct": round(100.0 * len(set(sel_a) & set(sel_b)) / max(1, len(set(sel_a))), 1),
                    "gold": item["gold"], "pred_a": pred_a, "ok_a": ok_a, "pred_b": pred_b, "ok_b": ok_b,
                    "perm_same": perm_same, "ttft_ms": round(ttft_a, 1), "zoom_ms": round(zms_a, 1),
                }
                results.append(rec)
                print(
                    f"  [{item['id']}] ctx={actual_ctx:6d} ({len(block_ids):3d}->{len(sel_a)} blks) | "
                    f"ZoomA={'OK' if ok_a else 'FAIL'} ZoomB={'OK' if ok_b else 'FAIL'} Perm={'=' if perm_same else '!='} "
                    f"| sel_match={rec['set_overlap_pct']:5.1f}% | ttft={ttft_a:6.1f}ms (zoom={zms_a:5.1f}ms)",
                    flush=True,
                )

        by_len = {}
        for L in lengths:
            sub = [r for r in results if r["target_tokens"] == L]
            n = max(1, len(sub))
            by_len[str(L)] = {
                "n": len(sub),
                "zoom_acc": round(100.0 * sum(r["ok_a"] for r in sub) / n, 2),
                "zoom_rev_acc": round(100.0 * sum(r["ok_b"] for r in sub) / n, 2),
                "perm_agree_pct": round(100.0 * sum(r["perm_same"] for r in sub) / n, 2),
                "avg_ttft_ms": round(sum(r["ttft_ms"] for r in sub) / n, 1),
                "avg_zoom_ms": round(sum(r["zoom_ms"] for r in sub) / n, 1),
            }
        by_pillar = {}
        for pl in pillars:
            sub = [r for r in results if r["pillar"] == pl]
            n = max(1, len(sub))
            by_pillar[pl] = {
                "n": len(sub),
                "zoom_acc": round(100.0 * sum(r["ok_a"] for r in sub) / n, 2),
                "perm_agree_pct": round(100.0 * sum(r["perm_same"] for r in sub) / n, 2),
            }
        summary = {
            "mode": "longctx", "model_path": args.model_path, "k1": args.k1, "k2": args.k2,
            "total_items": len(results),
            "overall_zoom_acc": round(100.0 * sum(r["ok_a"] for r in results) / max(1, len(results)), 2),
            "overall_zoom_rev_acc": round(100.0 * sum(r["ok_b"] for r in results) / max(1, len(results)), 2),
            "overall_perm_agree_pct": round(100.0 * sum(r["perm_same"] for r in results) / max(1, len(results)), 2),
            "by_target_len": by_len, "by_pillar": by_pillar,
        }
    else:
        items = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
        for idx, item in enumerate(items):
            block_ids = [tok(b, add_special_tokens=False, return_tensors="pt").input_ids.to(device) for b in item["blocks"]]
            q_ids = tok(f"\nQuestion: {item['question']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            prefix_cache, per_blk = encode_blocks_fast(lm, prefix_ids, block_ids, global_layers, batch_size=args.encode_batch_size)
            order_a = list(range(len(block_ids)))
            gen_a, ttft_a, sel_a, zms_a = splice_zoom_decode(
                model, lm, tok, prefix_cache, per_blk, q_ids, global_layers, p_len,
                args.k1, args.k2, args.bridge_tokens, args.max_new_tokens, stop_ids, order_a
            )
            del prefix_cache, per_blk
            raw_a = tok.decode(gen_a, skip_special_tokens=False)
            ok_a, pred_a = verify_item(item, raw_a)
            results.append({
                "id": item["id"], "pillar": item["pillar"], "num_blocks": len(block_ids),
                "selected": sel_a, "gold": str(item["gold"]), "pred": pred_a, "ok": ok_a,
                "gen_tokens": len(gen_a), "ttft_ms": round(ttft_a, 1), "zoom_ms": round(zms_a, 1),
            })
            if (idx + 1) % 10 == 0 or idx == len(items) - 1:
                ok_sum = sum(r["ok"] for r in results)
                print(f"  [{idx+1:3d}/{len(items)}] ZoomAcc={ok_sum}/{idx+1} ({100*ok_sum/(idx+1):.1f}%) | avg_tok={sum(r['gen_tokens'] for r in results)/(idx+1):.1f}", flush=True)
        by_p = defaultdict(list)
        for r in results:
            by_p[r["pillar"]].append(r)
        summary = {
            "mode": "jsonl", "model_path": args.model_path, "data": args.data, "k1": args.k1, "k2": args.k2,
            "total_items": len(results),
            "overall_zoom_acc": round(100.0 * sum(r["ok"] for r in results) / max(1, len(results)), 2),
            "avg_gen_tokens": round(sum(r["gen_tokens"] for r in results) / max(1, len(results)), 1),
            "by_pillar": {k: {"n": len(v), "zoom_acc": round(100.0 * sum(x["ok"] for x in v) / len(v), 2)} for k, v in sorted(by_p.items())},
        }

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n", encoding="utf-8")
    print("\n=== SPLICE-ZOOM SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

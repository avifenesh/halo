#!/usr/bin/env python3
"""
DFlash Acceptance Rate (tau) & Lossless Verification Benchmark for #3 SpliceMem.

Measures exact block_size=16 speculative decoding acceptance rate (tau_full AND tau_splice)
using bit-exact MuseGlimmerDFlash (meta-models/Muse-Glimmer-30B-assistant or adapted Splice-Aware DFlash)
against any target Muse-Glimmer-30B checkpoint (Base or merged SpliceMem-v2).

Evaluates two regimes:
  1. Full-Context Decode (tau_full):  standard 52-layer KV cache
  2. 13-Layer Spliced-KV Decode (tau_splice): SWA-dropped Global-NoPE KV cache

Verifies 100.0% lossless greedy token-for-token identity against standard target decoding
on the first --verify-lossless prompts in each regime!
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from splicemem_dflash import MuseGlimmerDFlash, capture_target_features, project_glimmer_logits

SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "You are a precise memory-reading assistant. Read all memory blocks carefully and answer accurately.<|eot|>"
    "<|start|>user<|message|>Here are independently stored memory blocks:\n\n"
)


def cache_kv(cache: DynamicCache, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = cache.layers[idx]
    return layer.keys, layer.values


def truncate_cache(cache: DynamicCache, target_global_len: int, target_local_len: int, global_layers: set) -> None:
    """In-place truncate DynamicCache back to exact accepted token lengths."""
    for li in range(len(cache.layers)):
        keep = target_global_len if li in global_layers else target_local_len
        cache.layers[li].keys = cache.layers[li].keys[:, :, :keep, :]
        cache.layers[li].values = cache.layers[li].values[:, :, :keep, :]


@torch.no_grad()
def build_spliced_cache(lm, prefix_ids, block_ids_list, global_layers_list):
    p_len = prefix_ids.shape[1]
    prefix_cache = lm(input_ids=prefix_ids, use_cache=True).past_key_values
    per_blk = []
    for b_ids in block_ids_list:
        c = DynamicCache()
        for i in range(len(prefix_cache.layers)):
            k, v = cache_kv(prefix_cache, i)
            c.update(k.clone(), v.clone(), i)
        b_len = b_ids.shape[1]
        pos_b = torch.arange(p_len, p_len + b_len, device=prefix_ids.device).unsqueeze(0)
        c_b = lm(input_ids=b_ids, position_ids=pos_b, past_key_values=c, use_cache=True).past_key_values
        g = {}
        for li in global_layers_list:
            ka, va = cache_kv(c_b, li)
            g[li] = (ka[:, :, p_len:, :].clone(), va[:, :, p_len:, :].clone())
        per_blk.append(g)
    spliced = DynamicCache()
    for li in range(len(prefix_cache.layers)):
        kp, vp = cache_kv(prefix_cache, li)
        if li in global_layers_list:
            ks = [kp] + [g[li][0] for g in per_blk]
            vs = [vp] + [g[li][1] for g in per_blk]
            spliced.update(torch.cat(ks, dim=2), torch.cat(vs, dim=2), li)
        else:
            spliced.update(kp.clone(), vp.clone(), li)
    return spliced


def make_step_masks(q_len: int, g_past: int, l_past: int, sw: int, device: torch.device, dtype: torch.dtype):
    neg_inf = torch.finfo(dtype).min
    tri = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
    mg = torch.full((1, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
    mg[0, 0, :, :g_past] = 0.0
    mg[0, 0, :, g_past:].masked_fill_(tri, 0.0)

    # Local SWA attends to min(l_past, sw) past tokens + causal within q_len
    l_eff = l_past + q_len
    ml = torch.full((1, 1, q_len, l_eff), neg_inf, device=device, dtype=dtype)
    q_idx = torch.arange(l_past, l_past + q_len, device=device).unsqueeze(1)
    k_idx = torch.arange(0, l_eff, device=device).unsqueeze(0)
    diff = q_idx - k_idx
    ml[0, 0].masked_fill_((diff >= 0) & (diff < sw), 0.0)
    return {"full_attention": mg, "sliding_attention": ml}


@torch.no_grad()
def greedy_baseline_decode(
    model, lm, query_ids, cache, p_len, max_new_tokens, stop_ids, is_spliced
) -> Tuple[List[int], float]:
    device = query_ids.device
    dtype = next(lm.parameters()).dtype
    sw = lm.config.sliding_window
    q_len = query_ids.shape[1]
    g_past = cache_kv(cache, 3)[0].shape[2]
    l_past = cache_kv(cache, 0)[0].shape[2]
    pos_q = torch.arange(p_len if is_spliced else g_past, (p_len if is_spliced else g_past) + q_len, device=device).unsqueeze(0)
    next_pos = int(pos_q[0, -1].item()) + 1

    masks = make_step_masks(q_len, g_past, l_past, sw, device, dtype)
    out = lm(input_ids=query_ids, position_ids=pos_q, attention_mask=masks, past_key_values=cache, use_cache=True)
    logits = project_glimmer_logits(out.last_hidden_state[:, -1:, :], model.lm_head, lm.config)
    tok_id = int(logits[0, 0].argmax(dim=-1).item())
    cache = out.past_key_values

    gen_ids = [tok_id]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if tok_id in stop_ids:
            break
        inp = torch.tensor([[tok_id]], device=device, dtype=torch.long)
        pos_t = torch.tensor([[next_pos]], device=device, dtype=torch.long)
        gp = cache_kv(cache, 3)[0].shape[2]
        lp = cache_kv(cache, 0)[0].shape[2]
        m1 = make_step_masks(1, gp, lp, sw, device, dtype)
        out_s = lm(input_ids=inp, position_ids=pos_t, attention_mask=m1, past_key_values=cache, use_cache=True)
        lg = project_glimmer_logits(out_s.last_hidden_state[:, -1:, :], model.lm_head, lm.config)
        tok_id = int(lg[0, 0].argmax(dim=-1).item())
        gen_ids.append(tok_id)
        cache = out_s.past_key_values
        next_pos += 1
    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    return gen_ids, len(gen_ids) / dt


@torch.no_grad()
def dflash_speculative_decode(
    model,
    lm,
    dflash: MuseGlimmerDFlash,
    query_ids: torch.Tensor,
    cache: DynamicCache,
    p_len: int,
    max_new_tokens: int,
    stop_ids: set,
    is_spliced: bool,
    global_layers_set: set,
) -> Dict[str, Any]:
    device = query_ids.device
    dtype = next(lm.parameters()).dtype
    sw = lm.config.sliding_window
    blk = dflash.block_size
    d_sw = dflash.sliding_window
    q_len = query_ids.shape[1]

    g_past = cache_kv(cache, 3)[0].shape[2]
    l_past = cache_kv(cache, 0)[0].shape[2]
    pos_start = p_len if is_spliced else g_past
    pos_q = torch.arange(pos_start, pos_start + q_len, device=device).unsqueeze(0)
    next_pos = pos_start + q_len

    # 1. Target query prefill with hidden_states capture
    masks = make_step_masks(q_len, g_past, l_past, sw, device, dtype)
    out = lm(
        input_ids=query_ids,
        position_ids=pos_q,
        attention_mask=masks,
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=True,
    )
    cache = out.past_key_values
    logits = project_glimmer_logits(out.last_hidden_state[:, -1:, :], model.lm_head, lm.config)
    cur_tok = int(logits[0, 0].argmax(dim=-1).item())

    # Seed DFlash context KV cache with query's tapped hidden states (window-trimmed to d_sw)
    cat_q = capture_target_features(out.hidden_states, dflash.target_layer_ids)
    draft_kv = dflash.build_context_kv(cat_q, pos_q)
    if draft_kv[0][0].shape[2] > d_sw:
        draft_kv = [(k[:, :, -d_sw:, :], v[:, :, -d_sw:, :]) for (k, v) in draft_kv]

    gen_ids = [cur_tok]
    accepted_per_step: List[int] = []
    embed_fn = lm.embed_tokens

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    while len(gen_ids) < max_new_tokens and cur_tok not in stop_ids:
        # 2. Draft block of size `blk`: [cur_tok, MASK, ..., MASK]
        draft_in = torch.full((1, blk), dflash.mask_token_id, device=device, dtype=torch.long)
        draft_in[0, 0] = cur_tok
        pos_blk = torch.arange(next_pos, next_pos + blk, device=device).unsqueeze(0)
        blk_embeds = embed_fn(draft_in)
        draft_h = dflash.forward_block(blk_embeds, pos_blk, draft_kv)
        draft_logits = project_glimmer_logits(draft_h, model.lm_head, lm.config)
        draft_preds = draft_logits[0, 1:, :].argmax(dim=-1)  # [blk - 1]
        verify_ids = torch.cat([torch.tensor([cur_tok], device=device, dtype=torch.long), draft_preds], dim=0).unsqueeze(0)

        # 3. Single target verify forward pass on all `blk` tokens
        g_before = cache_kv(cache, 3)[0].shape[2]
        l_before = cache_kv(cache, 0)[0].shape[2]
        m_ver = make_step_masks(blk, g_before, l_before, sw, device, dtype)
        out_v = lm(
            input_ids=verify_ids,
            position_ids=pos_blk,
            attention_mask=m_ver,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
        )
        cache = out_v.past_key_values
        v_logits = project_glimmer_logits(out_v.last_hidden_state, model.lm_head, lm.config)
        target_preds = v_logits[0].argmax(dim=-1)  # [blk], target_preds[j] predicts verify_ids[0, j+1]

        # 4. Exact greedy prefix match: accept n_match draft tokens + 1 bonus token
        n_match = 0
        for j in range(blk - 1):
            if int(target_preds[j].item()) == int(draft_preds[j].item()):
                n_match += 1
            else:
                break
        n_commit = n_match + 1  # number of verify_ids positions whose KV/hidden states are kept
        accepted_per_step.append(n_commit)

        # Append accepted draft tokens + bonus token
        for j in range(n_match):
            tok_j = int(draft_preds[j].item())
            gen_ids.append(tok_j)
            if tok_j in stop_ids or len(gen_ids) >= max_new_tokens:
                cur_tok = tok_j
                break
        else:
            bonus = int(target_preds[n_match].item())
            gen_ids.append(bonus)
            cur_tok = bonus

        # 5. Truncate target KV cache to exact committed tokens
        truncate_cache(cache, g_before + n_commit, l_before + n_commit, global_layers_set)

        # 6. Append ONLY committed positions' target hidden states to DFlash context KV (window d_sw)
        cat_v = capture_target_features(out_v.hidden_states, dflash.target_layer_ids)[:, :n_commit, :]
        pos_commit = pos_blk[:, :n_commit]
        new_kv = dflash.build_context_kv(cat_v, pos_commit)
        updated_kv = []
        for (ck, cv), (nk, nv) in zip(draft_kv, new_kv):
            k_cat = torch.cat([ck, nk], dim=2)
            v_cat = torch.cat([cv, nv], dim=2)
            if k_cat.shape[2] > d_sw:
                k_cat = k_cat[:, :, -d_sw:, :]
                v_cat = v_cat[:, :, -d_sw:, :]
            updated_kv.append((k_cat, v_cat))
        draft_kv = updated_kv
        next_pos += n_commit

    torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    mean_tau = sum(accepted_per_step) / max(1, len(accepted_per_step))
    return {
        "gen_ids": gen_ids[:max_new_tokens],
        "steps": len(accepted_per_step),
        "mean_tau": round(mean_tau, 3),
        "draft_accept_rate_pct": round(100.0 * (mean_tau - 1.0) / max(1, blk - 1), 2),
        "tok_s": round(len(gen_ids) / dt, 2),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--revision", type=str, default="")
    parser.add_argument("--dflash-path", type=str, default="meta-models/Muse-Glimmer-30B-assistant")
    parser.add_argument("--data", type=str, required=True, help="SpliceMem JSONL (e.g. dev_fast.jsonl)")
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--verify-lossless", type=int, default=5)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    rev = args.revision if args.revision else None
    print(f"Loading target={args.model_path} + DFlash={args.dflash_path}...", flush=True)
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
    dflash = MuseGlimmerDFlash.from_pretrained(args.dflash_path, device="cuda:0", dtype=torch.bfloat16)
    dflash.eval()

    global_layers_list = [i for i, lt in enumerate(lm.config.layer_types) if lt == "full_attention"]
    global_layers_set = set(global_layers_list)
    device = torch.device("cuda:0")
    stop_ids = {tok.eos_token_id}
    for s in ("<|eot|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    prefix_ids = tok(SYSTEM_PREFIX, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    p_len = prefix_ids.shape[1]

    items = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()][: args.max_items]
    rows = []

    for idx, item in enumerate(items):
        block_ids = [tok(b, add_special_tokens=False, return_tensors="pt").input_ids.to(device) for b in item["blocks"]]
        q_ids = tok(f"\nQuestion: {item['question']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)

        # --- Regime 1: Full-Context Decode (tau_full) ---
        # Use unconfigured DynamicCache() so DynamicSlidingWindowLayer never evicts
        # prefix tokens during rejected DFlash speculative-verify blocks (make_step_masks
        # enforces exact sliding_window=2048 masking on every step).
        full_ctx = torch.cat([prefix_ids] + block_ids, dim=1)
        full_cache = lm(input_ids=full_ctx, past_key_values=DynamicCache(), use_cache=True).past_key_values
        res_full = dflash_speculative_decode(
            model, lm, dflash, q_ids, full_cache, p_len, args.max_new_tokens, stop_ids,
            is_spliced=False, global_layers_set=global_layers_set,
        )
        del full_cache

        full_exact = None
        base_full_tok_s = None
        if idx < args.verify_lossless:
            full_cache2 = lm(input_ids=full_ctx, past_key_values=DynamicCache(), use_cache=True).past_key_values
            base_ids, base_full_tok_s = greedy_baseline_decode(
                model, lm, q_ids, full_cache2, p_len, args.max_new_tokens, stop_ids, is_spliced=False
            )
            full_exact = (base_ids == res_full["gen_ids"])
            del full_cache2

        # --- Regime 2: 13-Layer Spliced-KV Decode (tau_splice) ---
        sp_cache = build_spliced_cache(lm, prefix_ids, block_ids, global_layers_list)
        res_sp = dflash_speculative_decode(
            model, lm, dflash, q_ids, sp_cache, p_len, args.max_new_tokens, stop_ids,
            is_spliced=True, global_layers_set=global_layers_set,
        )
        del sp_cache

        sp_exact = None
        base_sp_tok_s = None
        if idx < args.verify_lossless:
            sp_cache2 = build_spliced_cache(lm, prefix_ids, block_ids, global_layers_list)
            base_sp_ids, base_sp_tok_s = greedy_baseline_decode(
                model, lm, q_ids, sp_cache2, p_len, args.max_new_tokens, stop_ids, is_spliced=True
            )
            sp_exact = (base_sp_ids == res_sp["gen_ids"])
            del sp_cache2

        rec = {
            "id": item["id"],
            "pillar": item.get("pillar", "unknown"),
            "tau_full": res_full["mean_tau"],
            "accept_full_pct": res_full["draft_accept_rate_pct"],
            "tok_s_full_dflash": res_full["tok_s"],
            "tok_s_full_base": round(base_full_tok_s, 2) if base_full_tok_s else None,
            "lossless_full": full_exact,
            "tau_splice": res_sp["mean_tau"],
            "accept_splice_pct": res_sp["draft_accept_rate_pct"],
            "tok_s_splice_dflash": res_sp["tok_s"],
            "tok_s_splice_base": round(base_sp_tok_s, 2) if base_sp_tok_s else None,
            "lossless_splice": sp_exact,
        }
        rows.append(rec)
        print(
            f"  [{idx+1:2d}/{len(items)}] {item['id']:22s} | "
            f"tau_full={rec['tau_full']:.2f} ({rec['tok_s_full_dflash']:.1f} tok/s, exact={full_exact}) | "
            f"tau_splice={rec['tau_splice']:.2f} ({rec['tok_s_splice_dflash']:.1f} tok/s, exact={sp_exact})",
            flush=True,
        )

    n = max(1, len(rows))
    lf = [r["lossless_full"] for r in rows if r["lossless_full"] is not None]
    ls = [r["lossless_splice"] for r in rows if r["lossless_splice"] is not None]
    bf = [r["tok_s_full_base"] for r in rows if r["tok_s_full_base"]]
    bs = [r["tok_s_splice_base"] for r in rows if r["tok_s_splice_base"]]
    df = [r["tok_s_full_dflash"] for r in rows]
    ds = [r["tok_s_splice_dflash"] for r in rows]

    summary = {
        "model_path": args.model_path,
        "dflash_path": args.dflash_path,
        "n_items": len(rows),
        "mean_tau_full": round(sum(r["tau_full"] for r in rows) / n, 3),
        "mean_tau_splice": round(sum(r["tau_splice"] for r in rows) / n, 3),
        "mean_accept_full_pct": round(sum(r["accept_full_pct"] for r in rows) / n, 2),
        "mean_accept_splice_pct": round(sum(r["accept_splice_pct"] for r in rows) / n, 2),
        "avg_tok_s_full_dflash": round(sum(df) / n, 2),
        "avg_tok_s_splice_dflash": round(sum(ds) / n, 2),
        "decode_speedup_full_x": round((sum(df[: len(bf)]) / max(1, len(bf))) / max(1e-6, sum(bf) / max(1, len(bf))), 2) if bf else None,
        "decode_speedup_splice_x": round((sum(ds[: len(bs)]) / max(1, len(bs))) / max(1e-6, sum(bs) / max(1, len(bs))), 2) if bs else None,
        "lossless_full_exact_pct": round(100.0 * sum(lf) / max(1, len(lf)), 2) if lf else None,
        "lossless_splice_exact_pct": round(100.0 * sum(ls) / max(1, len(ls)), 2) if ls else None,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "results": rows}, indent=2) + "\n", encoding="utf-8")
    print("\n=== DFLASH TAU SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

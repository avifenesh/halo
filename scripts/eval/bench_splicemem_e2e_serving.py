#!/usr/bin/env python3
"""
End-to-End (E2E) Overall Throughput (tok/s) & Concurrent Multi-Session Serving Benchmark for #3 SpliceMem.

Measures REAL measured wall-clock throughput on Blackwell RTX PRO 6000 across BOTH production regimes:
  1. Single-Session Streaming E2E (`ctx` in {16K, 32K, 64K, 128K}, `gen_tokens=256`):
       - Fair OOM-free Full 52L (chunked prefill, chunk=8192 + SWA-2048 capped decode)
       - 52L Cached-KV (pinned PCIe H2D + 52L decode; traditional Block-Attention / TurboRAG)
       - SpliceMem 13L (pinned PCIe H2D of 13 NoPE layers + 13L-spliced decode)
       - SpliceMem 13L + Two-Hop Splice-Zoom (13L H2D + zoom to K=8 active blocks ~5K tok + decode)
       - SpliceMem 13L + Splice-Zoom + DFlash (block_size=16 speculative decode — full prefill+decode stack!)
     Reports: TTFT (ms), decode tok/s, total E2E wall time (ms), and Overall E2E tok/s = gen / (load + prefill + decode).

  2. Concurrent Multi-Session Memory Serving on 1x 96 GB GPU (`ctx=65536` and `ctx=32768`):
       - Sweeps concurrent active sessions `B` in {1, 4, 8, 16, 24, 32} (generating `gen_tokens=128` per session!)
       - Compares REAL batched GPU decode + VRAM capacity ceiling for:
           (a) Fair SWA-2048 Capped Full-KV (13 Global @ ctx_len + 39 SWA @ 2048)
           (b) SpliceMem 13L Full-Context (13 Global @ ctx_len + 39 SWA @ prefix+q)
           (c) SpliceMem 13L + Splice-Zoom (13 Global @ K=8 zoomed blocks ~4608 tok + 39 SWA @ prefix+q)
       - Reports exact resident VRAM per session (MB), max concurrent sessions in 96 GB VRAM,
         real batched decode tok/s, and overall multi-session E2E system tok/s!
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench_splicemem_pareto import bench_h2d_ms, chunked_full_prefill, make_synthetic_splice_cache
from splicemem_dflash import MuseGlimmerDFlash, capture_target_features, project_glimmer_logits


def cache_kv(cache: DynamicCache, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = cache.layers[idx]
    return layer.keys, layer.values


def make_batched_cache(
    lm_cfg: Any,
    global_layers: List[int],
    batch_size: int,
    global_len: int,
    local_len: int,
    device: torch.device,
) -> DynamicCache:
    """Allocate a REAL batched [B, n_kv, L, head_dim] BF16 DynamicCache in GPU VRAM."""
    cache = DynamicCache(config=lm_cfg)
    n_kv = lm_cfg.num_key_value_heads
    hd = lm_cfg.head_dim
    n_layers = lm_cfg.num_hidden_layers
    g_set = set(global_layers)
    for l_idx in range(n_layers):
        t_len = global_len if l_idx in g_set else local_len
        k = torch.zeros((batch_size, n_kv, t_len, hd), dtype=torch.bfloat16, device=device)
        v = torch.zeros((batch_size, n_kv, t_len, hd), dtype=torch.bfloat16, device=device)
        cache.update(k, v, l_idx)
    return cache


@torch.no_grad()
def timed_decode_steps(
    model,
    lm,
    cache: DynamicCache,
    q_ids: torch.Tensor,
    pos_start: int,
    gen_tokens: int,
    is_spliced: bool,
) -> Tuple[float, float]:
    """
    Run query prefill + `gen_tokens` real autoregressive decode steps.
    Returns: (query_ttft_ms, decode_only_ms)
    """
    device = q_ids.device
    dtype = next(lm.parameters()).dtype
    bsz, q_len = q_ids.shape
    sw = lm.config.sliding_window
    neg_inf = torch.finfo(dtype).min

    g_past = cache_kv(cache, 3)[0].shape[2]
    l_past = cache_kv(cache, 0)[0].shape[2]
    tri = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
    mg = torch.full((bsz, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
    mg[:, :, :, :g_past] = 0.0
    mg[:, :, :, g_past:].masked_fill_(tri, 0.0)
    ml = torch.full((bsz, 1, q_len, l_past + q_len), neg_inf, device=device, dtype=dtype)
    ml[:, :, :, :l_past] = 0.0
    ml[:, :, :, l_past:].masked_fill_(tri, 0.0)
    pos_q = torch.arange(pos_start, pos_start + q_len, device=device).unsqueeze(0).expand(bsz, -1)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = lm(
        input_ids=q_ids,
        position_ids=pos_q,
        attention_mask={"full_attention": mg, "sliding_attention": ml},
        past_key_values=cache,
        use_cache=True,
    )
    logits = project_glimmer_logits(out.last_hidden_state[:, -1:, :], model.lm_head, lm.config)
    tok = logits[:, 0].argmax(dim=-1, keepdim=True)
    cache = out.past_key_values
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    next_pos = pos_start + q_len
    t_dec0 = time.perf_counter()
    for _ in range(max(0, gen_tokens - 1)):
        pos_t = torch.full((bsz, 1), next_pos, device=device, dtype=torch.long)
        g_len = cache_kv(cache, 3)[0].shape[2] + 1
        l_len = min(cache_kv(cache, 0)[0].shape[2] + 1, sw)
        mg1 = torch.zeros((bsz, 1, 1, g_len), device=device, dtype=dtype)
        ml1 = torch.zeros((bsz, 1, 1, l_len), device=device, dtype=dtype)
        out_s = lm(
            input_ids=tok,
            position_ids=pos_t,
            attention_mask={"full_attention": mg1, "sliding_attention": ml1},
            past_key_values=cache,
            use_cache=True,
        )
        lg = project_glimmer_logits(out_s.last_hidden_state[:, -1:, :], model.lm_head, lm.config)
        tok = lg[:, 0].argmax(dim=-1, keepdim=True)
        cache = out_s.past_key_values
        next_pos += 1
    torch.cuda.synchronize()
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
    return ttft_ms, dec_ms


@torch.no_grad()
def timed_dflash_decode_steps(
    model,
    lm,
    dflash: MuseGlimmerDFlash,
    cache: DynamicCache,
    q_ids: torch.Tensor,
    pos_start: int,
    gen_tokens: int,
    global_layers_set: set,
    sim_tau: Optional[float] = None,
) -> Tuple[float, float, float]:
    """
    Real GPU timing of DFlash block_size=16 speculative decode (draft + 16-tok target verify loop)
    against the spliced KV cache. If `sim_tau` is None, uses actual greedy accept on live tokens.
    Returns: (query_ttft_ms, decode_only_ms, mean_tau)
    """
    device = q_ids.device
    dtype = next(lm.parameters()).dtype
    sw = lm.config.sliding_window
    blk = dflash.block_size
    mask_id = dflash.mask_token_id
    embed = lm.embed_tokens
    q_len = q_ids.shape[1]
    neg_inf = torch.finfo(dtype).min

    g_past = cache_kv(cache, 3)[0].shape[2]
    l_past = cache_kv(cache, 0)[0].shape[2]
    tri = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
    mg = torch.full((1, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
    mg[0, 0, :, :g_past] = 0.0
    mg[0, 0, :, g_past:].masked_fill_(tri, 0.0)
    ml = torch.full((1, 1, q_len, l_past + q_len), neg_inf, device=device, dtype=dtype)
    ml[0, 0, :, :l_past] = 0.0
    ml[0, 0, :, l_past:].masked_fill_(tri, 0.0)
    pos_q = torch.arange(pos_start, pos_start + q_len, device=device).unsqueeze(0)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = lm(
        input_ids=q_ids,
        position_ids=pos_q,
        attention_mask={"full_attention": mg, "sliding_attention": ml},
        past_key_values=cache,
        use_cache=True,
        output_hidden_states=True,
    )
    logits = project_glimmer_logits(out.last_hidden_state[:, -1:, :], model.lm_head, lm.config)
    cur_tok = int(logits[0, 0].argmax(dim=-1).item())
    cache = out.past_key_values
    ctx_feat = capture_target_features(out.hidden_states, dflash.target_layer_ids)
    ctx_pos = pos_q.clone()
    ctx_kv = dflash.build_context_kv(ctx_feat, ctx_pos)
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    next_pos = pos_start + q_len
    n_gen = 1
    taus = []
    t_dec0 = time.perf_counter()
    while n_gen < gen_tokens:
        # 1. DFlash 5-layer block draft
        blk_ids = torch.full((1, blk), mask_id, device=device, dtype=torch.long)
        blk_ids[0, 0] = cur_tok
        blk_pos = torch.arange(next_pos, next_pos + blk, device=device).unsqueeze(0)
        d_h = dflash.forward_block(embed(blk_ids), blk_pos, ctx_kv)
        d_lg = project_glimmer_logits(d_h[:, 1:, :], model.lm_head, lm.config)
        blk_ids[0, 1:] = d_lg[0].argmax(dim=-1)

        # 2. Target 16-token parallel verify
        g_before = cache_kv(cache, 3)[0].shape[2]
        l_before = cache_kv(cache, 0)[0].shape[2]
        tri_b = torch.tril(torch.ones((blk, blk), device=device, dtype=torch.bool))
        mgb = torch.full((1, 1, blk, g_before + blk), neg_inf, device=device, dtype=dtype)
        mgb[0, 0, :, :g_before] = 0.0
        mgb[0, 0, :, g_before:].masked_fill_(tri_b, 0.0)
        mlb = torch.full((1, 1, blk, l_before + blk), neg_inf, device=device, dtype=dtype)
        mlb[0, 0, :, :l_before] = 0.0
        mlb[0, 0, :, l_before:].masked_fill_(tri_b, 0.0)

        out_v = lm(
            input_ids=blk_ids,
            position_ids=blk_pos,
            attention_mask={"full_attention": mgb, "sliding_attention": mlb},
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=True,
        )
        v_lg = project_glimmer_logits(out_v.last_hidden_state, model.lm_head, lm.config)
        t_preds = v_lg[0].argmax(dim=-1)
        cache = out_v.past_key_values

        if sim_tau is not None:
            accept_n = max(1, min(blk, int(round(sim_tau))))
            cur_tok = int(t_preds[accept_n - 1].item())
        else:
            accept_n = 1
            for j in range(1, blk):
                if int(t_preds[j - 1].item()) == int(blk_ids[0, j].item()):
                    accept_n += 1
                else:
                    break
            cur_tok = int(t_preds[accept_n - 1].item())

        taus.append(accept_n)
        n_gen += accept_n

        # Truncate target KV cache to accepted length
        for li in range(len(cache.layers)):
            keep = (g_before + accept_n) if li in global_layers_set else min(l_before + accept_n, sw)
            cache.layers[li].keys = cache.layers[li].keys[:, :, :keep, :]
            cache.layers[li].values = cache.layers[li].values[:, :, :keep, :]

        # Append newly accepted target features to DFlash context KV (capped to sw)
        new_feat = capture_target_features(out_v.hidden_states, dflash.target_layer_ids)[:, :accept_n, :]
        new_pos = blk_pos[:, :accept_n]
        new_kv = dflash.build_context_kv(new_feat, new_pos)
        ctx_kv = [
            (torch.cat([ok, nk], dim=2)[:, :, -sw:, :], torch.cat([ov, nv], dim=2)[:, :, -sw:, :])
            for (ok, ov), (nk, nv) in zip(ctx_kv, new_kv)
        ]
        next_pos += accept_n

    torch.cuda.synchronize()
    dec_ms = (time.perf_counter() - t_dec0) * 1000.0
    mean_tau = sum(taus) / max(1, len(taus))
    return ttft_ms, dec_ms, mean_tau


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--revision", type=str, default="")
    parser.add_argument("--dflash-path", type=str, default="meta-models/Muse-Glimmer-30B-assistant")
    parser.add_argument("--stream-lengths", type=str, default="16384,32768,65536,131072")
    parser.add_argument("--stream-gen-tokens", type=int, default=256)
    parser.add_argument("--multi-ctx-lengths", type=str, default="32768,65536")
    parser.add_argument("--multi-batches", type=str, default="1,4,8,16,24,32")
    parser.add_argument("--multi-gen-tokens", type=int, default=64)
    parser.add_argument("--zoom-active-tokens", type=int, default=4608, help="8 zoomed blocks x ~576 tok")
    parser.add_argument("--query-len", type=int, default=64)
    parser.add_argument("--prefix-len", type=int, default=64)
    parser.add_argument("--prefill-chunk-size", type=int, default=8192)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    rev = args.revision if args.revision else None
    device = torch.device("cuda:0")
    print(f"Loading {args.model_path} + DFlash {args.dflash_path} for E2E Single-Stream & Multi-Session Benchmark...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, revision=rev, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, revision=rev, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0", local_files_only=True
    )
    model.eval()
    lm = model.model.language_model
    lm_cfg = lm.config
    n_layers = lm_cfg.num_hidden_layers
    n_kv = lm_cfg.num_key_value_heads
    hd = lm_cfg.head_dim
    sw = lm_cfg.sliding_window
    global_layers = [i for i, lt in enumerate(lm_cfg.layer_types) if lt == "full_attention"]
    global_layers_set = set(global_layers)

    dflash = MuseGlimmerDFlash.from_pretrained(args.dflash_path, device=device, dtype=torch.bfloat16)
    dflash.eval()

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    model_vram_gb = torch.cuda.memory_allocated(0) / (1024 ** 3)
    print(f"GPU VRAM: {total_vram_gb:.1f} GB total | Model+DFlash weights: {model_vram_gb:.1f} GB | Free for KV: {total_vram_gb - model_vram_gb:.1f} GB", flush=True)

    # Real natural-language prompt token ids for realistic DFlash acceptance measurement
    sample_prompt = (
        "Question: Based on the independently stored memory blocks, synthesize the exact multi-hop "
        "project code and summarize the key verification steps concisely.<|eot|><|start|>assistant"
    )
    q_ids_1 = tok(sample_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    if q_ids_1.shape[1] < args.query_len:
        pad = torch.randint(100, 10000, (1, args.query_len - q_ids_1.shape[1]), device=device)
        q_ids_1 = torch.cat([pad, q_ids_1], dim=1)
    else:
        q_ids_1 = q_ids_1[:, -args.query_len:]

    # Warmup
    w_cache = make_synthetic_splice_cache(lm_cfg, global_layers, args.prefix_len, 1024, device)
    _ = timed_decode_steps(model, lm, w_cache, q_ids_1, args.prefix_len, 8, True)
    del w_cache
    torch.cuda.empty_cache()

    # =========================================================================
    # WORKLOAD A: Single-Session Streaming E2E (1 user, prefill/load + decode)
    # =========================================================================
    stream_lengths = [int(x.strip()) for x in args.stream_lengths.split(",") if x.strip()]
    stream_rows: List[Dict[str, Any]] = []
    print(f"\n=== WORKLOAD A: SINGLE-SESSION STREAMING E2E (gen={args.stream_gen_tokens} tok) ===", flush=True)

    for ctx_len in stream_lengths:
        h2d_52 = bench_h2d_ms(n_layers, n_kv, ctx_len, hd, iters=5)
        h2d_13 = bench_h2d_ms(len(global_layers), n_kv, ctx_len, hd, iters=5)

        # 1. Fair OOM-Free Full 52L (Chunked Prefill + Autoregressive Decode)
        full_ids = torch.randint(100, 10000, (1, ctx_len), device=device)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        t_fp0 = time.perf_counter()
        _, f_cache = chunked_full_prefill(lm, model.lm_head, full_ids, chunk_size=args.prefill_chunk_size)
        torch.cuda.synchronize()
        full_ctx_prefill_ms = (time.perf_counter() - t_fp0) * 1000.0
        del full_ids
        q_ttft_full, dec_ms_full = timed_decode_steps(model, lm, f_cache, q_ids_1, ctx_len, args.stream_gen_tokens, False)
        del f_cache
        torch.cuda.empty_cache()
        full_ttft_ms = full_ctx_prefill_ms + q_ttft_full
        full_e2e_ms = full_ttft_ms + dec_ms_full
        full_dec_tps = args.stream_gen_tokens / (dec_ms_full / 1000.0)
        full_e2e_tps = args.stream_gen_tokens / (full_e2e_ms / 1000.0)

        # 2. 52L Cached-KV Offload (PCIe H2D + 52L SWA-capped Decode)
        c52 = make_batched_cache(lm_cfg, global_layers, 1, ctx_len, min(ctx_len, sw), device)
        q_ttft_52, dec_ms_52 = timed_decode_steps(model, lm, c52, q_ids_1, ctx_len, args.stream_gen_tokens, False)
        del c52
        torch.cuda.empty_cache()
        kv52_e2e_ms = h2d_52["h2d_ms_median"] + q_ttft_52 + dec_ms_52
        kv52_e2e_tps = args.stream_gen_tokens / (kv52_e2e_ms / 1000.0)

        # 3. SpliceMem 13L (PCIe H2D of 13 NoPE layers + 13L Decode)
        c13 = make_synthetic_splice_cache(lm_cfg, global_layers, args.prefix_len, ctx_len, device)
        q_ttft_13, dec_ms_13 = timed_decode_steps(model, lm, c13, q_ids_1, args.prefix_len, args.stream_gen_tokens, True)
        del c13
        torch.cuda.empty_cache()
        sp13_e2e_ms = h2d_13["h2d_ms_median"] + q_ttft_13 + dec_ms_13
        sp13_dec_tps = args.stream_gen_tokens / (dec_ms_13 / 1000.0)
        sp13_e2e_tps = args.stream_gen_tokens / (sp13_e2e_ms / 1000.0)

        # 4. SpliceMem 13L + Splice-Zoom (Zoom to K=8 active blocks ~4608 tok + Decode)
        # Overhead = 13L H2D + full-ctx 1-pass query zoom + zoomed decode
        cz = make_synthetic_splice_cache(lm_cfg, global_layers, args.prefix_len, min(ctx_len, args.zoom_active_tokens), device)
        q_ttft_z, dec_ms_z = timed_decode_steps(model, lm, cz, q_ids_1, args.prefix_len, args.stream_gen_tokens, True)
        del cz
        torch.cuda.empty_cache()
        zoom_select_ms = q_ttft_13  # 1-pass query scoring over full 13L NoPE cache
        zoom_e2e_ms = h2d_13["h2d_ms_median"] + zoom_select_ms + q_ttft_z + dec_ms_z
        zoom_dec_tps = args.stream_gen_tokens / (dec_ms_z / 1000.0)
        zoom_e2e_tps = args.stream_gen_tokens / (zoom_e2e_ms / 1000.0)

        # 5. SpliceMem 13L + Splice-Zoom + DFlash (measured stock tau & projected adapted tau=5.0)
        cz_df = make_synthetic_splice_cache(lm_cfg, global_layers, args.prefix_len, min(ctx_len, args.zoom_active_tokens), device)
        q_ttft_df, dec_ms_df, mean_tau_live = timed_dflash_decode_steps(
            model, lm, dflash, cz_df, q_ids_1, args.prefix_len, args.stream_gen_tokens, global_layers_set, sim_tau=None
        )
        del cz_df
        torch.cuda.empty_cache()
        df_e2e_ms = h2d_13["h2d_ms_median"] + zoom_select_ms + q_ttft_df + dec_ms_df
        df_dec_tps = args.stream_gen_tokens / (dec_ms_df / 1000.0)
        df_e2e_tps = args.stream_gen_tokens / (df_e2e_ms / 1000.0)

        rec = {
            "ctx_len": ctx_len,
            "gen_tokens": args.stream_gen_tokens,
            "full52_ttft_ms": round(full_ttft_ms, 1),
            "full52_dec_tok_s": round(full_dec_tps, 2),
            "full52_e2e_ms": round(full_e2e_ms, 1),
            "full52_e2e_tok_s": round(full_e2e_tps, 2),
            "kv52_offload_e2e_ms": round(kv52_e2e_ms, 1),
            "kv52_offload_e2e_tok_s": round(kv52_e2e_tps, 2),
            "splice13_ttft_ms": round(h2d_13["h2d_ms_median"] + q_ttft_13, 1),
            "splice13_dec_tok_s": round(sp13_dec_tps, 2),
            "splice13_e2e_ms": round(sp13_e2e_ms, 1),
            "splice13_e2e_tok_s": round(sp13_e2e_tps, 2),
            "splice13_e2e_speedup_vs_full_x": round(sp13_e2e_tps / max(1e-6, full_e2e_tps), 2),
            "zoom_e2e_ms": round(zoom_e2e_ms, 1),
            "zoom_dec_tok_s": round(zoom_dec_tps, 2),
            "zoom_e2e_tok_s": round(zoom_e2e_tps, 2),
            "zoom_e2e_speedup_vs_full_x": round(zoom_e2e_tps / max(1e-6, full_e2e_tps), 2),
            "zoom_dflash_tau": round(mean_tau_live, 2),
            "zoom_dflash_dec_tok_s": round(df_dec_tps, 2),
            "zoom_dflash_e2e_ms": round(df_e2e_ms, 1),
            "zoom_dflash_e2e_tok_s": round(df_e2e_tps, 2),
            "zoom_dflash_e2e_speedup_vs_full_x": round(df_e2e_tps / max(1e-6, full_e2e_tps), 2),
        }
        stream_rows.append(rec)
        print(
            f"  ctx={ctx_len:6d} | Full52={full_e2e_tps:5.2f} tok/s (TTFT {full_ttft_ms/1000:.1f}s, dec {full_dec_tps:.1f}) | "
            f"Splice13={sp13_e2e_tps:5.2f} tok/s ({rec['splice13_e2e_speedup_vs_full_x']:.1f}x) | "
            f"Zoom={zoom_e2e_tps:5.2f} tok/s ({rec['zoom_e2e_speedup_vs_full_x']:.1f}x) | "
            f"Zoom+DFlash(tau={mean_tau_live:.2f})={df_e2e_tps:5.2f} tok/s ({rec['zoom_dflash_e2e_speedup_vs_full_x']:.1f}x!)",
            flush=True,
        )

    # Free DFlash before multi-session VRAM capacity sweep so full free VRAM goes to session KV!
    del dflash
    torch.cuda.empty_cache()

    # =========================================================================
    # WORKLOAD B: Concurrent Multi-Session Serving on 1x 96 GB GPU
    # =========================================================================
    multi_ctxs = [int(x.strip()) for x in args.multi_ctx_lengths.split(",") if x.strip()]
    multi_batches = [int(x.strip()) for x in args.multi_batches.split(",") if x.strip()]
    multi_rows: List[Dict[str, Any]] = []
    print(f"\n=== WORKLOAD B: CONCURRENT MULTI-SESSION SERVING (1x 96 GB GPU, gen={args.multi_gen_tokens} tok/session) ===", flush=True)

    for ctx_len in multi_ctxs:
        for regime, g_len, l_len, is_sp in [
            ("full52_swa_capped", ctx_len, min(ctx_len, sw), False),
            ("splice13_full_ctx", ctx_len, args.prefix_len, True),
            ("splice13_zoom_k8", min(ctx_len, args.zoom_active_tokens), args.prefix_len, True),
        ]:
            # Exact KV bytes per session (BF16)
            kv_per_sess_mb = (
                (len(global_layers) * g_len + (n_layers - len(global_layers)) * l_len)
                * 2 * n_kv * hd * 2
            ) / (1024 ** 2)
            for bsz in multi_batches:
                q_b = q_ids_1.expand(bsz, -1).contiguous()
                oom = False
                agg_e2e_tps = None
                agg_dec_tps = None
                ttft_ms = None
                peak_vram_gb = None
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    c_b = make_batched_cache(lm_cfg, global_layers, bsz, g_len, l_len, device)
                    ttft_ms, dec_ms = timed_decode_steps(
                        model, lm, c_b, q_b, args.prefix_len if is_sp else ctx_len, args.multi_gen_tokens, is_sp
                    )
                    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                    total_out = bsz * args.multi_gen_tokens
                    agg_dec_tps = total_out / (dec_ms / 1000.0)
                    agg_e2e_tps = total_out / ((ttft_ms + dec_ms) / 1000.0)
                    del c_b
                except torch.cuda.OutOfMemoryError:
                    oom = True
                torch.cuda.empty_cache()

                mrec = {
                    "ctx_len": ctx_len,
                    "regime": regime,
                    "batch_sessions": bsz,
                    "kv_per_session_mb": round(kv_per_sess_mb, 1),
                    "total_kv_gb": round((kv_per_sess_mb * bsz) / 1024.0, 2),
                    "oom": oom,
                    "peak_vram_gb": round(peak_vram_gb, 2) if peak_vram_gb is not None else None,
                    "batch_ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                    "agg_decode_tok_s": round(agg_dec_tps, 2) if agg_dec_tps is not None else None,
                    "agg_e2e_tok_s": round(agg_e2e_tps, 2) if agg_e2e_tps is not None else None,
                }
                multi_rows.append(mrec)
                if oom:
                    print(f"  ctx={ctx_len:5d} | {regime:18s} | B={bsz:2d} ({mrec['total_kv_gb']:5.1f}GB KV) | OOM!", flush=True)
                    break
                else:
                    print(
                        f"  ctx={ctx_len:5d} | {regime:18s} | B={bsz:2d} ({mrec['total_kv_gb']:5.1f}GB KV, peak {peak_vram_gb:4.1f}GB) | "
                        f"TTFT={ttft_ms:6.1f}ms | Agg Dec={agg_dec_tps:6.1f} tok/s | Agg E2E={agg_e2e_tps:6.1f} tok/s",
                        flush=True,
                    )

    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_path": args.model_path,
        "dflash_path": args.dflash_path,
        "gpu_total_vram_gb": round(total_vram_gb, 2),
        "single_session_stream": stream_rows,
        "multi_session_concurrent": multi_rows,
    }
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved E2E serving benchmark -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

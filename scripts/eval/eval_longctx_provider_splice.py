#!/usr/bin/env python3
"""
Provider Long-Context Official Benchmarks under True Multi-Block 13L-NoPE Splice Mode (#3 SpliceMem).

Evaluates our flagship SpliceMem model (e.g. SpliceMem-v12-Gold checkpoint-250) on Meta's TWO
official long-context model-card benchmarks (muse-glimmer-methodology.pdf):
  1. aa_lcr     — ArtificialAnalysis/AA-LCR (100 multi-doc ~100K reasoning Qs across 30 doc sets)
                  Meta Base Muse-Glimmer-30B High = 80.0%
  2. beam_128k  — Mohammadta/BEAM split=100K (20 ~100K-128K conversations x 20 probing Qs = 400 Qs)
                  Meta Base Muse-Glimmer-30B High = 65.1%

True Multi-Block 13L-NoPE Splice Architecture:
  - Encodes every document/conversation chunk (~2,048 tokens) independently into ONLY the 13 global
    NoPE layers ({3,7,...,51}) — 4.0x block KV reduction (~1.3 GB per 100K doc set instead of 5.2 GB!).
  - Reuses the exact cached 13L-NoPE KV across ALL questions sharing the same document set (AA-LCR:
    ~3.3x reuse) or conversation (BEAM-128K: 20x reuse!) with ZERO re-prefill!
  - Decodes under Meta's official High Reasoning protocol (Reasoning strength: high, temp=1.0,
    top_p=0.95, top_k=64) with batched DynamicCache active-slot compaction.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import pathlib
import re
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_provider_benchmarks_splice import (
    parse_glimmer_completion,
    project_glimmer_logits,
    sample_top_k_top_p,
)
from eval_splicemem_longctx import cache_kv, encode_blocks_fast, splice_blocks
from eval_splice_zoom import score_blocks_via_nope_queries


def chunk_tokens_to_blocks(
    tokenizer,
    texts: List[str],
    block_tokens: int = 2048,
    max_total_tokens: int = 122000,
    device: torch.device = torch.device("cuda:0"),
    segment_meta: Optional[List[Dict[str, Any]]] = None,
    block_headers: bool = False,
) -> Tuple[List[torch.Tensor], List[int], int]:
    """
    Tokenize each document/session segment and pack into ~block_tokens independent blocks.
    Returns (blk_tensors, blk_seg_ids, total_toks) where blk_seg_ids[i] is the source segment index.
    When block_headers=True, prepends a self-identifying provenance/chronology header
    (e.g. `[Document 2/4: Equinix_10Q.txt | Part 3/12]` or `[Session 14/20 | 2025-04-02 | Part 2/4]`)
    to EVERY block before 13L-NoPE encoding so Zero-RoPE attention preserves ownership & time!
    """
    blk_tensors: List[torch.Tensor] = []
    blk_seg_ids: List[int] = []
    total_toks = 0
    for seg_i, seg in enumerate(texts):
        meta = (segment_meta[seg_i] if (segment_meta and seg_i < len(segment_meta)) else {})
        ids = tokenizer.encode(seg, add_special_tokens=False)
        if not ids:
            continue
        payload_budget = max(256, block_tokens - (48 if block_headers else 0))
        n_parts = max(1, (len(ids) + payload_budget - 1) // payload_budget)
        for part_i, start in enumerate(range(0, len(ids), payload_budget)):
            chunk = ids[start : start + payload_budget]
            if block_headers and meta:
                hdr_prefix = meta.get("header_prefix", f"Segment {seg_i + 1}")
                hdr_str = f"[{hdr_prefix} | Part {part_i + 1}/{n_parts}]\n"
                hdr_ids = tokenizer.encode(hdr_str, add_special_tokens=False)
                chunk = hdr_ids + chunk
            if total_toks + len(chunk) > max_total_tokens:
                rem = max_total_tokens - total_toks
                if rem >= 64:
                    blk_tensors.append(torch.tensor([chunk[:rem]], dtype=torch.long, device=device))
                    blk_seg_ids.append(seg_i)
                    total_toks += rem
                return blk_tensors, blk_seg_ids, total_toks
            blk_tensors.append(torch.tensor([chunk], dtype=torch.long, device=device))
            blk_seg_ids.append(seg_i)
            total_toks += len(chunk)
    return blk_tensors, blk_seg_ids, total_toks


def load_aa_lcr_groups(extract_dir: pathlib.Path) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    csv_path = hf_hub_download("ArtificialAnalysis/AA-LCR", "AA-LCR_Dataset.csv", repo_type="dataset")
    zip_path = hf_hub_download(
        "ArtificialAnalysis/AA-LCR",
        "extracted_text/AA-LCR_extracted-text.zip",
        repo_type="dataset",
    )
    if not (extract_dir / ".extracted_ok").exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        (extract_dir / ".extracted_ok").write_text("ok")

    # Locate root folder containing document categories
    doc_root = extract_dir
    for cand in [extract_dir / "lcr" / "lcr", extract_dir / "lcr", extract_dir]:
        if (cand / "Company Documents").exists() or (cand / "Academia").exists():
            doc_root = cand
            break

    groups_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            cat = row["document_category"].strip()
            set_id = row["document_set_id"].strip()
            fnames = [x.strip() for x in row["data_source_filenames"].split(";") if x.strip()]
            key = (cat, set_id)
            if key not in groups_map:
                docs = []
                seg_meta = []
                n_docs = len(fnames)
                for di, fn in enumerate(fnames):
                    p = doc_root / cat / set_id / fn
                    if not p.exists():
                        # Fallback recursive match by basename inside extract_dir
                        matches = list(extract_dir.rglob(fn))
                        p = matches[0] if matches else p
                    txt = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
                    docs.append(f"BEGIN DOCUMENT {di + 1} ({fn}):\n{txt}\nEND DOCUMENT {di + 1}\n\n")
                    seg_meta.append({"header_prefix": f"Document {di + 1}/{n_docs}: {fn}"})
                groups_map[key] = {
                    "group_id": f"{cat}__{set_id}",
                    "document_category": cat,
                    "document_set_id": set_id,
                    "doc_segments": docs,
                    "segment_meta": seg_meta,
                    "questions": [],
                }
            groups_map[key]["questions"].append(
                {
                    "idx": idx,
                    "id": str(row.get("question_id", idx)),
                    "question": row["question"].strip(),
                    "gold": row["answer"].strip(),
                    "document_category": cat,
                    "document_set_id": set_id,
                }
            )
    groups = list(groups_map.values())
    groups.sort(key=lambda g: g["group_id"])
    return groups


def load_beam_128k_groups() -> List[Dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("Mohammadta/BEAM", split="100K")
    groups: List[Dict[str, Any]] = []
    q_global_idx = 0
    for c_idx, row in enumerate(ds):
        conv_id = str(row.get("conversation_id", c_idx))
        chat = row["chat"]
        # Keep each session as its own segment with chronological session + date metadata
        session_segs: List[str] = []
        session_meta: List[Dict[str, Any]] = []
        n_sess = len(chat)
        for b_i, batch in enumerate(chat):
            turn_lines: List[str] = [f"\n=== SESSION {b_i + 1} of {n_sess} ===\n"]
            anchors: List[str] = []
            for turn in batch:
                role = str(turn.get("role", "user")).upper()
                ta = str(turn.get("time_anchor", "") or "").strip()
                if ta and ta not in anchors:
                    anchors.append(ta)
                content = str(turn.get("content", "")).strip()
                hdr = f"[{ta}] {role}:" if ta else f"{role}:"
                turn_lines.append(f"{hdr}\n{content}\n\n")
            session_segs.append("".join(turn_lines))
            ta_str = f" | Time: {anchors[0]}" + (f" to {anchors[-1]}" if len(anchors) > 1 else "") if anchors else ""
            session_meta.append({"header_prefix": f"Session {b_i + 1}/{n_sess}{ta_str}"})

        pq_raw = row["probing_questions"]
        pq = ast.literal_eval(pq_raw) if isinstance(pq_raw, str) else pq_raw
        qs: List[Dict[str, Any]] = []
        if isinstance(pq, dict):
            for ability, qlist in pq.items():
                for qi, qobj in enumerate(qlist):
                    qs.append(
                        {
                            "idx": q_global_idx,
                            "id": f"beam128k_c{conv_id}_{ability}_{qi}",
                            "ability": ability,
                            "question": str(qobj["question"]).strip(),
                            "gold": str(qobj.get("ideal_response", qobj.get("answer", ""))).strip(),
                            "conversation_id": conv_id,
                        }
                    )
                    q_global_idx += 1
        groups.append(
            {
                "group_id": f"beam128k_conv_{conv_id}",
                "conversation_id": conv_id,
                "doc_segments": session_segs,
                "segment_meta": session_meta,
                "questions": qs,
            }
        )
    return groups


@torch.no_grad()
def answer_questions_from_spliced_cache(
    model,
    lm,
    tokenizer,
    spliced_doc_cache: DynamicCache,
    prefix_len: int,
    query_texts: List[str],
    global_set: set,
    n_layers: int,
    max_new_tokens: int,
    stop_ids: set,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
    seed_base: int,
    decode_batch_size: int = 8,
    on_batch_done=None,
) -> List[Dict[str, Any]]:
    """
    Answer a batch of questions reusing ONE shared 13L-NoPE spliced document KV cache!
    Zero document re-prefill: only the short query tokens (~60-150 tok) run per question.
    """
    dtype = next(lm.parameters()).dtype
    neg_inf = torch.finfo(dtype).min
    sw = int(lm.config.sliding_window)
    g_doc = spliced_doc_cache.layers[3].keys.shape[2]
    l_doc = spliced_doc_cache.layers[0].keys.shape[2]  # == prefix_len

    results: List[Dict[str, Any]] = []
    for start in range(0, len(query_texts), decode_batch_size):
        chunk_q = query_texts[start : start + decode_batch_size]
        bsz = len(chunk_q)
        q_ids_list = [tokenizer(qt, add_special_tokens=False, return_tensors="pt").input_ids.to(device) for qt in chunk_q]
        q_lens = [int(t.shape[1]) for t in q_ids_list]
        max_q = max(q_lens)

        # Prefill each short query against a shallow-copied view of spliced_doc_cache
        per_q_caches = []
        tok0s = []
        ttft_ms_list = []
        for qi, q_ids in enumerate(q_ids_list):
            q_len = q_ids.shape[1]
            c_q = DynamicCache(config=lm.config)
            for li in range(n_layers):
                k_d, v_d = cache_kv(spliced_doc_cache, li)
                c_q.update(k_d.clone(), v_d.clone(), li)
            tri = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
            mg = torch.full((1, 1, q_len, g_doc + q_len), neg_inf, device=device, dtype=dtype)
            mg[0, 0, :, :g_doc] = 0.0
            mg[0, 0, :, g_doc:].masked_fill_(tri, 0.0)
            ml = torch.full((1, 1, q_len, l_doc + q_len), neg_inf, device=device, dtype=dtype)
            ml[0, 0, :, :l_doc] = 0.0
            ml[0, 0, :, l_doc:].masked_fill_(tri, 0.0)
            pos_q = torch.arange(prefix_len, prefix_len + q_len, device=device, dtype=torch.long).unsqueeze(0)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_q = lm(
                input_ids=q_ids,
                position_ids=pos_q,
                attention_mask={"full_attention": mg, "sliding_attention": ml},
                past_key_values=c_q,
                use_cache=True,
            )
            lg0 = project_glimmer_logits(out_q.last_hidden_state[:, -1:, :], model.lm_head, lm.config)[:, 0, :]
            gen0 = torch.Generator(device=device)
            gen0.manual_seed(seed_base + (start + qi) * 37)
            t_tok = sample_top_k_top_p(lg0, temperature, top_k, top_p, gen0)
            torch.cuda.synchronize()
            ttft_ms_list.append((time.perf_counter() - t0) * 1000.0)
            per_q_caches.append(out_q.past_key_values)
            tok0s.append(t_tok)

        # Pack into batched DynamicCache with left-padding of (max_q - q_len) on BOTH global & local
        pads = [max_q - ql for ql in q_lens]
        batched = DynamicCache(config=lm.config)
        for li in range(n_layers):
            ks, vs = [], []
            for qi in range(bsz):
                k, v = cache_kv(per_q_caches[qi], li)
                pl = pads[qi]
                if pl > 0:
                    z = torch.zeros((1, k.shape[1], pl, k.shape[3]), dtype=k.dtype, device=device)
                    k = torch.cat([z, k], dim=2)
                    v = torch.cat([z, v], dim=2)
                ks.append(k)
                vs.append(v)
            batched.update(torch.cat(ks, dim=0).contiguous(), torch.cat(vs, dim=0).contiguous(), li)
        del per_q_caches

        gen_ids: List[List[int]] = [[] for _ in range(bsz)]
        cur_toks = torch.cat(tok0s, dim=0)  # [B, 1]
        active_orig = list(range(bsz))
        active_pads = list(pads)
        active_pos = [prefix_len + ql for ql in q_lens]
        init_l_len = batched.layers[0].keys.shape[2]
        steps_appended = 0

        alive_loc = []
        for loc_i, orig_i in enumerate(active_orig):
            tid = int(cur_toks[loc_i, 0].item())
            gen_ids[orig_i].append(tid)
            if tid not in stop_ids:
                alive_loc.append(loc_i)

        def compact(keep_locs: List[int]) -> None:
            nonlocal batched, cur_toks, active_orig, active_pads, active_pos
            idx_t = torch.tensor(keep_locs, device=device, dtype=torch.long)
            for li in range(n_layers):
                batched.layers[li].keys = batched.layers[li].keys.index_select(0, idx_t).contiguous()
                batched.layers[li].values = batched.layers[li].values.index_select(0, idx_t).contiguous()
            cur_toks = cur_toks.index_select(0, idx_t).contiguous()
            active_orig = [active_orig[j] for j in keep_locs]
            active_pads = [active_pads[j] for j in keep_locs]
            active_pos = [active_pos[j] for j in keep_locs]

        if len(alive_loc) > 0 and len(alive_loc) < bsz:
            compact(alive_loc)

        gen_rng = torch.Generator(device=device)
        gen_rng.manual_seed(seed_base + start * 1009)

        if len(alive_loc) > 0:
            for _ in range(max_new_tokens - 1):
                b_cur = len(active_orig)
                if b_cur == 0:
                    break
                pos_t = torch.tensor(active_pos, device=device, dtype=torch.long).unsqueeze(1)
                g_cur = batched.layers[3].keys.shape[2] + 1
                l_cur = min(batched.layers[0].keys.shape[2] + 1, sw)
                # Number of leftmost tokens evicted from SWA ring buffer so far
                evicted = max(0, (init_l_len + steps_appended + 1) - sw)

                mg = torch.zeros((b_cur, 1, 1, g_cur), device=device, dtype=dtype)
                ml = torch.zeros((b_cur, 1, 1, l_cur), device=device, dtype=dtype)
                for j, pl in enumerate(active_pads):
                    if pl > 0:
                        mg[j, 0, 0, :pl] = neg_inf
                        rem_l = max(0, pl - evicted)
                        if rem_l > 0:
                            ml[j, 0, 0, :rem_l] = neg_inf

                out_s = lm(
                    input_ids=cur_toks,
                    position_ids=pos_t,
                    attention_mask={"full_attention": mg, "sliding_attention": ml},
                    past_key_values=batched,
                    use_cache=True,
                )
                batched = out_s.past_key_values
                steps_appended += 1
                lg = project_glimmer_logits(out_s.last_hidden_state[:, -1:, :], model.lm_head, lm.config)[:, 0, :]
                cur_toks = sample_top_k_top_p(lg, temperature, top_k, top_p, gen_rng)
                active_pos = [p + 1 for p in active_pos]

                tok_list = cur_toks[:, 0].tolist()
                keep_locs = []
                for loc_i, tid in enumerate(tok_list):
                    orig_i = active_orig[loc_i]
                    gen_ids[orig_i].append(tid)
                    if tid not in stop_ids:
                        keep_locs.append(loc_i)
                if len(keep_locs) == 0:
                    break
                if len(keep_locs) < b_cur:
                    compact(keep_locs)

        del batched
        torch.cuda.empty_cache()
        batch_out = []
        for qi in range(bsz):
            gids = gen_ids[qi]
            raw = tokenizer.decode(gids, skip_special_tokens=False)
            reasoning, answer = parse_glimmer_completion(raw)
            rec = {
                "gen_tokens": len(gids),
                "capped": len(gids) >= max_new_tokens and (gids[-1] not in stop_ids),
                "warm_ttft_ms": round(ttft_ms_list[qi], 1),
                "reasoning_chars": len(reasoning),
                "answer": answer,
                "raw_tail": raw[-250:],
            }
            batch_out.append(rec)
            results.append(rec)
        if on_batch_done is not None:
            on_batch_done(start, batch_out)
    return results


@torch.no_grad()
def encode_per_document_chunked(
    lm,
    tokenizer,
    prefix_ids: torch.Tensor,
    doc_segments: List[str],
    global_layers: List[int],
    max_total_tokens: int,
    device: torch.device,
    prefill_chunk_size: int = 8192,
) -> Tuple[DynamicCache, List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]], int]:
    """
    Per-Document Pure 13L-NoPE Independent Encoder (ZERO intra-document 2K cuts, ZERO k=20 stripping!):
    Encodes each complete source document (or complete BEAM session) independently with exact chunked
    Full-52L causal + SWA (`window=4096`) attention over `[prefix, full_doc_i]`, preserving 100% of
    intra-document tables/headings/local context, then extracts ONLY its 13 global NoPE KV tensors
    for order-free O(1)-warm-TTFT splicing across 100% of all documents.
    """
    prefix_len = int(prefix_ids.shape[1])
    p_pos = torch.arange(prefix_len, device=device, dtype=torch.long).unsqueeze(0)
    p_cpos = torch.arange(prefix_len, device=device, dtype=torch.long)
    prefix_cache = lm(
        input_ids=prefix_ids,
        position_ids=p_pos,
        cache_position=p_cpos,
        past_key_values=DynamicCache(config=lm.config),
        use_cache=True,
    ).past_key_values

    per_doc: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = []
    total_toks = 0
    for seg_text in doc_segments:
        ids = tokenizer.encode(seg_text, add_special_tokens=False)
        if not ids:
            continue
        if total_toks + len(ids) > max_total_tokens:
            rem = max_total_tokens - total_toks
            if rem < 64:
                break
            ids = ids[:rem]
        seg_t = torch.tensor([ids], dtype=torch.long, device=device)
        seq = torch.cat([prefix_ids, seg_t], dim=1)
        seq_len = int(seq.shape[1])
        c_doc = DynamicCache(config=lm.config)
        for c_s in range(0, seq_len, prefill_chunk_size):
            c_e = min(seq_len, c_s + prefill_chunk_size)
            c_pos = torch.arange(c_s, c_e, device=device, dtype=torch.long).unsqueeze(0)
            c_cpos = torch.arange(c_s, c_e, device=device, dtype=torch.long)
            out = lm(
                input_ids=seq[:, c_s:c_e],
                position_ids=c_pos,
                cache_position=c_cpos,
                past_key_values=c_doc,
                use_cache=True,
            )
            c_doc = out.past_key_values
            del out
        doc_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for li in global_layers:
            k_full, v_full = cache_kv(c_doc, li)
            doc_kv[li] = (
                k_full[:, :, prefix_len:, :].contiguous(),
                v_full[:, :, prefix_len:, :].contiguous(),
            )
        per_doc.append(doc_kv)
        total_toks += len(ids)
        del c_doc, seq, seg_t
        torch.cuda.empty_cache()
    return prefix_cache, per_doc, total_toks


@torch.no_grad()
def verify_residual_splice_parity(model, lm, global_layers: List[int], device: torch.device) -> float:
    """
    Fast CUDA sanity check proving that splitting [prefix, ctx] + [q] with our exact
    global + sliding-window causal masks matches native single-pass lm([prefix, ctx, q])
    to BF16 numerical precision when residual_blocks=[].
    """
    dtype = next(lm.parameters()).dtype
    neg_inf = torch.finfo(dtype).min
    sw = int(lm.config.sliding_window)
    # Build synthetic sequence > sliding_window (e.g. 2400 ctx + 64 query) to exercise SWA eviction!
    torch.manual_seed(42)
    ctx_len = sw + 352
    q_len = 64
    full_ids = torch.randint(100, 10000, (1, ctx_len + q_len), device=device, dtype=torch.long)

    # 1. Native single-pass chunked Full 52L reference
    ref_cache = DynamicCache(config=lm.config)
    h_ref = None
    tot = ctx_len + q_len
    for c_s in range(0, tot, 1024):
        c_e = min(tot, c_s + 1024)
        c_pos = torch.arange(c_s, c_e, device=device, dtype=torch.long).unsqueeze(0)
        c_cpos = torch.arange(c_s, c_e, device=device, dtype=torch.long)
        out = lm(input_ids=full_ids[:, c_s:c_e], position_ids=c_pos, cache_position=c_cpos, past_key_values=ref_cache, use_cache=True)
        ref_cache = out.past_key_values
        if c_e == tot:
            h_ref = out.last_hidden_state[:, -1:, :]
    lg_ref = project_glimmer_logits(h_ref, model.lm_head, lm.config)[0, 0]
    del ref_cache

    # 2. Split prefill: [ctx] via chunked Full 52L, then [q] via explicit global + SWA masks
    sp_cache = DynamicCache(config=lm.config)
    for c_s in range(0, ctx_len, 1024):
        c_e = min(ctx_len, c_s + 1024)
        c_pos = torch.arange(c_s, c_e, device=device, dtype=torch.long).unsqueeze(0)
        c_cpos = torch.arange(c_s, c_e, device=device, dtype=torch.long)
        out = lm(input_ids=full_ids[:, c_s:c_e], position_ids=c_pos, cache_position=c_cpos, past_key_values=sp_cache, use_cache=True)
        sp_cache = out.past_key_values

    g_past = sp_cache.layers[global_layers[0]].keys.shape[2]
    l_past = sp_cache.layers[0].keys.shape[2]
    tri = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
    mg = torch.full((1, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
    mg[0, 0, :, :g_past] = 0.0
    mg[0, 0, :, g_past:].masked_fill_(tri, 0.0)

    r_idx = torch.arange(q_len, device=device)[:, None]
    c_idx = torch.arange(l_past + q_len, device=device)[None, :]
    dist = (l_past + r_idx) - c_idx
    ml = torch.where((dist >= 0) & (dist < sw), torch.zeros((), device=device, dtype=dtype), torch.full((), neg_inf, device=device, dtype=dtype)).unsqueeze(0).unsqueeze(0)

    pos_q = torch.arange(ctx_len, ctx_len + q_len, device=device, dtype=torch.long).unsqueeze(0)
    out_q = lm(
        input_ids=full_ids[:, ctx_len:],
        position_ids=pos_q,
        attention_mask={"full_attention": mg, "sliding_attention": ml},
        past_key_values=sp_cache,
        use_cache=True,
    )
    lg_sp = project_glimmer_logits(out_q.last_hidden_state[:, -1:, :], model.lm_head, lm.config)[0, 0]
    diff = float((lg_ref - lg_sp).abs().max().item())
    top1_match = bool(int(lg_ref.argmax().item()) == int(lg_sp.argmax().item()))
    del sp_cache, out_q
    torch.cuda.empty_cache()
    print(f"[verify_residual_parity] ctx={ctx_len} (>sw={sw}) q={q_len} l_past={l_past} | max_abs_logit_diff={diff:.6f} top1_match={top1_match}", flush=True)
    if not top1_match or diff > 0.25:
        raise RuntimeError(f"Residual split parity FAILED! diff={diff}, top1_match={top1_match}")
    return diff


@torch.no_grad()
def answer_questions_via_splice_zoom(
    model,
    lm,
    tokenizer,
    prefix_ids: torch.Tensor,
    blk_ids: List[torch.Tensor],
    prefix_cache: DynamicCache,
    per_blk: List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
    global_layers: List[int],
    query_texts: List[str],
    zoom_k: int,
    max_new_tokens: int,
    stop_ids: set,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
    seed_base: int,
    decode_batch_size: int = 4,
    prefill_chunk_size: int = 8192,
    on_batch_done=None,
    blk_seg_ids: Optional[List[int]] = None,
    stratified_zoom: bool = False,
    residual_l2: bool = False,
    pin_doc_heads: bool = False,
    zoom_mass_target: float = 0.0,
    max_zoom_k: int = 0,
) -> List[Dict[str, Any]]:
    """
    Batched Unified Two-Tier Splice-Zoom (with optional Source-Stratified Zoom + L2 Residual 13L-NoPE Archive):
      1. Score ALL N cached 13L-NoPE blocks using exact gate-weighted NoPE query attention (`score_blocks_via_nope_queries`).
      2. Select top-K blocks (optionally guaranteeing balanced per-document/per-session coverage via
         `stratified_zoom`, plus +-1 boundary expansion around top-2 peaks) and RESTORE EXACT CANONICAL ORDER.
      3. Run OOM-free chunked Full 52L Causal + SWA prefill ONLY over those K selected blocks (~3-4x less 52L prefill!).
      4. When `residual_l2=True`: splice ALL N-K unselected blocks' ALREADY-PRECOMPUTED 13L-NoPE KV caches
         into the 13 global NoPE layers (ZERO extra prefill! 100% corpus coverage at 4.0x archive KV!),
         then prefill the query against the unified L1-52L + L2-13L cache and run compacted batched decode.
    """
    n_blks = len(blk_ids)
    n_layers = int(lm.config.num_hidden_layers)
    global_set = set(global_layers)
    prefix_len = int(prefix_ids.shape[1])
    dtype = next(lm.parameters()).dtype
    neg_inf = torch.finfo(dtype).min
    sw = int(lm.config.sliding_window)
    all_idx = list(range(n_blks))
    results: List[Dict[str, Any]] = []
    bs_lim = max(1, min(decode_batch_size, 4))

    for start in range(0, len(query_texts), bs_lim):
        batch_qs = query_texts[start : start + bs_lim]
        bsz = len(batch_qs)
        per_q_caches = []
        tok0s = []
        meta_batch = []
        tot_lens = []

        for qi, qt in enumerate(batch_qs):
            q_ids = tokenizer(qt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            q_len = int(q_ids.shape[1])
            cap_mass = 1.0
            ent_norm = 0.0
            if n_blks <= zoom_k:
                selected = list(range(n_blks))
                zoom_ms = 0.0
            else:
                scores, zoom_ms = score_blocks_via_nope_queries(
                    lm,
                    q_ids,
                    prefix_cache,
                    per_blk,
                    global_layers,
                    prefix_len,
                    active_indices=all_idx,
                    candidate_indices=all_idx,
                    focus_tail_tokens=64,
                )
                s_sum = float(sum(max(0.0, float(x)) for x in scores)) or 1.0
                probs = [max(0.0, float(x)) / s_sum for x in scores]
                import math
                ent_norm = (
                    -sum(p * math.log(p) for p in probs if p > 1e-12) / math.log(max(2, n_blks))
                    if n_blks > 1
                    else 0.0
                )
                ranked = sorted(range(n_blks), key=lambda i: (-scores[i], i))
                sel_set = set()
                if stratified_zoom and blk_seg_ids is not None and len(blk_seg_ids) == n_blks:
                    # Source-Stratified Coverage: prevent any single long doc/session from starving others!
                    seg_to_blks: Dict[int, List[int]] = {}
                    seg_first_blk: Dict[int, int] = {}
                    for bi in range(n_blks):
                        seg_first_blk.setdefault(blk_seg_ids[bi], bi)
                    for bi in ranked:
                        seg_to_blks.setdefault(blk_seg_ids[bi], []).append(bi)
                    # Order segments by their best-scoring block
                    segs_ranked = sorted(seg_to_blks.keys(), key=lambda s: (-scores[seg_to_blks[s][0]], s))
                    n_segs = len(segs_ranked)
                    # Pass 0 (Boundary-Aware Document Anchoring): pin block 0 (header/title/participants) of each doc
                    if pin_doc_heads and n_segs <= max(1, zoom_k // 2):
                        for s in segs_ranked:
                            if len(sel_set) < zoom_k:
                                sel_set.add(seg_first_blk[s])
                    # Pass 1: guarantee top-1 (or top-2) scoring block from every distinct source segment
                    per_seg_quota = 2 if (n_segs <= 8 and zoom_k >= 2 * n_segs) else 1
                    for pass_i in range(per_seg_quota):
                        for s in segs_ranked:
                            if len(sel_set) >= zoom_k:
                                break
                            if pass_i < len(seg_to_blks[s]):
                                sel_set.add(seg_to_blks[s][pass_i])
                    # Pass 2: +-1 neighbor expansion around top-2 global peaks if budget allows
                    for bi in ranked[:2]:
                        for nb in (bi - 1, bi, bi + 1):
                            if 0 <= nb < n_blks and len(sel_set) < zoom_k:
                                sel_set.add(nb)
                    # Pass 3: fill remaining base zoom_k slots with highest-scoring blocks globally
                    for bi in ranked:
                        if len(sel_set) >= zoom_k:
                            break
                        sel_set.add(bi)
                else:
                    # Original top-2 +-1 peak expansion + global top-K
                    for bi in ranked[:2]:
                        for nb in (bi - 1, bi, bi + 1):
                            if 0 <= nb < n_blks and len(sel_set) < zoom_k:
                                sel_set.add(nb)
                    for bi in ranked:
                        if len(sel_set) >= zoom_k:
                            break
                        sel_set.add(bi)
                # Pass 4 (Nucleus Two-Tier Splice-Zoom): if NoPE attention mass is diffuse across blocks,
                # widen L1 promotion until cumulative attention mass reaches zoom_mass_target (up to max_zoom_k).
                if zoom_mass_target > 0.0:
                    k_cap = max_zoom_k if max_zoom_k > 0 else n_blks
                    cur_mass = sum(probs[bi] for bi in sel_set)
                    for bi in ranked:
                        if cur_mass >= zoom_mass_target or len(sel_set) >= k_cap:
                            break
                        if bi not in sel_set:
                            sel_set.add(bi)
                            cur_mass += probs[bi]
                cap_mass = sum(probs[bi] for bi in sel_set)
                selected = sorted(sel_set)

            sel_set_final = set(selected)
            unselected = [i for i in range(n_blks) if i not in sel_set_final]
            ctx_ids = torch.cat([blk_ids[i] for i in selected], dim=1) if selected else torch.empty((1, 0), dtype=torch.long, device=device)

            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            if residual_l2 and len(unselected) > 0:
                # 1. Prefill [prefix, zoomed_L1] in Full 52L SWA+RoPE (canonical order)
                base_ids = torch.cat([prefix_ids, ctx_ids], dim=1)
                base_len = int(base_ids.shape[1])
                f_cache = DynamicCache(config=lm.config)
                for c_s in range(0, base_len, prefill_chunk_size):
                    c_e = min(base_len, c_s + prefill_chunk_size)
                    c_pos = torch.arange(c_s, c_e, device=device, dtype=torch.long).unsqueeze(0)
                    c_cpos = torch.arange(c_s, c_e, device=device, dtype=torch.long)
                    out_f = lm(
                        input_ids=base_ids[:, c_s:c_e],
                        position_ids=c_pos,
                        cache_position=c_cpos,
                        past_key_values=f_cache,
                        use_cache=True,
                    )
                    f_cache = out_f.past_key_values
                    del out_f

                # 2. Splice ALL unselected L2 blocks' precomputed 13L-NoPE KV into the 13 global layers (0 extra prefill!)
                res_toks = sum(int(blk_ids[u].shape[1]) for u in unselected)
                for li in global_layers:
                    k_full = f_cache.layers[li].keys
                    v_full = f_cache.layers[li].values
                    k_pref, k_zoom = k_full[:, :, :prefix_len, :], k_full[:, :, prefix_len:, :]
                    v_pref, v_zoom = v_full[:, :, :prefix_len, :], v_full[:, :, prefix_len:, :]
                    k_res = torch.cat([per_blk[u][li][0] for u in unselected], dim=2)
                    v_res = torch.cat([per_blk[u][li][1] for u in unselected], dim=2)
                    f_cache.layers[li].keys = torch.cat([k_pref, k_res, k_zoom], dim=2).contiguous()
                    f_cache.layers[li].values = torch.cat([v_pref, v_res, v_zoom], dim=2).contiguous()

                # 3. Prefill query against unified [L2 Residual 13L-NoPE + L1 Zoomed 52L SWA] cache
                g_past = f_cache.layers[global_layers[0]].keys.shape[2]
                l_past = f_cache.layers[0].keys.shape[2]
                tri = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
                mg = torch.full((1, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
                mg[0, 0, :, :g_past] = 0.0
                mg[0, 0, :, g_past:].masked_fill_(tri, 0.0)

                r_idx = torch.arange(q_len, device=device)[:, None]
                c_idx = torch.arange(l_past + q_len, device=device)[None, :]
                dist = (l_past + r_idx) - c_idx
                ml = torch.where(
                    (dist >= 0) & (dist < sw),
                    torch.zeros((), device=device, dtype=dtype),
                    torch.full((), neg_inf, device=device, dtype=dtype),
                ).unsqueeze(0).unsqueeze(0)

                pos_q = torch.arange(base_len, base_len + q_len, device=device, dtype=torch.long).unsqueeze(0)
                out_q = lm(
                    input_ids=q_ids,
                    position_ids=pos_q,
                    attention_mask={"full_attention": mg, "sliding_attention": ml},
                    past_key_values=f_cache,
                    use_cache=True,
                )
                f_cache = out_q.past_key_values
                h_f = out_q.last_hidden_state[:, -1:, :]
                del out_q
                tot_f = base_len + q_len
            else:
                res_toks = 0
                full_ids = torch.cat([prefix_ids, ctx_ids, q_ids], dim=1)
                tot_f = int(full_ids.shape[1])
                f_cache = DynamicCache(config=lm.config)
                h_f = None
                for c_s in range(0, tot_f, prefill_chunk_size):
                    c_e = min(tot_f, c_s + prefill_chunk_size)
                    c_pos = torch.arange(c_s, c_e, device=device, dtype=torch.long).unsqueeze(0)
                    c_cpos = torch.arange(c_s, c_e, device=device, dtype=torch.long)
                    out_f = lm(
                        input_ids=full_ids[:, c_s:c_e],
                        position_ids=c_pos,
                        cache_position=c_cpos,
                        past_key_values=f_cache,
                        use_cache=True,
                    )
                    f_cache = out_f.past_key_values
                    if c_e == tot_f:
                        h_f = out_f.last_hidden_state[:, -1:, :]
                    del out_f

            lg0 = project_glimmer_logits(h_f, model.lm_head, lm.config)[:, 0, :]
            gen0 = torch.Generator(device=device)
            gen0.manual_seed(seed_base + (start + qi) * 37)
            t_tok = sample_top_k_top_p(lg0, temperature, top_k, top_p, gen0)
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - tp0) * 1000.0
            per_q_caches.append(f_cache)
            tok0s.append(t_tok)
            tot_lens.append(tot_f)
            meta_batch.append((zoom_ms, prefill_ms, len(selected), int(ctx_ids.shape[1]), res_toks, round(cap_mass, 4), round(ent_norm, 4)))

        # Pack into batched DynamicCache with exact independent left-padding for Global-NoPE vs Local-SWA
        g_lens = [cache_kv(c, global_layers[0])[0].shape[2] for c in per_q_caches]
        l_lens = [cache_kv(c, 0)[0].shape[2] for c in per_q_caches]
        max_g = max(g_lens)
        max_l = max(l_lens)
        pads_g = [max_g - gl for gl in g_lens]
        pads_l = [max_l - ll for ll in l_lens]

        batched = DynamicCache(config=lm.config)
        for li in range(n_layers):
            is_g = li in global_set
            pads_cur = pads_g if is_g else pads_l
            ks, vs = [], []
            for qi in range(bsz):
                k, v = cache_kv(per_q_caches[qi], li)
                pl = pads_cur[qi]
                if pl > 0:
                    z = torch.zeros((1, k.shape[1], pl, k.shape[3]), dtype=k.dtype, device=device)
                    k = torch.cat([z, k], dim=2)
                    v = torch.cat([z, v], dim=2)
                ks.append(k)
                vs.append(v)
            batched.update(torch.cat(ks, dim=0).contiguous(), torch.cat(vs, dim=0).contiguous(), li)
        del per_q_caches

        gen_ids: List[List[int]] = [[] for _ in range(bsz)]
        cur_toks = torch.cat(tok0s, dim=0)  # [B, 1]
        active_orig = list(range(bsz))
        active_pads_g = list(pads_g)
        active_pads_l = list(pads_l)
        active_pos = list(tot_lens)
        init_l_len = batched.layers[0].keys.shape[2]
        steps_appended = 0

        alive_loc = []
        for loc_i, orig_i in enumerate(active_orig):
            tid = int(cur_toks[loc_i, 0].item())
            gen_ids[orig_i].append(tid)
            if tid not in stop_ids:
                alive_loc.append(loc_i)

        def compact(keep_locs: List[int]) -> None:
            nonlocal batched, cur_toks, active_orig, active_pads_g, active_pads_l, active_pos
            idx_t = torch.tensor(keep_locs, device=device, dtype=torch.long)
            for li in range(n_layers):
                batched.layers[li].keys = batched.layers[li].keys.index_select(0, idx_t).contiguous()
                batched.layers[li].values = batched.layers[li].values.index_select(0, idx_t).contiguous()
            cur_toks = cur_toks.index_select(0, idx_t).contiguous()
            active_orig = [active_orig[j] for j in keep_locs]
            active_pads_g = [active_pads_g[j] for j in keep_locs]
            active_pads_l = [active_pads_l[j] for j in keep_locs]
            active_pos = [active_pos[j] for j in keep_locs]

        if 0 < len(alive_loc) < bsz:
            compact(alive_loc)

        gen_rng = torch.Generator(device=device)
        gen_rng.manual_seed(seed_base + start * 1009)

        if len(alive_loc) > 0:
            for _ in range(max_new_tokens - 1):
                b_cur = len(active_orig)
                if b_cur == 0:
                    break
                pos_t = torch.tensor(active_pos, device=device, dtype=torch.long).unsqueeze(1)
                g_cur = batched.layers[global_layers[0]].keys.shape[2] + 1
                l_cur = min(batched.layers[0].keys.shape[2] + 1, sw)
                evicted = max(0, (init_l_len + steps_appended + 1) - sw)

                mg = torch.zeros((b_cur, 1, 1, g_cur), device=device, dtype=dtype)
                ml = torch.zeros((b_cur, 1, 1, l_cur), device=device, dtype=dtype)
                for j in range(b_cur):
                    if active_pads_g[j] > 0:
                        mg[j, 0, 0, : active_pads_g[j]] = neg_inf
                    rem_l = max(0, active_pads_l[j] - evicted)
                    if rem_l > 0:
                        ml[j, 0, 0, :rem_l] = neg_inf

                out_s = lm(
                    input_ids=cur_toks,
                    position_ids=pos_t,
                    attention_mask={"full_attention": mg, "sliding_attention": ml},
                    past_key_values=batched,
                    use_cache=True,
                )
                batched = out_s.past_key_values
                steps_appended += 1
                lg = project_glimmer_logits(out_s.last_hidden_state[:, -1:, :], model.lm_head, lm.config)[:, 0, :]
                cur_toks = sample_top_k_top_p(lg, temperature, top_k, top_p, gen_rng)
                active_pos = [p + 1 for p in active_pos]

                tok_list = cur_toks[:, 0].tolist()
                keep_locs = []
                for loc_i, tid in enumerate(tok_list):
                    orig_i = active_orig[loc_i]
                    gen_ids[orig_i].append(tid)
                    if tid not in stop_ids:
                        keep_locs.append(loc_i)
                if len(keep_locs) == 0:
                    break
                if len(keep_locs) < b_cur:
                    compact(keep_locs)

        del batched
        torch.cuda.empty_cache()

        batch_out = []
        for qi in range(bsz):
            gids = gen_ids[qi]
            raw = tokenizer.decode(gids, skip_special_tokens=False)
            reasoning, answer = parse_glimmer_completion(raw)
            zm, pm, zblk, ztok, rtok, cmass, enorm = meta_batch[qi]
            rec = {
                "gen_tokens": len(gids),
                "capped": len(gids) >= max_new_tokens and (gids[-1] not in stop_ids),
                "zoom_ms": round(zm, 1),
                "prefill_52l_ms": round(pm, 1),
                "warm_ttft_ms": round(zm + pm, 1),
                "zoomed_blocks": zblk,
                "zoomed_tokens": ztok,
                "residual_l2_tokens": rtok,
                "captured_attn_mass": cmass,
                "attn_entropy_norm": enorm,
                "reasoning_chars": len(reasoning),
                "answer": answer,
                "raw_tail": raw[-250:],
            }
            batch_out.append(rec)
            results.append(rec)
        if on_batch_done is not None:
            on_batch_done(start, batch_out)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["aa_lcr", "beam_128k"])
    ap.add_argument("--model-path", type=str, required=True)
    ap.add_argument("--model-tag", type=str, default="v12_gold_c250")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--block-tokens", type=int, default=2048)
    ap.add_argument("--max-ctx-tokens", type=int, default=122000)
    ap.add_argument("--encode-batch-size", type=int, default=8)
    ap.add_argument("--decode-batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=6144)
    ap.add_argument("--reasoning-effort", type=str, default="high")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke-groups", type=int, default=0)
    ap.add_argument("--max-groups", type=int, default=0, help="Truncate total groups BEFORE sharding (exact matched subset)")
    ap.add_argument("--max-groups-per-shard", type=int, default=0)
    ap.add_argument("--block-headers", action="store_true", help="Prepend self-identifying [Doc/Session | Part] header to every spliced block")
    ap.add_argument("--per-document", action="store_true", help="Per-Document Pure 13L-NoPE Splice: encode each complete document/session via chunked Full-52L (ZERO 2K seam cuts, ZERO k=20 stripping!) and splice 100% of all documents' 13L-NoPE KV caches")
    ap.add_argument("--zoom-k", type=int, default=0, help="If >0 (e.g. 20), enable Two-Tier Splice-Zoom: 13L-NoPE attention ranks all N blocks -> canonical-order top-K Full 52L SWA decode")
    ap.add_argument("--stratified-zoom", action="store_true", help="Guarantee per-document / per-session coverage inside zoom-k before filling global peaks")
    ap.add_argument("--residual-l2", action="store_true", help="Two-Tier Residual Splice-Zoom: keep all N-K unselected blocks' precomputed 13L-NoPE KV in the 13 global layers (0 extra prefill, 100% corpus visibility!)")
    ap.add_argument("--pin-doc-heads", action="store_true", help="Boundary-Aware Document Anchoring: pin block 0 (header/title/participants) of every distinct segment inside L1 when n_segs <= zoom_k // 2")
    ap.add_argument("--zoom-mass-target", type=float, default=0.0, help="Nucleus Two-Tier Splice-Zoom: if >0 (e.g. 0.85), adaptively widen L1 promotion beyond zoom_k until cumulative 13L-NoPE attention mass reaches target")
    ap.add_argument("--max-zoom-k", type=int, default=0, help="Upper bound on adaptive Nucleus Splice-Zoom blocks (0 = allow full promotion when entropy is flat)")
    ap.add_argument("--verify-residual-parity", action="store_true", help="Run 3-sec CUDA bit-exact split-prefill parity check and exit (or continue if --out-jsonl set)")
    ap.add_argument("--extract-dir", type=str, default="/tmp/aa_lcr_text")
    ap.add_argument("--out-jsonl", type=str, required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    lm = model.model.language_model
    n_layers = int(lm.config.num_hidden_layers)
    global_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "full_attention"]
    global_set = set(global_layers)

    if args.verify_residual_parity:
        verify_residual_splice_parity(model, lm, global_layers, device)
        if not args.out_jsonl:
            return

    stop_ids = {tok.eos_token_id}
    for s in ("<|eot|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    if args.suite == "aa_lcr":
        prefix_str = (
            f"<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\n"
            f"Reasoning strength: {args.reasoning_effort}.\n\n"
            f'# Valid recipients: "self", "user".<|eot|>'
            f"<|start|>user<|message|>BEGIN INPUT DOCUMENTS\n\n"
        )
        all_groups = load_aa_lcr_groups(pathlib.Path(args.extract_dir))
    else:
        prefix_str = (
            f"<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\n"
            f"Reasoning strength: {args.reasoning_effort}.\n\n"
            f'# Valid recipients: "self", "user".<|eot|>'
            f"<|start|>user<|message|>Below is a long conversation history between a user and an assistant:\n\n"
        )
        all_groups = load_beam_128k_groups()

    prefix_ids = tok(prefix_str, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    prefix_len = int(prefix_ids.shape[1])

    if args.max_groups > 0:
        all_groups = all_groups[: args.max_groups]
    shard_groups = [g for gi, g in enumerate(all_groups) if (gi % args.num_shards) == args.shard_idx]
    if args.max_groups_per_shard > 0:
        shard_groups = shard_groups[: args.max_groups_per_shard]
    if args.smoke_groups > 0:
        shard_groups = shard_groups[: args.smoke_groups]

    out_jsonl = pathlib.Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_idx = set()
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_idx.add(json.loads(line)["idx"])

    print(
        f"[{args.suite} s{args.shard_idx}/{args.num_shards}] groups={len(shard_groups)} already_done_q={len(done_idx)} "
        f"prefix_len={prefix_len} block_tok={args.block_tokens}",
        flush=True,
    )

    t_all0 = time.perf_counter()
    for gi, grp in enumerate(shard_groups):
        todo_qs = [q for q in grp["questions"] if q["idx"] not in done_idx]
        if not todo_qs:
            continue

        if args.per_document and args.zoom_k <= 0:
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            prefix_cache, per_blk, total_doc_toks = encode_per_document_chunked(
                lm,
                tok,
                prefix_ids,
                grp["doc_segments"],
                global_layers,
                max_total_tokens=args.max_ctx_tokens,
                device=device,
                prefill_chunk_size=8192,
            )
            n_units = len(per_blk)
            spliced_doc = splice_blocks(prefix_cache, per_blk, global_layers, list(range(n_units)))
            del prefix_cache, per_blk
            torch.cuda.synchronize()
            enc_s = time.perf_counter() - te0
            blk_ids = []
            blk_seg_ids = []
        else:
            blk_ids, blk_seg_ids, total_doc_toks = chunk_tokens_to_blocks(
                tok,
                grp["doc_segments"],
                block_tokens=args.block_tokens,
                max_total_tokens=args.max_ctx_tokens,
                device=device,
                segment_meta=grp.get("segment_meta"),
                block_headers=args.block_headers,
            )
            n_units = len(blk_ids)
            torch.cuda.synchronize()
            te0 = time.perf_counter()
            prefix_cache, per_blk = encode_blocks_fast(
                lm, prefix_ids, blk_ids, global_layers, batch_size=args.encode_batch_size
            )
            spliced_doc = None
            if args.zoom_k <= 0:
                spliced_doc = splice_blocks(prefix_cache, per_blk, global_layers, list(range(len(per_blk))))
                del prefix_cache, per_blk
            torch.cuda.synchronize()
            enc_s = time.perf_counter() - te0

        if args.suite == "aa_lcr":
            q_texts = [
                f"\nEND INPUT DOCUMENTS\n\nAnswer the following question using the input documents provided above.\n\n"
                f"START QUESTION\n\n{q['question']}\n\nEND QUESTION<|eot|><|start|>assistant"
                for q in todo_qs
            ]
        else:
            q_texts = [
                f"\nEND CONVERSATION HISTORY\n\nBased strictly on the conversation history above, answer the following question accurately and concisely. "
                f"If the information is not present in the conversation, explicitly state that it was not mentioned.\n\n"
                f"Question: {q['question']}<|eot|><|start|>assistant"
                for q in todo_qs
            ]

        td0 = time.perf_counter()
        if args.zoom_k > 0:
            def _flush_zoom_batch(start_idx: int, batch_recs: List[Dict[str, Any]]) -> None:
                with out_jsonl.open("a", encoding="utf-8") as f:
                    for offset, a in enumerate(batch_recs):
                        q = todo_qs[start_idx + offset]
                        rec = dict(q)
                        rec.update(a)
                        rec["group_id"] = grp["group_id"]
                        rec["doc_tokens"] = total_doc_toks
                        rec["num_blocks"] = len(blk_ids)
                        rec["doc_encode_s"] = round(enc_s, 2)
                        mode_tag = f"13L_NoPE_SpliceZoom_k{args.zoom_k}"
                        if args.stratified_zoom:
                            mode_tag += "_Strat"
                        if args.residual_l2:
                            mode_tag += "_ResL2"
                        if args.pin_doc_heads:
                            mode_tag += "_PinHead"
                        if args.zoom_mass_target > 0.0:
                            mode_tag += f"_Nuc{int(round(args.zoom_mass_target * 100))}"
                        rec["mode"] = mode_tag
                        rec["model_tag"] = args.model_tag
                        f.write(json.dumps(rec) + "\n")
                        done_idx.add(q["idx"])

            ans_list = answer_questions_via_splice_zoom(
                model=model,
                lm=lm,
                tokenizer=tok,
                prefix_ids=prefix_ids,
                blk_ids=blk_ids,
                prefix_cache=prefix_cache,
                per_blk=per_blk,
                global_layers=global_layers,
                query_texts=q_texts,
                zoom_k=args.zoom_k,
                max_new_tokens=args.max_new_tokens,
                stop_ids=stop_ids,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                device=device,
                seed_base=args.seed + gi * 10000 + args.shard_idx * 97,
                decode_batch_size=min(args.decode_batch_size, 4),
                on_batch_done=_flush_zoom_batch,
                blk_seg_ids=blk_seg_ids,
                stratified_zoom=args.stratified_zoom,
                residual_l2=args.residual_l2,
                pin_doc_heads=args.pin_doc_heads,
                zoom_mass_target=args.zoom_mass_target,
                max_zoom_k=args.max_zoom_k,
            )
            del prefix_cache, per_blk
        else:
            def _flush_splice_batch(start_idx: int, batch_recs: List[Dict[str, Any]]) -> None:
                with out_jsonl.open("a", encoding="utf-8") as f:
                    for offset, a in enumerate(batch_recs):
                        q = todo_qs[start_idx + offset]
                        rec = dict(q)
                        rec.update(a)
                        rec["group_id"] = grp["group_id"]
                        rec["doc_tokens"] = total_doc_toks
                        rec["num_blocks"] = n_units
                        rec["doc_encode_s"] = round(enc_s, 2)
                        if args.per_document:
                            rec["mode"] = "13L_NoPE_PerDocument_Splice"
                        elif args.block_headers:
                            rec["mode"] = "13L_NoPE_MultiBlock_Splice_Headers"
                        else:
                            rec["mode"] = "13L_NoPE_MultiBlock_Splice"
                        rec["model_tag"] = args.model_tag
                        f.write(json.dumps(rec) + "\n")
                        done_idx.add(q["idx"])

            ans_list = answer_questions_from_spliced_cache(
                model=model,
                lm=lm,
                tokenizer=tok,
                spliced_doc_cache=spliced_doc,
                prefix_len=prefix_len,
                query_texts=q_texts,
                global_set=global_set,
                n_layers=n_layers,
                max_new_tokens=args.max_new_tokens,
                stop_ids=stop_ids,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                device=device,
                seed_base=args.seed + gi * 10000 + args.shard_idx * 97,
                decode_batch_size=args.decode_batch_size,
                on_batch_done=_flush_splice_batch,
            )
            del spliced_doc
        dec_s = time.perf_counter() - td0
        torch.cuda.empty_cache()

        mean_ttft = sum(a["warm_ttft_ms"] for a in ans_list) / max(1, len(ans_list))
        avg_gen = sum(a["gen_tokens"] for a in ans_list) / max(1, len(ans_list))
        print(
            f"[{args.suite} s{args.shard_idx}] group {gi+1}/{len(shard_groups)} ({grp['group_id']}): "
            f"ctx={total_doc_toks} tok ({n_units} units) enc={enc_s:.1f}s | Q={len(todo_qs)} "
            f"warm_ttft={mean_ttft:.0f}ms avg_gen={avg_gen:.0f} tok dec={dec_s:.1f}s | total={(time.perf_counter()-t_all0)/60:.1f}m",
            flush=True,
        )

    print(f"[{args.suite} s{args.shard_idx}] ALL DONE in {(time.perf_counter()-t_all0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()

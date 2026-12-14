#!/usr/bin/env python3
"""
Splice-Aware DFlash DDP Trainer for meta-models/Muse-Glimmer-30B-assistant (5 layers, 2.5B params).

Adapts the stock DFlash draft head so it achieves high speculative acceptance (tau) under BOTH:
  - Standard Full-Context Decoding (50% of steps / replay rows)
  - 13-Layer SWA-Dropped Spliced-KV Decoding (50% of steps / SpliceMem dual-mask rows)

Architecture & Objective:
  - Frozen merged SpliceMem-v2 target model runs forward(..., output_hidden_states=True) with zero grads
    using exact Dual-Mask (Full vs SpliceMem) matching splicemem_distill.py.
  - Captures bit-exact tapped features [hidden_states[l + 1] for l in [1, 13, 25, 37, 49]].
  - Samples K random anchor positions inside the assistant completion; builds block_size=16 masked blocks
    [tok_p, MASK x 15] attending to context KV up to p (window=2048) + bidirectional intra-block attention.
  - Optimizes DFlash position-decayed cross-entropy w_k = exp(-(k-1)/gamma) (gamma=7.0) over all 58 draft tensors
    using native PyTorch DDP (torchrun --nproc_per_node=4), saving exact SGLang-ready safetensors checkpoints!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
from splicemem_dflash import MuseGlimmerDFlash, capture_target_features, project_glimmer_logits


def build_splice_flex_masks(
    prefix_len: int,
    block_lens: List[int],
    total_len: int,
    sw: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Zero-recompile FlexAttention BlockMask for SpliceMem dual-mask frozen target forward."""
    from torch.nn.attention.flex_attention import create_block_mask

    block_id_list = [0] * prefix_len
    pos_list = list(range(prefix_len))
    for bi, blen in enumerate(block_lens, start=1):
        block_id_list.extend([bi] * blen)
        pos_list.extend(range(prefix_len, prefix_len + blen))
    qc_len = total_len - len(block_id_list)
    q_bid = len(block_lens) + 1
    block_id_list.extend([q_bid] * qc_len)
    pos_list.extend(range(prefix_len, prefix_len + qc_len))

    block_id = torch.tensor(block_id_list, device=device, dtype=torch.int32)
    pos_1d = torch.tensor(pos_list, device=device, dtype=torch.int32)

    def g_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & ((block_id[kv_idx] == 0) | (block_id[q_idx] == block_id[kv_idx]) | (block_id[q_idx] == q_bid))

    def l_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & ((pos_1d[q_idx] - pos_1d[kv_idx]) < sw) & ((block_id[kv_idx] == 0) | (block_id[q_idx] == block_id[kv_idx]))

    return {
        "full_attention": create_block_mask(g_mod, B=1, H=None, Q_LEN=total_len, KV_LEN=total_len, device=device),
        "sliding_attention": create_block_mask(l_mod, B=1, H=None, Q_LEN=total_len, KV_LEN=total_len, device=device),
    }


def build_full_flex_masks(seq_len: int, sw: int, device: torch.device) -> Dict[str, Any]:
    from torch.nn.attention.flex_attention import create_block_mask

    return {
        "full_attention": create_block_mask(lambda b, h, q, k: q >= k, B=1, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device),
        "sliding_attention": create_block_mask(lambda b, h, q, k: (q >= k) & ((q - k) < sw), B=1, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device),
    }


def register_splicemem_flex() -> None:
    from torch.nn.attention.flex_attention import flex_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    torch._dynamo.config.cache_size_limit = 64
    compiled_flex = torch.compile(flex_attention, dynamic=True)

    def fwd(module, query, key, value, attention_mask, scaling=None, **kwargs):
        if query.shape[2] <= 256:
            out = F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True, scale=scaling)
            return out.transpose(1, 2).contiguous(), None
        out = compiled_flex(query, key, value, score_mod=None, block_mask=attention_mask, enable_gqa=True, scale=scaling)
        return out.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS.register("splicemem_flex", fwd)


def build_splice_dual_masks(
    prefix_len: int,
    block_lens: List[int],
    total_len: int,
    sw: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """Exact SpliceMem dual-mask matching splicemem_distill.py (independent blocks on Global-NoPE, SWA dropped)."""
    neg_inf = torch.finfo(dtype).min
    idx = torch.arange(total_len, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)

    # Full attention mask: causal, but blocks cannot attend to other blocks
    mg = torch.full((1, 1, total_len, total_len), neg_inf, device=device, dtype=dtype)
    mg[0, 0].masked_fill_(diff >= 0, 0.0)
    # Sliding attention mask: query/answer only attends to prefix + query/answer (zero block SWA KV!)
    ml = torch.full((1, 1, total_len, total_len), neg_inf, device=device, dtype=dtype)
    ml[0, 0].masked_fill_((diff >= 0) & (diff < sw), 0.0)

    blk_start = prefix_len
    spans = []
    for bl in block_lens:
        spans.append((blk_start, blk_start + bl))
        blk_start += bl
    q_start = blk_start

    # Mask cross-block attention in both global and local masks
    for i, (s_i, e_i) in enumerate(spans):
        for j, (s_j, e_j) in enumerate(spans):
            if j < i:
                mg[0, 0, s_i:e_i, s_j:e_j] = neg_inf
                ml[0, 0, s_i:e_i, s_j:e_j] = neg_inf
    # Drop all block tokens from local SWA for query + answer
    if q_start > prefix_len:
        ml[0, 0, q_start:, prefix_len:q_start] = neg_inf
    return {"full_attention": mg, "sliding_attention": ml}


def build_position_ids_splice(prefix_len: int, block_lens: List[int], total_len: int, device: torch.device) -> torch.Tensor:
    pos = list(range(prefix_len))
    for bl in block_lens:
        pos.extend(range(prefix_len, prefix_len + bl))
    q_len = total_len - len(pos)
    pos.extend(range(prefix_len, prefix_len + q_len))
    return torch.tensor([pos], device=device, dtype=torch.long)


def tokenize_row(row: Dict[str, Any], tok: Any, max_seq_len: int) -> Tuple[List[int], int, int, List[int], bool]:
    """Return (full_input_ids, prompt_len, prefix_len, block_lens, is_splice_row)."""
    if row.get("blocks"):
        prefix = row["prefix"]
        blocks = list(row["blocks"])
        random.shuffle(blocks)
        q_and_ans_prefix = row.get("query_suffix") or f"\nQuestion: {row['question']}<|eot|><|start|>assistant"
        ans = row.get("raw_completion") or row.get("assistant_response") or ""
        if ans and not ans.endswith(("<|eot|>", "<|end_of_text|>")):
            ans = ans + "<|eot|>"

        p_ids = tok(prefix, add_special_tokens=False).input_ids
        b_ids_list = [tok(b, add_special_tokens=False).input_ids for b in blocks]
        q_ids = tok(q_and_ans_prefix, add_special_tokens=False).input_ids
        a_ids = tok(ans, add_special_tokens=False).input_ids

        all_ids = p_ids + [t for b in b_ids_list for t in b] + q_ids + a_ids
        prompt_len = len(p_ids) + sum(len(b) for b in b_ids_list) + len(q_ids)
        if len(all_ids) > max_seq_len:
            all_ids = all_ids[:max_seq_len]
        return all_ids, prompt_len, len(p_ids), [len(b) for b in b_ids_list], True

    # General / 9-subject replay row (Full-Context only)
    if "prompt" in row and isinstance(row["prompt"], str) and row.get("raw_completion"):
        prompt = row["prompt"]
        ans = row["raw_completion"]
    elif row.get("messages"):
        msgs = row["messages"]
        u_txt = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        a_msg = next((m for m in msgs if m.get("role") == "assistant"), {})
        rc = (a_msg.get("reasoning_content") or "").strip()
        ct = (a_msg.get("content") or "").strip()
        eff = row.get("reasoning_effort", "medium")
        prompt = (
            f"<|begin_of_text|><|start|>system<|message|>Reasoning strength: {eff}.\n"
            '# Valid recipients: "self", "user".<|eot|>'
            f"<|start|>user<|message|>{u_txt}<|eot|><|start|>assistant"
        )
        ans = f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{ct}<|eot|>" if rc else f" to=user<|message|>{ct}<|eot|>"
    else:
        prompt = str(row.get("prompt") or "")
        if not prompt.startswith("<|begin_of_text|>"):
            eff = row.get("reasoning_effort", "medium")
            prompt = (
                f"<|begin_of_text|><|start|>system<|message|>Reasoning strength: {eff}.\n"
                '# Valid recipients: "self", "user".<|eot|>'
                f"<|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
            )
        rc = (row.get("reasoning_content") or "").strip()
        ct = (row.get("content") or row.get("answer") or row.get("assistant_response") or row.get("completion") or "").strip()
        ans = row.get("raw_completion") or (f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{ct}<|eot|>" if rc else f" to=user<|message|>{ct}<|eot|>")
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    a_ids = tok(ans, add_special_tokens=False).input_ids
    all_ids = (p_ids + a_ids)[:max_seq_len]
    return all_ids, len(p_ids), len(p_ids), [], False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-model", type=str, required=True, help="Merged BF16 SpliceMem-v2 checkpoint")
    parser.add_argument("--dflash-init", type=str, default="meta-models/Muse-Glimmer-30B-assistant")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--anchors-per-row", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--decay-gamma", type=float, default=7.0)
    parser.add_argument("--splice-prob", type=float, default=0.65, help="Probability of SpliceMem mask on block rows")
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--attn-impl", type=str, default="splicemem_flex", choices=["splicemem_flex", "sdpa"])
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world_size, local_rank = 0, 1, 0

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    random.seed(args.seed + rank * 131)
    torch.manual_seed(args.seed + rank * 131)

    if rank == 0:
        print(f"Splice-Aware DFlash DDP: world_size={world_size}, target={args.target_model}, init={args.dflash_init}", flush=True)

    if args.attn_impl == "splicemem_flex":
        register_splicemem_flex()
    tok = AutoTokenizer.from_pretrained(args.target_model, local_files_only=True)
    target = AutoModelForImageTextToText.from_pretrained(
        args.target_model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_impl,
        device_map={"": device},
        local_files_only=True,
    )
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)
    lm = target.model.language_model
    lm_head = target.lm_head
    embed_fn = lm.embed_tokens
    sw = lm.config.sliding_window

    dflash_raw = MuseGlimmerDFlash.from_pretrained(args.dflash_init, device=device, dtype=torch.bfloat16)
    dflash_raw.train()
    dflash: Any = DDP(dflash_raw, device_ids=[local_rank]) if ddp else dflash_raw
    mod: MuseGlimmerDFlash = dflash.module if ddp else dflash

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    # Length-bucketed DDP sampling (matched branch + sequence length across ranks per microbatch)
    def _approx_len(r: Dict[str, Any]) -> int:
        if r.get("blocks"):
            return len(r.get("prefix", "")) + sum(len(b) for b in r["blocks"]) + len(r.get("question", "")) + len(r.get("raw_completion", "") or r.get("assistant_response", ""))
        return len(str(r.get("prompt", ""))) + len(str(r.get("raw_completion", "") or r.get("reasoning_content", "") or r.get("content", "")))

    sp_idx = sorted([i for i, r in enumerate(rows) if r.get("blocks")], key=lambda i: _approx_len(rows[i]))
    rp_idx = sorted([i for i, r in enumerate(rows) if not r.get("blocks")], key=lambda i: _approx_len(rows[i]))
    groups: List[List[int]] = []
    for bkt in (sp_idx, rp_idx):
        for g in range(len(bkt) // world_size):
            groups.append(bkt[g * world_size : (g + 1) * world_size])
    ep_num = 0
    row_cur = 0
    def _make_order(ep: int) -> List[int]:
        go = list(range(len(groups)))
        random.Random(args.seed + ep * 997).shuffle(go)
        return [groups[gi][rank] for gi in go]
    order = _make_order(ep_num)

    if rank == 0:
        print(f"Loaded {len(rows)} training rows ({len(groups)} matched-length DDP groups); trainable DFlash params={sum(p.numel() for p in mod.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(dflash.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    blk = mod.block_size
    d_sw = mod.sliding_window
    pos_weights = torch.tensor(
        [math.exp(-k / args.decay_gamma) for k in range(blk - 1)], device=device, dtype=torch.float32
    )
    pos_weights = pos_weights / pos_weights.mean()

    out_dir = pathlib.Path(args.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    metrics_f = open(out_dir / "metrics.jsonl", "a", encoding="utf-8") if rank == 0 else None

    for step in range(1, args.max_steps + 1):
        t0 = time.perf_counter()
        if step <= args.warmup_steps:
            lr_now = args.lr * (step / max(1, args.warmup_steps))
        else:
            prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
            lr_now = args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_acc1 = 0.0
        step_acc_all = 0.0
        n_splice = 0
        n_full = 0

        for _ in range(args.grad_accum):
            # Sample a length-matched row with enough assistant tokens for at least 1 full block
            for _retry in range(20):
                if row_cur >= len(order):
                    ep_num += 1
                    order = _make_order(ep_num)
                    row_cur = 0
                row = rows[order[row_cur]]
                row_cur += 1
                all_ids, prompt_len, prefix_len, block_lens, is_sp_row = tokenize_row(row, tok, args.max_seq_len)
                if len(all_ids) - prompt_len >= blk + 4:
                    break

            use_splice = is_sp_row and (random.random() < args.splice_prob)
            if use_splice:
                n_splice += 1
            else:
                n_full += 1

            seq_len = len(all_ids)
            inp_t = torch.tensor([all_ids], device=device, dtype=torch.long)

            with torch.no_grad():
                if use_splice:
                    pos_ids = build_position_ids_splice(prefix_len, block_lens, seq_len, device)
                    if args.attn_impl == "splicemem_flex":
                        masks = build_splice_flex_masks(prefix_len, block_lens, seq_len, sw, device)
                    else:
                        masks = build_splice_dual_masks(prefix_len, block_lens, seq_len, sw, device, torch.bfloat16)
                    out_t = lm(
                        input_ids=inp_t,
                        position_ids=pos_ids,
                        attention_mask=masks,
                        use_cache=False,
                        output_hidden_states=True,
                    )
                    # For spliced rows, draft context starts at query (post-blocks) so draft SWA sees query+answer!
                    q_start = prefix_len + sum(block_lens)
                    ctx_slice_start = q_start
                else:
                    pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
                    f_masks = build_full_flex_masks(seq_len, sw, device) if args.attn_impl == "splicemem_flex" else None
                    out_t = lm(
                        input_ids=inp_t,
                        position_ids=pos_ids,
                        attention_mask=f_masks,
                        use_cache=False,
                        output_hidden_states=True,
                    )
                    ctx_slice_start = max(0, prompt_len - 512)

                cat_h_all = capture_target_features(out_t.hidden_states, mod.target_layer_ids)
                del out_t

            # Sample K anchor positions inside [prompt_len, seq_len - blk]
            lo = prompt_len
            hi = seq_len - blk
            anchors = [random.randint(lo, hi) for _ in range(args.anchors_per_row)]

            row_loss = torch.zeros((), device=device, dtype=torch.float32)
            row_a1 = 0.0
            row_aa = 0.0

            for anc in anchors:
                c_lo = max(ctx_slice_start, anc - d_sw)
                ctx_h = cat_h_all[:, c_lo:anc, :]
                ctx_pos = pos_ids[:, c_lo:anc]

                blk_in = torch.full((1, blk), mod.mask_token_id, device=device, dtype=torch.long)
                blk_in[0, 0] = inp_t[0, anc]
                blk_pos = pos_ids[:, anc : anc + blk]
                blk_embeds = embed_fn(blk_in)

                draft_h = dflash(ctx_h, ctx_pos, blk_embeds, blk_pos)
                logits = project_glimmer_logits(draft_h[:, 1:, :], lm_head, lm.config)  # [1, blk-1, V]
                targets = inp_t[:, anc + 1 : anc + blk]  # [1, blk-1]

                ce_per_pos = F.cross_entropy(
                    logits[0].float(), targets[0], reduction="none"
                )  # [blk-1]
                loss_anc = (ce_per_pos * pos_weights).mean()
                row_loss = row_loss + loss_anc / args.anchors_per_row

                with torch.no_grad():
                    preds = logits[0].argmax(dim=-1)
                    row_a1 += float((preds[0] == targets[0, 0]).item()) / args.anchors_per_row
                    row_aa += float((preds == targets[0]).float().mean().item()) / args.anchors_per_row

            (row_loss / args.grad_accum).backward()
            step_loss += float(row_loss.item()) / args.grad_accum
            step_acc1 += row_a1 / args.grad_accum
            step_acc_all += row_aa / args.grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(dflash.parameters(), 1.0).item())
        opt.step()
        dt = time.perf_counter() - t0

        if rank == 0:
            vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec = {
                "step": step,
                "loss": round(step_loss, 4),
                "acc_pos1": round(100.0 * step_acc1, 1),
                "acc_blk15": round(100.0 * step_acc_all, 1),
                "gnorm": round(gnorm, 3),
                "lr": lr_now,
                "sp": n_splice,
                "full": n_full,
                "vram_gb": round(vram, 1),
                "dt_s": round(dt, 2),
            }
            if metrics_f:
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
            print(
                f"[step {step:3d}/{args.max_steps}] loss={rec['loss']:.4f} acc@1={rec['acc_pos1']:5.1f}% "
                f"acc@15={rec['acc_blk15']:5.1f}% gnorm={rec['gnorm']:.2f} sp/full={n_splice}/{n_full} "
                f"vram={rec['vram_gb']:.1f}G dt={rec['dt_s']:.1f}s",
                flush=True,
            )
            if step % args.save_every == 0 or step == args.max_steps:
                tag = "final" if step == args.max_steps else f"step-{step}"
                mod.save_pretrained(out_dir / tag)
                print(f"  -> Saved SGLang-ready DFlash checkpoint: {out_dir / tag}", flush=True)

    if metrics_f:
        metrics_f.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

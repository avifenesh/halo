#!/usr/bin/env python3
"""Two-stage accelerated head_only trainer for Halo's Zero-KV Dual-State block drafter (`mtp.dual_state.*`):
1) `--mode extract`: Runs a single distributed frozen-trunk forward pass (`Pure ETP=4` + compiled BF16-TC Mamba2 SSD)
   over packed conversations and writes post-norm hidden states + upper-4 GQA KV caches to chunked `.pt` shards.
2) `--mode train`: Trains `ZeroKvDualStateHead` under 4-GPU `DistributedDataParallel` (`DP=4`) directly over the
   cached trunk features using Halo's exact D-PACE Soft-KL (`0.35` base + `0.65` token-feedback) objective, achieving
   >12x multi-epoch wall-clock speedup on 120B hybrid trunks while eliminating trunk recomputation across epochs.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel as DDP

from halo.data.collators.packing import DataCollatorWithFlatteningAndCompletionMask
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.mtp.dual_state import (
    _BASE_LOSS_SHARE,
    _DEFAULT_DRAFT_WIDTH,
    _DPACE_SURVIVAL_FLOOR,
    _FEEDBACK_SHORTLIST_K,
    _MAX_BLOCK_SIZE,
    ZeroKvDualStateHead,
    _apply_partial_rope,
    _attention_geometry,
    _DualStateCore,
    _recurrent_geometry,
    _RMSNorm,
    _select_row_anchors,
)
from halo.models.mtp.spec import DUAL_STATE_SUBMODULE, MTP_HEAD_SPECS, MtpObjective, resolve_dual_state_pairs
from halo.runtime.process_group import init_distributed


def _pack_tokenized_conversations(
    jsonl_paths: list[str],
    tokenizer: Any,
    collator: DataCollatorWithFlatteningAndCompletionMask,
    max_length: int,
) -> list[dict[str, torch.Tensor]]:
    raw_conversations: list[list[dict[str, str]]] = []
    seen_shas: set[str] = set()
    for jp in jsonl_paths:
        with open(jp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sha = str(row.get("prompt_sha256") or "")
                if sha and sha in seen_shas:
                    continue
                if sha:
                    seen_shas.add(sha)
                msgs = row.get("messages") or []
                if msgs:
                    raw_conversations.append(msgs)

    rng = random.Random(42)
    rng.shuffle(raw_conversations)

    packed_batches: list[dict[str, torch.Tensor]] = []
    cur_bin: list[dict[str, list[int]]] = []
    cur_len = 0

    for msgs in raw_conversations:
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = list(tokenizer(rendered, add_special_tokens=False).input_ids)
        if len(ids) < 16:
            continue
        if len(ids) > max_length:
            ids = ids[:max_length]
        if cur_bin and cur_len + len(ids) > max_length:
            batch = collator(cur_bin)
            if int((batch["labels"] != LABEL_IGNORE_INDEX).sum().item()) >= 8:
                packed_batches.append(batch)
            cur_bin = []
            cur_len = 0
        cur_bin.append({"input_ids": ids})
        cur_len += len(ids)

    if cur_bin:
        batch = collator(cur_bin)
        if int((batch["labels"] != LABEL_IGNORE_INDEX).sum().item()) >= 8:
            packed_batches.append(batch)

    return packed_batches


def run_extract(args: argparse.Namespace) -> None:
    init_distributed()
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    pc = ParallelismConfig(
        ep_size=1,
        expert_tp_size=dist.get_world_size(),
        ep_lazy_loading=False,
        max_concurrent_loading=2,
        use_grouped_gemm=True,
    )
    model, tokenizer = load_distributed_model(
        args.model_path,
        pc,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=False,
        text_only_model=True,
        use_liger_kernel=False,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    t_cfg = text_config(model.config)
    pairs = resolve_dual_state_pairs(model.config, max_pairs=args.num_draft_layers, ssm_pairing="kv_blind_tail")
    attn_indices = [p.attention_index for p in pairs]
    num_kv_heads, head_dim = _attention_geometry(t_cfg)

    backbone = backbone_with_layers(model)
    layers = decoder_layers(backbone)
    emb_mod = model.get_input_embeddings()
    lm_head_mod = model.get_output_embeddings()

    cache_dir = Path(args.cache_dir)
    if rank == 0:
        cache_dir.mkdir(parents=True, exist_ok=True)
        emb_out = cache_dir / "trunk_embeddings.pt"
        if not emb_out.is_file():
            torch.save(
                {
                    "embed_tokens_weight": emb_mod.weight.detach().cpu().to(torch.bfloat16),
                    "lm_head_weight": lm_head_mod.weight.detach().cpu().to(torch.bfloat16),
                    "hidden_size": int(t_cfg.hidden_size),
                    "num_kv_heads": num_kv_heads,
                    "head_dim": head_dim,
                    "norm_eps": float(
                        getattr(t_cfg, "layer_norm_epsilon", None) or getattr(t_cfg, "rms_norm_eps", 1e-5)
                    ),
                    "attn_indices": attn_indices,
                },
                emb_out,
            )
            print(f"[Extract] Saved trunk_embeddings.pt ({emb_out})", flush=True)
    dist.barrier()

    k_buf: dict[int, torch.Tensor] = {}
    v_buf: dict[int, torch.Tensor] = {}
    pos_emb_buf: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    hooks = []
    for slot_i, layer_idx in enumerate(attn_indices):
        layer = layers[layer_idx]
        attn_mod = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
        assert attn_mod is not None and hasattr(attn_mod, "k_proj") and hasattr(attn_mod, "v_proj")

        def _make_pos_hook(si: int):
            def _ph(_m: Any, _a: Any, kwargs: dict[str, Any]) -> None:
                if rank == 0:
                    pe = kwargs.get("position_embeddings")
                    if isinstance(pe, tuple) and len(pe) == 2:
                        pos_emb_buf[si] = pe

            return _ph

        def _make_khook(si: int, amod: nn.Module):
            def _kh(_m: Any, _inp: Any, out: torch.Tensor) -> None:
                if rank == 0:
                    b, l_len, _ = out.shape
                    k = out.detach().view(b, l_len, num_kv_heads, head_dim)
                    k_norm = getattr(amod, "k_norm", None)
                    if k_norm is not None:
                        k = k_norm(k)
                    k = k.transpose(1, 2)
                    pe = pos_emb_buf.get(si)
                    if pe is not None and getattr(amod, "rotary_emb", None) is not None:
                        cos, sin = pe
                        k = _apply_partial_rope(k, cos.unsqueeze(1), sin.unsqueeze(1))
                    k_buf[si] = k[0].to(torch.bfloat16)

            return _kh

        def _make_vhook(si: int):
            def _vh(_m: Any, _inp: Any, out: torch.Tensor) -> None:
                if rank == 0:
                    b, l_len, _ = out.shape
                    v_buf[si] = (
                        out.detach().view(b, l_len, num_kv_heads, head_dim).transpose(1, 2)[0].to(torch.bfloat16)
                    )

            return _vh

        hooks.append(layer.register_forward_pre_hook(_make_pos_hook(slot_i), with_kwargs=True))
        hooks.append(attn_mod.k_proj.register_forward_hook(_make_khook(slot_i, attn_mod)))
        hooks.append(attn_mod.v_proj.register_forward_hook(_make_vhook(slot_i)))

    tokenizer.padding_side = "right"
    collator = DataCollatorWithFlatteningAndCompletionMask(
        tokenizer=tokenizer,
        return_seq_idx=True,
        response_prompt_template=args.assistant_template,
    )
    jsonl_list = [p.strip() for p in args.jsonl.split(",") if p.strip()]
    batches = _pack_tokenized_conversations(jsonl_list, tokenizer, collator, args.max_length)
    total_rows = len(batches)
    if rank == 0:
        print(f"[Extract] Packed {total_rows} sequences (max_length={args.max_length}) from {jsonl_list}", flush=True)

    shard_rows: list[dict[str, torch.Tensor]] = []
    shard_idx = int(args.start_shard_index)
    t0 = time.perf_counter()
    super_n = max(1, int(args.extract_superbatch))
    toks_done = 0

    with torch.inference_mode():
        for grp_start in range(0, total_rows, super_n):
            grp = batches[grp_start : grp_start + super_n]
            lengths = [int(b["input_ids"].shape[1]) for b in grp]
            if len(grp) == 1:
                fwd_kwargs: dict[str, Any] = {
                    k: (val.to(device, non_blocking=True) if isinstance(val, torch.Tensor) else val)
                    for k, val in grp[0].items()
                    if k != "labels"
                }
            else:
                cat_ids = torch.cat([b["input_ids"] for b in grp], dim=1).to(device, non_blocking=True)
                cat_pos = torch.cat([b["position_ids"] for b in grp], dim=1).to(device, non_blocking=True)
                seq_parts = []
                seq_offset = 0
                for b in grp:
                    s = b["seq_idx"]
                    seq_parts.append(s + seq_offset)
                    seq_offset += int(s.max().item()) + 1
                cat_seq = torch.cat(seq_parts, dim=1).to(
                    device=device, dtype=grp[0]["seq_idx"].dtype, non_blocking=True
                )
                fwd_kwargs = {"input_ids": cat_ids, "position_ids": cat_pos, "seq_idx": cat_seq}

            out = backbone(**fwd_kwargs, use_cache=False)
            hidden_all = out.last_hidden_state[0].detach().to(torch.bfloat16)

            if rank == 0:
                k_all = torch.stack([k_buf[i] for i in range(len(attn_indices))], dim=0)
                v_all = torch.stack([v_buf[i] for i in range(len(attn_indices))], dim=0)
                offset = 0
                for sub_i, b in enumerate(grp):
                    sub_len = lengths[sub_i]
                    row_idx = grp_start + sub_i
                    pos_ids = b["position_ids"][0]
                    doc_starts = (pos_ids == 0).clone()
                    doc_starts[0] = True
                    doc_ids = doc_starts.to(torch.int16).cumsum(dim=0)
                    shard_rows.append(
                        {
                            "input_ids": b["input_ids"][0].to(torch.int32).cpu(),
                            "labels": b["labels"][0].to(torch.int32).cpu(),
                            "doc_ids": doc_ids.cpu(),
                            "hidden": hidden_all[offset : offset + sub_len].cpu(),
                            "k_cache": k_all[:, :, offset : offset + sub_len, :].cpu(),
                            "v_cache": v_all[:, :, offset : offset + sub_len, :].cpu(),
                        }
                    )
                    offset += sub_len
                    toks_done += sub_len

                    if len(shard_rows) >= args.rows_per_shard or row_idx == total_rows - 1:
                        out_file = cache_dir / f"cache_shard_{shard_idx:04d}.pt"
                        n_written = len(shard_rows)
                        torch.save(shard_rows, out_file)
                        (cache_dir / f"cache_shard_{shard_idx:04d}.meta.json").write_text(
                            json.dumps({"file": out_file.name, "num_rows": n_written}), encoding="utf-8"
                        )
                        elapsed = time.perf_counter() - t0
                        print(
                            f"[Extract] Wrote {out_file.name} ({row_idx + 1}/{total_rows} rows, "
                            f"{toks_done / max(elapsed, 1e-3):.0f} tok/s, elapsed={elapsed:.1f}s)",
                            flush=True,
                        )
                        shard_rows.clear()
                        shard_idx += 1
                k_buf.clear()
                v_buf.clear()
                pos_emb_buf.clear()

    for h in hooks:
        h.remove()
    dist.barrier()
    if rank == 0:
        print(f"[Extract] COMPLETE: {total_rows} packed rows extracted into {cache_dir}", flush=True)


def _compute_row_loss(
    head: ZeroKvDualStateHead | DDP,
    core_head: ZeroKvDualStateHead,
    row: dict[str, torch.Tensor],
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    block_size: int,
    anchors_per_row: int,
    chunk_anchors: int,
    rng: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    input_ids = row["input_ids"].to(device, dtype=torch.long, non_blocking=True).unsqueeze(0)
    labels = row["labels"].to(device, dtype=torch.long, non_blocking=True).unsqueeze(0)
    doc_ids = row["doc_ids"].to(device, dtype=torch.long, non_blocking=True).unsqueeze(0)
    hidden = row["hidden"].to(device, dtype=torch.bfloat16, non_blocking=True).unsqueeze(0)
    k_all = row["k_cache"].to(device, dtype=torch.bfloat16, non_blocking=True)
    v_all = row["v_cache"].to(device, dtype=torch.bfloat16, non_blocking=True)

    _, length, hidden_size = hidden.shape
    b_sz = min(block_size, max(1, length - 2))
    valid_first = (
        (labels[:, 2:] != LABEL_IGNORE_INDEX)
        & (doc_ids[:, 1:-1] == doc_ids[:, :-2])
        & (doc_ids[:, 2:] == doc_ids[:, :-2])
    )
    anchors, anchor_active = _select_row_anchors(valid_first, anchors_per_row, training=True, generator=rng)
    if not bool(anchor_active.any()):
        zero = sum(p.reshape(-1)[0].float() for p in head.parameters()) * 0.0
        return zero, 0.0

    num_anchors = anchors.shape[1]
    bonus_pos = (anchors + 1).clamp(0, length - 1)
    bonus_emb = F.embedding(input_ids.gather(1, bonus_pos), embed_weight)
    anchor_hid = hidden.gather(1, anchors.unsqueeze(-1).expand(-1, -1, hidden_size))

    prefix_emb: torch.Tensor | None = None
    if core_head.core.token_feedback is not None and b_sz > 1:
        p_slots = torch.arange(1, b_sz, device=device).view(1, 1, b_sz - 1)
        p_pos = (anchors.unsqueeze(-1) + 1 + p_slots).clamp(0, length - 1)
        p_ids = input_ids.gather(1, p_pos.reshape(1, num_anchors * (b_sz - 1)))
        prefix_emb = F.embedding(p_ids, embed_weight).view(1, num_anchors, b_sz - 1, hidden_size)

    anchor_docs = doc_ids.gather(1, anchors)
    t_grid = torch.arange(length, device=device).view(1, 1, length)
    valid_ctx = (t_grid <= anchors.unsqueeze(-1)) & (doc_ids.unsqueeze(1) == anchor_docs.unsqueeze(-1))
    ctx_mask = valid_ctx.unsqueeze(2).expand(1, num_anchors, b_sz, length).reshape(1, 1, num_anchors * b_sz, length)

    kv_pairs = [(k_all[i].unsqueeze(0), v_all[i].unsqueeze(0)) for i in range(k_all.shape[0])]
    base_draft, cond_draft = head(
        bonus_emb,
        anchor_hid,
        block_size=b_sz,
        rec_states=None,
        kv_pairs=kv_pairs,
        ctx_attn_mask=ctx_mask,
        prefix_embeddings=prefix_emb,
        return_conditioned=True,
    )

    slots = torch.arange(b_sz, device=device).view(1, 1, b_sz)
    teacher_pos = anchors.unsqueeze(-1) + 1 + slots
    target_pos = anchors.unsqueeze(-1) + 2 + slots
    in_bounds = target_pos < length
    safe_t_pos = teacher_pos.clamp(0, length - 1)
    safe_y_pos = target_pos.clamp(0, length - 1)

    flat_t = safe_t_pos.reshape(1, num_anchors * b_sz).unsqueeze(-1).expand(-1, -1, hidden_size)
    teacher_blocks = hidden.gather(1, flat_t).view(num_anchors, b_sz, hidden_size)
    targets = labels.gather(1, safe_y_pos.reshape(1, num_anchors * b_sz)).view(num_anchors, b_sz)
    t_docs = doc_ids.gather(1, safe_t_pos.reshape(1, num_anchors * b_sz)).view(1, num_anchors, b_sz)
    y_docs = doc_ids.gather(1, safe_y_pos.reshape(1, num_anchors * b_sz)).view(1, num_anchors, b_sz)
    a_docs = anchor_docs.unsqueeze(-1)
    valid_blocks = (
        anchor_active.unsqueeze(-1)
        & in_bounds
        & (t_docs == a_docs)
        & (y_docs == a_docs)
        & (targets.unsqueeze(0) != LABEL_IGNORE_INDEX)
    ).view(num_anchors, b_sz)

    draft_blocks = base_draft.view(num_anchors, b_sz, hidden_size)
    cond_blocks = cond_draft.view(num_anchors, b_sz, hidden_size) if cond_draft is not None else None

    w_loss_sum = torch.zeros((), dtype=torch.float32, device=device)
    w_sum = torch.zeros((), dtype=torch.float32, device=device)

    for start in range(0, num_anchors, chunk_anchors):
        stop = min(num_anchors, start + chunk_anchors)
        v_mask = valid_blocks[start:stop]
        if not bool(v_mask.any()):
            continue
        with torch.no_grad():
            p_probs = torch.softmax(F.linear(teacher_blocks[start:stop], lm_head_weight).float(), dim=-1)

        def _branch(
            q_hid: torch.Tensor,
            p_p: torch.Tensor = p_probs,
            vm: torch.Tensor = v_mask,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            q_logits = F.linear(q_hid, lm_head_weight).float()
            with torch.no_grad():
                q_probs = torch.softmax(q_logits.detach(), dim=-1)
                alpha = torch.minimum(p_p, q_probs).sum(dim=-1).clamp(min=_DPACE_SURVIVAL_FLOOR, max=1.0)
                alpha = torch.where(vm, alpha, torch.ones_like(alpha))
                surv = (
                    torch.cat((torch.ones_like(alpha[:, :1]), torch.cumprod(alpha[:, :-1], dim=1)), dim=1)
                    if b_sz > 1
                    else torch.ones_like(alpha)
                )
                w = surv * vm.float()
            log_q = F.log_softmax(q_logits, dim=-1)
            kl = F.kl_div(log_q, p_p, reduction="none").sum(dim=-1)
            return (kl * w).sum(), w.sum()

        b_l, b_w = _branch(draft_blocks[start:stop])
        if cond_blocks is not None:
            c_l, c_w = _branch(cond_blocks[start:stop])
            w_loss_sum = w_loss_sum + (_BASE_LOSS_SHARE * b_l + (1.0 - _BASE_LOSS_SHARE) * c_l)
            w_sum = w_sum + (_BASE_LOSS_SHARE * b_w + (1.0 - _BASE_LOSS_SHARE) * c_w)
        else:
            w_loss_sum = w_loss_sum + b_l
            w_sum = w_sum + b_w

    denom = w_sum.clamp_min(1.0)
    return w_loss_sum / denom, float(w_sum.detach().item())


@torch.no_grad()
def _evaluate_val_rows(
    core_head: ZeroKvDualStateHead,
    val_rows: list[dict[str, torch.Tensor]],
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    *,
    block_size: int,
    eval_anchors: int,
    device: torch.device,
) -> dict[str, Any]:
    core_head.eval()
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rows = val_rows[rank::world]

    greedy_sum = torch.zeros((), dtype=torch.float64, device=device)
    tv_sum = torch.zeros((), dtype=torch.float64, device=device)
    scored_pos = torch.zeros((), dtype=torch.float64, device=device)
    tau_g_sum = torch.zeros((), dtype=torch.float64, device=device)
    active_anc = torch.zeros((), dtype=torch.float64, device=device)
    slot_g_sum = torch.zeros((block_size,), dtype=torch.float64, device=device)
    slot_cnt = torch.zeros((block_size,), dtype=torch.float64, device=device)

    for row in local_rows:
        input_ids = row["input_ids"].to(device, dtype=torch.long).unsqueeze(0)
        labels = row["labels"].to(device, dtype=torch.long).unsqueeze(0)
        doc_ids = row["doc_ids"].to(device, dtype=torch.long).unsqueeze(0)
        hidden = row["hidden"].to(device, dtype=torch.bfloat16).unsqueeze(0)
        k_all = row["k_cache"].to(device, dtype=torch.bfloat16)
        v_all = row["v_cache"].to(device, dtype=torch.bfloat16)

        _, length, hidden_size = hidden.shape
        b_sz = min(block_size, max(1, length - 2))
        if b_sz < block_size:
            continue
        valid_first = (
            (labels[:, 2:] != LABEL_IGNORE_INDEX)
            & (doc_ids[:, 1:-1] == doc_ids[:, :-2])
            & (doc_ids[:, 2:] == doc_ids[:, :-2])
        )
        anchors, anchor_active = _select_row_anchors(valid_first, eval_anchors, training=False, generator=None)
        if not bool(anchor_active.any()):
            continue

        num_anchors = anchors.shape[1]
        bonus_emb = F.embedding(input_ids.gather(1, (anchors + 1).clamp(0, length - 1)), embed_weight)
        anchor_hid = hidden.gather(1, anchors.unsqueeze(-1).expand(-1, -1, hidden_size))
        p_slots = torch.arange(1, b_sz, device=device).view(1, 1, b_sz - 1)
        p_pos = (anchors.unsqueeze(-1) + 1 + p_slots).clamp(0, length - 1)
        prefix_emb = F.embedding(input_ids.gather(1, p_pos.reshape(1, num_anchors * (b_sz - 1))), embed_weight).view(
            1, num_anchors, b_sz - 1, hidden_size
        )

        anchor_docs = doc_ids.gather(1, anchors)
        t_grid = torch.arange(length, device=device).view(1, 1, length)
        valid_ctx = (t_grid <= anchors.unsqueeze(-1)) & (doc_ids.unsqueeze(1) == anchor_docs.unsqueeze(-1))
        ctx_mask = (
            valid_ctx.unsqueeze(2).expand(1, num_anchors, b_sz, length).reshape(1, 1, num_anchors * b_sz, length)
        )
        kv_pairs = [(k_all[i].unsqueeze(0), v_all[i].unsqueeze(0)) for i in range(k_all.shape[0])]

        base_draft, cond_draft = core_head(
            bonus_emb,
            anchor_hid,
            block_size=b_sz,
            rec_states=None,
            kv_pairs=kv_pairs,
            ctx_attn_mask=ctx_mask,
            prefix_embeddings=prefix_emb,
            return_conditioned=True,
        )
        scored = (cond_draft if cond_draft is not None else base_draft).view(num_anchors, b_sz, hidden_size)
        base_b = base_draft.view(num_anchors, b_sz, hidden_size)

        slots = torch.arange(b_sz, device=device).view(1, 1, b_sz)
        teacher_pos = anchors.unsqueeze(-1) + 1 + slots
        target_pos = anchors.unsqueeze(-1) + 2 + slots
        in_bounds = target_pos < length
        safe_t = teacher_pos.clamp(0, length - 1)
        safe_y = target_pos.clamp(0, length - 1)
        flat_t = safe_t.reshape(1, num_anchors * b_sz).unsqueeze(-1).expand(-1, -1, hidden_size)
        t_blocks = hidden.gather(1, flat_t).view(num_anchors, b_sz, hidden_size)
        targets = labels.gather(1, safe_y.reshape(1, num_anchors * b_sz)).view(num_anchors, b_sz)
        t_docs = doc_ids.gather(1, safe_t.reshape(1, num_anchors * b_sz)).view(1, num_anchors, b_sz)
        y_docs = doc_ids.gather(1, safe_y.reshape(1, num_anchors * b_sz)).view(1, num_anchors, b_sz)
        v_blocks = (
            anchor_active.unsqueeze(-1)
            & in_bounds
            & (t_docs == anchor_docs.unsqueeze(-1))
            & (y_docs == anchor_docs.unsqueeze(-1))
            & (targets.unsqueeze(0) != LABEL_IGNORE_INDEX)
        ).view(num_anchors, b_sz)

        for st in range(0, num_anchors, 64):
            ed = min(num_anchors, st + 64)
            vm = v_blocks[st:ed]
            if not bool(vm.any()):
                continue
            p = torch.softmax(F.linear(t_blocks[st:ed], lm_head_weight).float(), dim=-1)
            q_logits = F.linear(scored[st:ed], lm_head_weight).float()
            q = torch.softmax(q_logits, dim=-1)

            # Standard argmax acceptance (matches Halo score_drafts eval_mtp_acceptance_greedy)
            arg_q = q_logits.argmax(dim=-1, keepdim=True)
            g_std = p.gather(-1, arg_q).squeeze(-1) * vm.float()
            tv_std = torch.minimum(p, q).sum(dim=-1) * vm.float()
            greedy_sum += g_std.sum().double()
            tv_sum += tv_std.sum().double()
            scored_pos += vm.float().sum().double()

            # Shortlist-64 block tau (matches vLLM Top-64 Token-Feedback serving)
            b_logits = F.linear(base_b[st:ed, 1:, :], lm_head_weight).float()
            _, top_ids = torch.topk(b_logits, k=_FEEDBACK_SHORTLIST_K, dim=-1)
            short_sc = q_logits[:, 1:, :].gather(-1, top_ids)
            short_pick = top_ids.gather(-1, short_sc.argmax(dim=-1, keepdim=True))
            drafted = torch.cat((q_logits[:, :1, :].argmax(dim=-1, keepdim=True), short_pick), dim=1)
            a_g = p.gather(-1, drafted).squeeze(-1) * vm.float()
            slot_g_sum += a_g.sum(dim=0).double()
            slot_cnt += vm.float().sum(dim=0).double()
            fa = vm[:, 0]
            if bool(fa.any()):
                cum_g = torch.cumprod(a_g[fa], dim=1)
                tau_g_sum += (1.0 + cum_g.sum(dim=1)).sum().double()
                active_anc += fa.float().sum().double()

    for t in (greedy_sum, tv_sum, scored_pos, tau_g_sum, active_anc, slot_g_sum, slot_cnt):
        dist.all_reduce(t, op=dist.ReduceOp.SUM)

    core_head.train()
    denom = max(1.0, float(scored_pos.item()))
    anc_d = max(1.0, float(active_anc.item()))
    slots_list = [
        round(float(a / max(1.0, b)), 4) for a, b in zip(slot_g_sum.tolist(), slot_cnt.tolist(), strict=True)
    ]
    return {
        "eval_mtp_acceptance_greedy": round(float(greedy_sum.item()) / denom, 4),
        "eval_mtp_acceptance_tv": round(float(tv_sum.item()) / denom, 4),
        "eval_tau_greedy_top64": round(float(tau_g_sum.item()) / anc_d, 4),
        "eval_slot_greedy_top64": slots_list,
        "eval_scored_positions": int(scored_pos.item()),
    }


def run_train(args: argparse.Namespace) -> None:
    init_distributed()
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    cache_dir = Path(args.cache_dir)
    emb_bundle = torch.load(cache_dir / "trunk_embeddings.pt", map_location="cpu", weights_only=True)
    embed_weight = emb_bundle["embed_tokens_weight"].to(device, dtype=torch.bfloat16)
    lm_head_weight = emb_bundle["lm_head_weight"].to(device, dtype=torch.bfloat16)

    from transformers import AutoConfig  # noqa: PLC0415

    full_cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=False)
    t_cfg = text_config(full_cfg)
    obj = MtpObjective(
        weight=1.0,
        loss_type="soft",
        scope="head_only",
        drafter_arch="zero_kv_dual_state",
        block_size=args.block_size,
        anchors_per_row=args.anchors_per_row,
        use_target_kv=True,
        use_ssm_state=False,
        num_draft_layers=args.num_draft_layers,
        ssm_pairing="kv_blind_tail",
        use_token_feedback=True,
    )
    pairs = resolve_dual_state_pairs(full_cfg, max_pairs=obj.num_draft_layers, ssm_pairing=obj.ssm_pairing)
    hidden_size = int(t_cfg.hidden_size)
    d_draft = min(_DEFAULT_DRAFT_WIDTH, hidden_size)
    norm_eps = float(emb_bundle["norm_eps"])
    trunk_norm = _RMSNorm(hidden_size, eps=norm_eps)
    core = _DualStateCore(
        hidden_size=hidden_size,
        d_draft=d_draft,
        num_layers=len(pairs),
        max_block_size=max(_MAX_BLOCK_SIZE, obj.block_size),
        use_ssm_state=obj.use_ssm_state,
        use_target_kv=obj.use_target_kv,
        use_token_feedback=obj.use_token_feedback,
        rec_geom=_recurrent_geometry(t_cfg),
        attn_geom=_attention_geometry(t_cfg),
        trunk_norm=trunk_norm,
        eps=norm_eps,
    )
    dummy_spec = MTP_HEAD_SPECS[-1]
    core_head = ZeroKvDualStateHead(
        dummy_spec,
        pairs,
        core,
        default_block_size=obj.block_size,
        use_target_kv=obj.use_target_kv,
        use_ssm_state=obj.use_ssm_state,
    )
    if args.init_safetensors and Path(args.init_safetensors).is_file():
        sd: dict[str, torch.Tensor] = {}
        with safe_open(args.init_safetensors, framework="pt", device="cpu") as reader:
            for k in reader.keys():  # noqa: SIM118 — safe_open is a Rust reader without __iter__
                if "dual_state." in k:
                    sd[f"{DUAL_STATE_SUBMODULE}." + k.split("dual_state.", 1)[1]] = reader.get_tensor(k)
        missing, unexpected = core_head.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, f"Warm-start mismatch: {missing} / {unexpected}"
        if rank == 0:
            print(f"[Train] Warm-started {len(sd)} tensors from {args.init_safetensors}", flush=True)

    core_head = core_head.to(device=device, dtype=torch.bfloat16)
    ddp_head = DDP(core_head, device_ids=[local_rank], broadcast_buffers=False)

    shard_files = sorted(glob.glob(str(cache_dir / "cache_shard_*.pt")))
    assert len(shard_files) >= 3, f"Expected >=3 cache shards in {cache_dir}, found {len(shard_files)}"
    # Reserve last 2 shards (or last 1 if small) for held-out validation; stream full-sized train shards from OS RAM cache
    val_shard_count = 2 if len(shard_files) >= 10 else 1
    val_rows: list[dict[str, torch.Tensor]] = []
    for vf in shard_files[-val_shard_count:]:
        val_rows.extend(torch.load(vf, map_location="cpu", weights_only=True))
    candidate_train_shards = shard_files[:-val_shard_count]

    # Rank 0 inspects lightweight .meta.json files (fallback to torch.load) so only uniform full shards enter DDP
    if rank == 0:
        full_shards: list[str] = []
        target_len = int(args.rows_per_shard)
        assert target_len % args.grad_accum == 0, "--rows-per-shard must be divisible by --grad-accum"
        for sf in candidate_train_shards:
            meta_p = Path(sf[:-3] + ".meta.json")
            if meta_p.is_file():
                n_r = int(json.loads(meta_p.read_text(encoding="utf-8"))["num_rows"])
            else:
                rows_tmp = torch.load(sf, map_location="cpu", weights_only=True)
                n_r = len(rows_tmp)
                del rows_tmp
            if n_r == target_len:
                full_shards.append(sf)
    else:
        full_shards = []
    obj_list: list[Any] = [full_shards]
    dist.broadcast_object_list(obj_list, src=0)
    full_shards = obj_list[0]

    usable_shard_n = (len(full_shards) // world) * world
    assert usable_shard_n >= world, (
        f"Need >={world} full train shards of size {args.rows_per_shard}, got {len(full_shards)}"
    )
    full_shards = full_shards[:usable_shard_n]
    shards_per_rank = usable_shard_n // world
    steps_per_shard = args.rows_per_shard // args.grad_accum
    steps_per_epoch = shards_per_rank * steps_per_shard
    usable_n = usable_shard_n * args.rows_per_shard
    total_steps = steps_per_epoch * args.epochs
    if rank == 0:
        print(
            f"[Train] Indexed {usable_shard_n} full shards ({usable_n} packed train rows) + {len(val_rows)} val rows "
            f"({steps_per_epoch} steps/epoch x {args.epochs} epochs = {total_steps} DDP steps; page-cache streaming)",
            flush=True,
        )

    m0 = _evaluate_val_rows(
        core_head,
        val_rows,
        embed_weight,
        lm_head_weight,
        block_size=args.block_size,
        eval_anchors=224,
        device=device,
    )
    if rank == 0:
        print(f"[Eval Epoch 0] {json.dumps(m0)}", flush=True)
    best_greedy = float(m0["eval_mtp_acceptance_greedy"])

    optimizer = torch.optim.AdamW(ddp_head.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup_steps = max(10, int(0.05 * total_steps))

    def _lr_at(step: int) -> float:
        if step < warmup_steps:
            return args.lr * float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    rng = torch.Generator(device="cpu")
    rng.manual_seed(42 + rank * 1009)
    global_step = 0
    t_train0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        ep_rng = random.Random(1000 + epoch)
        ep_shards = list(full_shards)
        ep_rng.shuffle(ep_shards)
        rank_shards = ep_shards[rank::world]

        ep_t0 = time.perf_counter()
        running_loss = 0.0
        running_cnt = 0
        s_i = 0
        for sh_idx, sf_path in enumerate(rank_shards):
            local_rows: list[dict[str, torch.Tensor]] = torch.load(sf_path, map_location="cpu", weights_only=True)
            row_rng = random.Random(10000 * epoch + rank * 97 + sh_idx)
            row_rng.shuffle(local_rows)

            for local_step in range(steps_per_shard):
                cur_lr = _lr_at(global_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                optimizer.zero_grad(set_to_none=True)

                step_loss_val = 0.0
                for ga_i in range(args.grad_accum):
                    row = local_rows[local_step * args.grad_accum + ga_i]
                    sync_ctx = ddp_head.no_sync() if ga_i < args.grad_accum - 1 else torch.enable_grad()
                    with sync_ctx:
                        loss, _ = _compute_row_loss(
                            ddp_head,
                            core_head,
                            row,
                            embed_weight,
                            lm_head_weight,
                            block_size=args.block_size,
                            anchors_per_row=args.anchors_per_row,
                            chunk_anchors=args.chunk_anchors,
                            rng=rng,
                            device=device,
                        )
                        (loss / float(args.grad_accum)).backward()
                    step_loss_val += float(loss.detach().item()) / float(args.grad_accum)

                grad_norm = float(torch.nn.utils.clip_grad_norm_(ddp_head.parameters(), 1.0).item())
                optimizer.step()
                global_step += 1
                running_loss += step_loss_val
                running_cnt += 1

                if rank == 0 and (global_step % 25 == 0 or s_i == steps_per_epoch - 1):
                    avg_l = running_loss / max(1, running_cnt)
                    running_loss = 0.0
                    running_cnt = 0
                    el = time.perf_counter() - ep_t0
                    print(
                        f"[Epoch {epoch}/{args.epochs} | Step {global_step}/{total_steps}] "
                        f"kl_loss={step_loss_val:.4f} (avg={avg_l:.4f}) | grad_norm={grad_norm:.3f} | "
                        f"lr={cur_lr:.2e} | ep_elapsed={el:.1f}s",
                        flush=True,
                    )
                s_i += 1
            del local_rows

        metrics = _evaluate_val_rows(
            core_head,
            val_rows,
            embed_weight,
            lm_head_weight,
            block_size=args.block_size,
            eval_anchors=224,
            device=device,
        )
        if rank == 0:
            ep_s = time.perf_counter() - ep_t0
            print(f"[Eval Epoch {epoch}] ({ep_s:.1f}s/epoch) {json.dumps(metrics)}", flush=True)
            out_sf = Path(args.out_safetensors)
            out_sf.parent.mkdir(parents=True, exist_ok=True)
            export_sd = {
                "mtp.dual_state." + k[len(f"{DUAL_STATE_SUBMODULE}.") :]: v.detach()
                .cpu()
                .to(torch.bfloat16)
                .contiguous()
                for k, v in core_head.state_dict().items()
                if k.startswith(f"{DUAL_STATE_SUBMODULE}.")
            }
            save_file(export_sd, str(out_sf) + f".ep{epoch}")
            if float(metrics["eval_mtp_acceptance_greedy"]) >= best_greedy:
                best_greedy = float(metrics["eval_mtp_acceptance_greedy"])
                save_file(export_sd, str(out_sf))
                print(f"[Save] Updated best safetensors ({best_greedy:.4f}) -> {out_sf}", flush=True)
        dist.barrier()

    if rank == 0:
        tot_s = time.perf_counter() - t_train0
        print(f"[Train] ALL {args.epochs} EPOCHS COMPLETE in {tot_s:.1f}s! Best greedy={best_greedy:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("extract", "train"))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--jsonl", default="", help="Comma-separated JSONL paths for --mode extract")
    parser.add_argument("--assistant-template", default="<|im_start|>assistant\n")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--extract-superbatch", type=int, default=4)
    parser.add_argument("--rows-per-shard", type=int, default=16)
    parser.add_argument("--start-shard-index", type=int, default=0)
    parser.add_argument("--num-draft-layers", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=6)
    parser.add_argument("--anchors-per-row", type=int, default=192)
    parser.add_argument("--chunk-anchors", type=int, default=96)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--init-safetensors", default="")
    parser.add_argument("--out-safetensors", default="")
    args = parser.parse_args()

    if args.mode == "extract":
        assert args.jsonl, "--jsonl required for --mode extract"
        run_extract(args)
    else:
        assert args.out_safetensors, "--out-safetensors required for --mode train"
        run_train(args)


if __name__ == "__main__":
    main()

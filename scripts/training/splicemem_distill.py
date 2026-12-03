#!/usr/bin/env python3
"""
SpliceMem Full-Attention-to-SpliceMem Self-Distillation + Replay-Anchored LoRA Trainer for Muse-Glimmer-30B.

Runs cleanly inside halo:blackwell-1.3.0 with zero extra packages!
Architecture-specific innovation:
  - Exploits Muse-Glimmer-30B's 13 literal NoPE global layers ({3,7,...,51}, rope_theta=0) +
    self_attn.gate_proj sigmoid attention output gates.
  - Student pass (LoRA ON): Exact Gate-A dual attention mask (global NoPE sees prefix + all independently-
    encoded blocks + causal query/completion; sliding RoPE sees prefix + isolated blocks + causal query/completion
    with restarted per-block position_ids) + dynamic random block-order permutation on every sample!
  - Teacher pass (frozen base via PEFT disable_adapter(), zero extra GPU memory!): Standard Full Causal
    Attention (sliding_window=2048, monotonic position_ids) on the exact same sequence.
  - Objective:
      * SpliceMem rows (70%): L = L_sft(student) + beta(step) * ReverseKL(student || full_attn_teacher)
      * Replay rows    (30%): L = L_sft(student) + alpha      * ReverseKL(student || base_ref)
  - Chunked completion-only MuseHeadTransform projection (lm_head * output_multiplier + 20*tanh(z/20))
    so peak VRAM stays ~70-76 GiB on a single 96 GiB RTX PRO 6000 Blackwell GPU.
  - Tracks EVERY optimizer step to <output_dir>/metrics.jsonl + stdout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from transformers import AutoModelForImageTextToText, AutoTokenizer

MODEL_ID = "meta-models/Muse-Glimmer-30B"
REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"

LORA_TARGET_WITH_GATE = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj|gate_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
LORA_TARGET_NO_GATE = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def build_splice_masks(
    p_len: int,
    block_lens: List[int],
    qc_len: int,
    sliding_window: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Gate-A verified SpliceMem dual mask + per-block restarted position_ids."""
    total = p_len + sum(block_lens) + qc_len
    neg_inf = torch.finfo(dtype).min
    m_global = torch.full((1, 1, total, total), neg_inf, device=device, dtype=dtype)
    m_local = torch.full((1, 1, total, total), neg_inf, device=device, dtype=dtype)
    pos = torch.zeros((1, total), device=device, dtype=torch.long)

    # Prefix [0 : p_len]
    tri_p = torch.tril(torch.ones((p_len, p_len), device=device, dtype=torch.bool))
    m_global[0, 0, :p_len, :p_len].masked_fill_(tri_p, 0.0)
    m_local[0, 0, :p_len, :p_len].masked_fill_(tri_p, 0.0)
    pos[0, :p_len] = torch.arange(p_len, device=device)

    # Blocks (isolated from each other; restarted position_ids starting at p_len)
    cur = p_len
    for blen in block_lens:
        end = cur + blen
        tri_b = torch.tril(torch.ones((blen, blen), device=device, dtype=torch.bool))
        m_global[0, 0, cur:end, :p_len] = 0.0
        m_global[0, 0, cur:end, cur:end].masked_fill_(tri_b, 0.0)

        pos[0, cur:end] = torch.arange(p_len, p_len + blen, device=device)
        rows = torch.arange(blen, device=device).unsqueeze(1)
        cols_p = torch.arange(p_len, device=device).unsqueeze(0)
        m_local[0, 0, cur:end, :p_len].masked_fill_(((p_len + rows) - cols_p) < sliding_window, 0.0)
        cols_b = torch.arange(blen, device=device).unsqueeze(0)
        m_local[0, 0, cur:end, cur:end].masked_fill_(tri_b & ((rows - cols_b) < sliding_window), 0.0)
        cur = end

    # Query + Completion [cur : total]
    q_start = cur
    tri_q = torch.tril(torch.ones((qc_len, qc_len), device=device, dtype=torch.bool))
    m_global[0, 0, q_start:total, :q_start] = 0.0
    m_global[0, 0, q_start:total, q_start:total].masked_fill_(tri_q, 0.0)

    pos[0, q_start:total] = torch.arange(p_len, p_len + qc_len, device=device)
    rows_q = torch.arange(qc_len, device=device).unsqueeze(1)
    cols_p = torch.arange(p_len, device=device).unsqueeze(0)
    m_local[0, 0, q_start:total, :p_len].masked_fill_(((p_len + rows_q) - cols_p) < sliding_window, 0.0)
    cols_q = torch.arange(qc_len, device=device).unsqueeze(0)
    m_local[0, 0, q_start:total, q_start:total].masked_fill_(tri_q & ((rows_q - cols_q) < sliding_window), 0.0)

    return {"full_attention": m_global, "sliding_attention": m_local}, pos


def build_full_causal_masks(
    seq_len: int, sliding_window: int, device: torch.device, dtype: torch.dtype
) -> Dict[str, torch.Tensor]:
    neg_inf = torch.finfo(dtype).min
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    m_global = torch.full((1, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    m_global[0, 0].masked_fill_(diff >= 0, 0.0)
    m_local = torch.full((1, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    m_local[0, 0].masked_fill_((diff >= 0) & (diff < sliding_window), 0.0)
    return {"full_attention": m_global, "sliding_attention": m_local}


def build_splice_flex_masks(
    p_len: int,
    block_lens: List[int],
    qc_len: int,
    sliding_window: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Bit-exact PyTorch FlexAttention BlockMask equivalent of Gate-A SpliceMem dual mask."""
    from torch.nn.attention.flex_attention import create_block_mask

    total = p_len + sum(block_lens) + qc_len
    block_id_list = [0] * p_len
    pos_list = list(range(p_len))
    for bi, blen in enumerate(block_lens, start=1):
        block_id_list.extend([bi] * blen)
        pos_list.extend(range(p_len, p_len + blen))
    q_bid = len(block_lens) + 1
    block_id_list.extend([q_bid] * qc_len)
    pos_list.extend(range(p_len, p_len + qc_len))

    block_id = torch.tensor(block_id_list, device=device, dtype=torch.int32)
    pos_1d = torch.tensor(pos_list, device=device, dtype=torch.int32)
    pos = pos_1d.to(torch.long).unsqueeze(0)

    def global_mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (
            (block_id[kv_idx] == 0)
            | (block_id[q_idx] == block_id[kv_idx])
            | (block_id[q_idx] == q_bid)
        )

    def local_mask_mod(b, h, q_idx, kv_idx):
        return (
            (q_idx >= kv_idx)
            & ((pos_1d[q_idx] - pos_1d[kv_idx]) < sliding_window)
            & ((block_id[kv_idx] == 0) | (block_id[q_idx] == block_id[kv_idx]))
        )

    bm_global = create_block_mask(global_mask_mod, B=1, H=None, Q_LEN=total, KV_LEN=total, device=device)
    bm_local = create_block_mask(local_mask_mod, B=1, H=None, Q_LEN=total, KV_LEN=total, device=device)
    return {"full_attention": bm_global, "sliding_attention": bm_local}, pos


def build_full_flex_masks(seq_len: int, sliding_window: int, device: torch.device) -> Dict[str, Any]:
    """Bit-exact FlexAttention BlockMask for standard Full Causal + Sliding Window (zero dense 4D tensor)."""
    from torch.nn.attention.flex_attention import create_block_mask

    def causal_mod(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    def swa_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < sliding_window)

    bm_g = create_block_mask(causal_mod, B=1, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
    bm_l = create_block_mask(swa_mod, B=1, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
    return {"full_attention": bm_g, "sliding_attention": bm_l}


def register_splicemem_flex_attention() -> None:
    """Register zero-recompile dynamic compiled FlexAttention (score_mod=None) into Transformers."""
    from torch.nn.attention.flex_attention import flex_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    torch._dynamo.config.cache_size_limit = 64
    compiled_flex = torch.compile(flex_attention, dynamic=True)

    def splicemem_flex_forward(module, query, key, value, attention_mask, scaling=None, **kwargs):
        if query.shape[2] <= 256:
            out = F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True, scale=scaling)
            return out.transpose(1, 2).contiguous(), None
        out = compiled_flex(
            query,
            key,
            value,
            score_mod=None,
            block_mask=attention_mask,
            enable_gqa=True,
            scale=scaling,
        )
        return out.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS.register("splicemem_flex", splicemem_flex_forward)


def approx_row_len(row: Dict[str, Any]) -> int:
    if row.get("train_branch", "splicemem") == "splicemem":
        return (
            len(row.get("prefix", ""))
            + sum(len(b) for b in (row.get("blocks") or []))
            + len(row.get("question", ""))
            + len(row.get("raw_completion", ""))
        )
    if row.get("prompt"):
        return len(row.get("prompt", "")) + len(row.get("raw_completion", ""))
    return sum(len(str(m.get("content", ""))) + len(str(m.get("reasoning_content", ""))) for m in (row.get("messages") or []))


def render_replay_pair(row: Dict[str, Any]) -> Tuple[str, str]:
    """Return (prompt_str, completion_str_with_eot) in exact Muse-Glimmer format."""
    effort = row.get("effort") or row.get("reasoning_effort") or "medium"
    if row.get("prompt") and row.get("raw_completion"):
        sys_block = f'Reasoning strength: {effort}.\n# Valid recipients: "self", "user".'
        prompt = (
            "<|begin_of_text|>"
            f"<|start|>system<|message|>{sys_block}<|eot|>"
            f"<|start|>user<|message|>{row['prompt']}<|eot|>"
            "<|start|>assistant"
        )
        comp = row["raw_completion"]
        if not comp.endswith(("<|eot|>", "<|end_of_text|>")):
            comp = comp + "<|eot|>"
        return prompt, comp

    msgs = row.get("messages") or []
    user_msg = ""
    asst_reas = ""
    asst_ans = ""
    for m in msgs:
        if m.get("role") == "user":
            user_msg = m.get("content", "")
        elif m.get("role") == "assistant":
            asst_reas = m.get("reasoning_content", "") or ""
            asst_ans = m.get("content", "") or ""
    sys_block = f'Reasoning strength: {effort}.\n# Valid recipients: "self", "user".'
    prompt = (
        "<|begin_of_text|>"
        f"<|start|>system<|message|>{sys_block}<|eot|>"
        f"<|start|>user<|message|>{user_msg}<|eot|>"
        "<|start|>assistant"
    )
    if asst_reas.strip():
        comp = f" to=self<|message|>{asst_reas}<|eom|><|start|>assistant to=user<|message|>{asst_ans}<|eot|>"
    else:
        comp = f" to=user<|message|>{asst_ans}<|eot|>"
    return prompt, comp


def chunked_sft_and_rkl(
    lm_head: torch.nn.Module,
    h_stu: torch.Tensor,
    h_tea: Optional[torch.Tensor],
    targets: torch.Tensor,
    output_multiplier: float,
    softcap: float,
    chunk_size: int = 64,
    exclude_last_eos_from_kl: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Exact MuseHeadTransform projection over ONLY supervised completion tokens [N, H] in chunks of 64.
    When h_tea is None, skips teacher projection & Reverse-KL (fast pure-SFT ablation path).
    Returns (sft_loss, reverse_kl_loss, token_acc).
    """
    n_tok = h_stu.shape[0]
    sft_sum = torch.zeros((), device=h_stu.device, dtype=torch.float32)
    kl_sum = torch.zeros((), device=h_stu.device, dtype=torch.float32)
    kl_count = 0
    correct = 0

    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        hs = h_stu[start:end]
        tgt = targets[start:end]

        zs = lm_head(hs).float() * output_multiplier
        zs = softcap * torch.tanh(zs / softcap)

        sft_chunk = F.cross_entropy(zs, tgt, reduction="sum")
        sft_sum = sft_sum + sft_chunk

        with torch.no_grad():
            correct += int((zs.argmax(dim=-1) == tgt).sum().item())

        if h_tea is not None:
            ht = h_tea[start:end]
            with torch.no_grad():
                zt = lm_head(ht).float() * output_multiplier
                zt = softcap * torch.tanh(zt / softcap)
                log_pt = F.log_softmax(zt, dim=-1)
            log_ps = F.log_softmax(zs, dim=-1)
            ps = log_ps.exp()
            rkl_vec = (ps * (log_ps - log_pt)).sum(dim=-1)
            if exclude_last_eos_from_kl and end == n_tok and rkl_vec.shape[0] > 1:
                rkl_vec = rkl_vec[:-1]
            kl_sum = kl_sum + rkl_vec.sum()
            kl_count += rkl_vec.shape[0]

    sft_loss = sft_sum / max(1, n_tok)
    rkl_loss = (kl_sum / max(1, kl_count)) if h_tea is not None else torch.zeros((), device=h_stu.device, dtype=torch.float32)
    acc = correct / max(1, n_tok)
    return sft_loss, rkl_loss, acc


def main() -> None:
    parser = argparse.ArgumentParser(description="#3 SpliceMem Full-to-Splice Self-Distillation LoRA Trainer")
    parser.add_argument("--data", type=str, required=True, help="Path to train_balanced_mix.jsonl")
    parser.add_argument("--output-dir", type=str, required=True, help="Checkpoint & metrics output dir")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--opd-beta", type=float, default=1.0)
    parser.add_argument("--opd-warmup-steps", type=int, default=10)
    parser.add_argument("--ref-kl-coef", type=float, default=0.2)
    parser.add_argument("--max-seq-len", type=int, default=5600)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-gate-proj", action="store_true", help="Exclude self_attn.gate_proj from LoRA (Halo default regex)")
    parser.add_argument("--no-perm-aug", action="store_true", help="Disable dynamic block-order permutation augmentation")
    parser.add_argument("--no-replay", action="store_true", help="Filter dataset to splicemem branch only (no replay)")
    parser.add_argument("--rescue-opd-scale", type=float, default=0.25, help="Scale OPD beta on muse_spark_open_* rows so base Glimmer doesn't pull back toward mistakes")
    parser.add_argument("--concise-opd-scale", type=float, default=1.0, help="Scale OPD beta on concise_compressed or Hotpot/MuSiQue rows (0.0 removes Full verbosity ceiling)")
    parser.add_argument("--attn-impl", type=str, default="splicemem_flex", choices=["splicemem_flex", "flex_attention", "sdpa"])
    parser.add_argument("--resume-lora", type=str, default="", help="Optional PEFT adapter checkpoint to resume from")
    parser.add_argument("--start-step", type=int, default=0, help="Optimizer step already completed when resuming")
    parser.add_argument("--chunk-size", type=int, default=256, help="Chunk size for lm_head projection")
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}")

    out_dir = pathlib.Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    metrics_path = out_dir / "metrics.jsonl"

    random.seed(args.seed + rank * 9973)
    torch.manual_seed(args.seed + rank * 9973)
    rng = random.Random(args.seed + rank * 9973)

    if is_main:
        print(
            f"Loading {MODEL_ID} ({REV}) in bf16 + {args.attn_impl} | world_size={world_size} "
            f"gate_proj={not args.no_gate_proj} perm_aug={not args.no_perm_aug} replay={not args.no_replay} "
            f"opd_beta={args.opd_beta} ref_kl={args.ref_kl_coef} resume={args.resume_lora or 'none'} start={args.start_step}",
            flush=True,
        )
    t_load = time.perf_counter()
    if args.attn_impl == "splicemem_flex":
        register_splicemem_flex_attention()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REV, local_files_only=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=REV,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_impl,
        device_map={"": f"cuda:{local_rank}"},
        local_files_only=True,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.resume_lora:
        model = PeftModel.from_pretrained(base_model, args.resume_lora, is_trainable=True)
    else:
        target_regex = LORA_TARGET_NO_GATE if args.no_gate_proj else LORA_TARGET_WITH_GATE
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_regex,
        )
        model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()

    # Verify parameter targeting (0 vision_tower params; gate_proj matches flag!)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    vision_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "vision" in n)
    gate_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and "self_attn.gate_proj" in n)
    if world_size > 1:
        for p in trainable_params:
            dist.broadcast(p.data, src=0)
        dist.barrier()
    if is_main:
        print(
            f"Loaded in {time.perf_counter() - t_load:.1f}s | trainable={trainable_count/1e6:.2f}M / {total_params/1e9:.2f}B "
            f"({100*trainable_count/total_params:.2f}%) | self_attn.gate_proj={gate_trainable/1e6:.2f}M | vision_trainable={vision_trainable}",
            flush=True,
        )
    assert vision_trainable == 0, f"Unexpected vision trainable params: {vision_trainable}"
    if args.no_gate_proj:
        assert gate_trainable == 0, f"Expected 0 self_attn.gate_proj params with --no-gate-proj, got {gate_trainable}"
    else:
        assert gate_trainable > 0, "self_attn.gate_proj was NOT targeted by LoRA!"

    # Access inner language_model and lm_head cleanly through PEFT wrapper
    base_unwrapped = model.get_base_model()
    lm = base_unwrapped.model.language_model
    lm_head = base_unwrapped.lm_head
    sw = lm.config.sliding_window
    out_mult = lm.config.output_multiplier
    softcap = lm.config.final_logit_softcapping

    rows = [json.loads(l) for l in pathlib.Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.no_replay:
        rows = [r for r in rows if r.get("train_branch", "splicemem") == "splicemem"]
    if is_main:
        print(f"Loaded {len(rows)} training rows from {args.data} (world_size={world_size})", flush=True)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, fused=True)

    def get_lr(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * float(step_idx + 1) / max(1, args.warmup_steps)
        prog = (step_idx - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Snapshot initial gate_proj lora_B norm to confirm real updates
    gate_b_params = [p for n, p in model.named_parameters() if "self_attn.gate_proj" in n and "lora_B" in n]

    # Length-bucketed DDP sampler: match branch + sequence length across all ranks per microbatch
    sp_indices = [i for i, r in enumerate(rows) if r.get("train_branch", "splicemem") == "splicemem"]
    rp_indices = [i for i, r in enumerate(rows) if r.get("train_branch", "splicemem") != "splicemem"]
    sp_indices.sort(key=lambda i: approx_row_len(rows[i]))
    rp_indices.sort(key=lambda i: approx_row_len(rows[i]))

    base_groups: List[List[int]] = []
    for bucket in (sp_indices, rp_indices):
        n_full_g = len(bucket) // world_size
        for g in range(n_full_g):
            base_groups.append(bucket[g * world_size : (g + 1) * world_size])

    epoch_num = 0
    row_cursor = 0

    def make_epoch_order(ep: int) -> List[int]:
        g_order = list(range(len(base_groups)))
        random.Random(args.seed + args.start_step * 17 + ep * 997).shuffle(g_order)
        return [base_groups[gi][rank] for gi in g_order]

    order = make_epoch_order(epoch_num)

    def next_row() -> Dict[str, Any]:
        nonlocal row_cursor, epoch_num, order
        if row_cursor >= len(order):
            epoch_num += 1
            order = make_epoch_order(epoch_num)
            row_cursor = 0
        r = rows[order[row_cursor]]
        row_cursor += 1
        return r

    model.train()
    t_train_start = time.perf_counter()

    for opt_step in range(args.start_step + 1, args.max_steps + 1):
        t_step = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)

        lr_now = get_lr(opt_step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        beta_now = args.opd_beta * min(1.0, opt_step / max(1, args.opd_warmup_steps))

        acc_loss = 0.0
        acc_sft = 0.0
        acc_opd = 0.0
        acc_ref = 0.0
        acc_tok_acc = 0.0
        splice_sfts: List[float] = []
        replay_sfts: List[float] = []
        seq_lens: List[int] = []
        n_splice = 0
        n_replay = 0

        micro_done = 0
        guard = 0
        while micro_done < args.grad_accum and guard < args.grad_accum * 8:
            guard += 1
            row = next_row()
            branch = row.get("train_branch", "splicemem")

            if branch == "splicemem":
                blocks = list(row["blocks"])
                if not args.no_perm_aug:
                    rng.shuffle(blocks)  # Dynamic order-free permutation augmentation!
                prefix_ids = tok(row["prefix"], return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                b_ids_list = [tok(b, return_tensors="pt", add_special_tokens=False).input_ids.to(device) for b in blocks]
                q_txt = f"\nQuestion: {row['question']}<|eot|><|start|>assistant"
                q_ids = tok(q_txt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                comp_txt = row["raw_completion"]
                if not comp_txt.endswith(("<|eot|>", "<|end_of_text|>")):
                    comp_txt = comp_txt + "<|eot|>"
                c_ids = tok(comp_txt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)

                p_len = prefix_ids.shape[1]
                b_lens = [x.shape[1] for x in b_ids_list]
                q_len = q_ids.shape[1]
                c_len = c_ids.shape[1]
                total_len = p_len + sum(b_lens) + q_len + c_len
                if c_len < 4 or total_len > args.max_seq_len:
                    continue

                full_ids = torch.cat([prefix_ids] + b_ids_list + [q_ids, c_ids], dim=1)
                use_flex = args.attn_impl in ("splicemem_flex", "flex_attention")
                if use_flex:
                    stu_masks, stu_pos = build_splice_flex_masks(p_len, b_lens, q_len + c_len, sw, device)
                else:
                    stu_masks, stu_pos = build_splice_masks(p_len, b_lens, q_len + c_len, sw, device, torch.bfloat16)

                comp_start = p_len + sum(b_lens) + q_len
                targets = full_ids[0, comp_start:total_len]

                # Teacher pass (Full Causal Attention, frozen base via disable_adapter()) — skipped if eff_beta == 0!
                is_spark_teacher = str(row.get("teacher_source", "")).startswith("muse_spark_open")
                is_concise_mh = bool(row.get("concise_compressed")) or row.get("pillar") in ("real_hotpot_multihop", "real_musique_multihop")
                if is_concise_mh and args.concise_opd_scale != 1.0:
                    eff_beta = beta_now * args.concise_opd_scale
                elif is_spark_teacher:
                    eff_beta = beta_now * args.rescue_opd_scale
                else:
                    eff_beta = beta_now
                h_tea = None
                if eff_beta > 0.0:
                    if args.attn_impl == "splicemem_flex":
                        tea_masks = build_full_flex_masks(total_len, sw, device)
                    elif args.attn_impl == "flex_attention":
                        tea_masks = None
                    else:
                        tea_masks = build_full_causal_masks(total_len, sw, device, torch.bfloat16)
                    tea_pos = torch.arange(total_len, device=device).unsqueeze(0)
                    with model.disable_adapter(), torch.no_grad():
                        tea_out = lm(input_ids=full_ids, attention_mask=tea_masks, position_ids=tea_pos, use_cache=False)
                        h_tea = tea_out.last_hidden_state[0, comp_start - 1 : total_len - 1].detach()
                    del tea_out, tea_masks, tea_pos

                # Student pass (SpliceMem dual mask + restarted per-block pos, LoRA ON)
                stu_out = lm(input_ids=full_ids, attention_mask=stu_masks, position_ids=stu_pos, use_cache=False)
                h_stu = stu_out.last_hidden_state[0, comp_start - 1 : total_len - 1]
                del stu_out, stu_masks, stu_pos

                sft_loss, opd_loss, t_acc = chunked_sft_and_rkl(
                    lm_head, h_stu, h_tea, targets, out_mult, softcap, chunk_size=args.chunk_size, exclude_last_eos_from_kl=True
                )
                micro_loss = (sft_loss + eff_beta * opd_loss) / args.grad_accum
                micro_loss.backward()

                acc_loss += float((sft_loss + eff_beta * opd_loss).detach().item())
                acc_sft += float(sft_loss.detach().item())
                acc_opd += float(opd_loss.detach().item())
                acc_tok_acc += t_acc
                splice_sfts.append(float(sft_loss.detach().item()))
                seq_lens.append(total_len)
                n_splice += 1
                micro_done += 1
                del h_stu, h_tea, full_ids, targets, sft_loss, opd_loss, micro_loss
                if total_len > 6500:
                    torch.cuda.empty_cache()
            else:
                prompt_txt, comp_txt = render_replay_pair(row)
                p_ids = tok(prompt_txt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                c_ids = tok(comp_txt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
                p_len = p_ids.shape[1]
                c_len = c_ids.shape[1]
                total_len = p_len + c_len
                if c_len < 4 or total_len > args.max_seq_len:
                    continue

                full_ids = torch.cat([p_ids, c_ids], dim=1)
                if args.attn_impl == "splicemem_flex":
                    causal_masks = build_full_flex_masks(total_len, sw, device)
                elif args.attn_impl == "flex_attention":
                    causal_masks = None
                else:
                    causal_masks = build_full_causal_masks(total_len, sw, device, torch.bfloat16)
                pos_ids = torch.arange(total_len, device=device).unsqueeze(0)
                targets = full_ids[0, p_len:total_len]

                h_ref = None
                if args.ref_kl_coef > 0.0:
                    with model.disable_adapter(), torch.no_grad():
                        ref_out = lm(input_ids=full_ids, attention_mask=causal_masks, position_ids=pos_ids, use_cache=False)
                        h_ref = ref_out.last_hidden_state[0, p_len - 1 : total_len - 1].detach()
                    del ref_out

                stu_out = lm(input_ids=full_ids, attention_mask=causal_masks, position_ids=pos_ids, use_cache=False)
                h_stu = stu_out.last_hidden_state[0, p_len - 1 : total_len - 1]
                del stu_out, causal_masks, pos_ids

                sft_loss, ref_kl, t_acc = chunked_sft_and_rkl(
                    lm_head, h_stu, h_ref, targets, out_mult, softcap, chunk_size=args.chunk_size, exclude_last_eos_from_kl=False
                )
                micro_loss = (sft_loss + args.ref_kl_coef * ref_kl) / args.grad_accum
                micro_loss.backward()

                acc_loss += float((sft_loss + args.ref_kl_coef * ref_kl).detach().item())
                acc_sft += float(sft_loss.detach().item())
                acc_ref += float(ref_kl.detach().item())
                acc_tok_acc += t_acc
                replay_sfts.append(float(sft_loss.detach().item()))
                seq_lens.append(total_len)
                n_replay += 1
                micro_done += 1
                del h_stu, h_ref, full_ids, targets, sft_loss, ref_kl, micro_loss
                if total_len > 6500:
                    torch.cuda.empty_cache()

        if world_size > 1:
            grads = []
            for p in trainable_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
                grads.append(p.grad)
            flat = _flatten_dense_tensors(grads)
            dist.all_reduce(flat, op=dist.ReduceOp.AVG)
            for g, ug in zip(grads, _unflatten_dense_tensors(flat, grads)):
                g.copy_(ug)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        optimizer.step()
        torch.cuda.synchronize(device)

        dt = time.perf_counter() - t_step
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        gate_b_norm = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in gate_b_params)) if gate_b_params else 0.0

        rec = {
            "step": opt_step,
            "max_steps": args.max_steps,
            "world_size": world_size,
            "loss_total": round(acc_loss / max(1, micro_done), 4),
            "loss_sft": round(acc_sft / max(1, micro_done), 4),
            "loss_opd": round(acc_opd / max(1, n_splice), 4) if (n_splice and beta_now > 0.0) else None,
            "loss_ref_kl": round(acc_ref / max(1, n_replay), 4) if (n_replay and args.ref_kl_coef > 0.0) else None,
            "splice_sft": round(sum(splice_sfts) / len(splice_sfts), 4) if splice_sfts else None,
            "replay_sft": round(sum(replay_sfts) / len(replay_sfts), 4) if replay_sfts else None,
            "token_acc": round(100.0 * acc_tok_acc / max(1, micro_done), 2),
            "grad_norm": round(grad_norm, 4),
            "gate_proj_loraB_norm": round(gate_b_norm, 5),
            "lr": round(lr_now, 8),
            "beta": round(beta_now, 3),
            "n_splice": n_splice,
            "n_replay": n_replay,
            "avg_seq_len": round(sum(seq_lens) / max(1, len(seq_lens)), 1),
            "peak_vram_gb": round(peak_gb, 2),
            "step_time_s": round(dt, 2),
            "elapsed_s": round(time.perf_counter() - t_train_start, 1),
        }
        if is_main:
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

            print(
                f"[step {opt_step:3d}/{args.max_steps}] loss={rec['loss_total']:.4f} sft={rec['loss_sft']:.4f} "
                f"opd={rec['loss_opd'] if rec['loss_opd'] is not None else -1:.4f} "
                f"ref={rec['loss_ref_kl'] if rec['loss_ref_kl'] is not None else -1:.4f} | "
                f"acc={rec['token_acc']:.1f}% gnorm={rec['grad_norm']:.3f} gateB={rec['gate_proj_loraB_norm']:.4f} | "
                f"sp/rep={n_splice}/{n_replay} seq={rec['avg_seq_len']:.0f} vram={peak_gb:.1f}G dt={dt:.1f}s",
                flush=True,
            )

        if not math.isfinite(rec["loss_total"]) or not math.isfinite(rec["grad_norm"]):
            raise RuntimeError(f"Non-finite loss or grad_norm at step {opt_step}: {rec}")

        if args.save_every > 0 and opt_step % args.save_every == 0 and opt_step < args.max_steps:
            if world_size > 1:
                dist.barrier()
            if is_main:
                ckpt = out_dir / f"step_{opt_step:03d}"
                model.save_pretrained(ckpt)
                print(f"Saved checkpoint -> {ckpt}", flush=True)
            if world_size > 1:
                dist.barrier()

    if world_size > 1:
        dist.barrier()
    if is_main:
        final_dir = out_dir / "final"
        model.save_pretrained(final_dir)
        print(f"=== TRAINING COMPLETE ({args.max_steps} steps in {time.perf_counter() - t_train_start:.1f}s) -> {final_dir} ===", flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

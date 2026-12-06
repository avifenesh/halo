"""Zero-recompile FlexAttention BlockMask kernels for native Halo 1.3.0 SpliceMem training."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

_REGISTERED = False


def register_splicemem_flex() -> str:
    """Idempotently register ``splicemem_flex`` in Transformers' ``ALL_ATTENTION_FUNCTIONS``.

    Uses ``torch.compile(flex_attention, dynamic=True)`` with ``score_mod=None`` so PyTorch 2.11 compiles once
    across variable sequence lengths without triggering Transformers 5.24's per-call closure recompile fallback.
    Falls back cleanly to native SDPA for short sequences (<=256), vision tower calls, or tensor masks.
    """
    global _REGISTERED
    if _REGISTERED:
        return "splicemem_flex"

    from torch.nn.attention.flex_attention import BlockMask, flex_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
    compiled_flex = torch.compile(flex_attention, dynamic=True)

    def splicemem_flex_forward(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Any,
        scaling: float | None = None,
        dropout: float = 0.0,
        **kwargs,
    ):
        if isinstance(attention_mask, BlockMask):
            out = compiled_flex(
                query,
                key,
                value,
                score_mod=None,
                block_mask=attention_mask,
                enable_gqa=True,
                scale=scaling,
                kernel_options={"FORCE_USE_FLEX_ATTENTION": True},
            )
            return out.transpose(1, 2).contiguous(), None

        is_causal = attention_mask is None and query.shape[2] == key.shape[2] and query.shape[2] > 1
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask if isinstance(attention_mask, torch.Tensor) else None,
            dropout_p=dropout if module.training else 0.0,
            is_causal=is_causal,
            enable_gqa=True,
            scale=scaling,
        )
        return out.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS.register("splicemem_flex", splicemem_flex_forward)
    _REGISTERED = True
    return "splicemem_flex"


def build_position_ids_splice(
    prefix_len: int, block_lens: Sequence[int], total_len: int, l1_len: int = 0
) -> list[int]:
    """Restarted per-block RoPE position IDs for independent L2 blocks + continuous RoPE for optional L1 + query/answer."""
    pos = list(range(prefix_len))
    for bl in block_lens:
        pos.extend(range(prefix_len, prefix_len + int(bl)))
    rem = total_len - len(pos)
    if rem > 0:
        # Both L1 zoomed blocks (if l1_len > 0) and query+answer share contiguous RoPE starting at prefix_len.
        pos.extend(range(prefix_len, prefix_len + rem))
    return pos[:total_len]


def build_splice_flex_masks(
    prefix_len: int,
    block_lens: Sequence[int],
    total_len: int,
    sw: int,
    device: torch.device,
    l1_len: int = 0,
) -> dict[str, Any]:
    """Exact SpliceMem FlexAttention dual BlockMasks (Pure 13L-NoPE when l1_len=0; Mixed-Tier Residual-L2 when l1_len>0):
    - ``full_attention`` (13 Global-NoPE layers):
      * L2 blocks (`block_id in 1..N_l2`): causal within prefix + own block (independent prefill).
      * Optional L1 zoomed blocks (`l1_bid`, length `l1_len`): causal within prefix + L1 (matching Full-52L L1 prefill).
      * Query+answer (`q_bid`): attends to prefix + ALL L2 blocks + ALL L1 blocks + causal query+answer.
    - ``sliding_attention`` (39 Local-SWA layers):
      * L2 blocks: causal within `sw` on prefix + own block (zero L2 block SWA KV exposed to L1 or query).
      * L1 blocks + query+answer: contiguous causal SWA within `sw` across prefix + L1 + query+answer.
    """
    from torch.nn.attention.flex_attention import create_block_mask

    block_id_list = [0] * prefix_len
    pos_list = list(range(prefix_len))
    for bi, blen in enumerate(block_lens, start=1):
        b = int(blen)
        block_id_list.extend([bi] * b)
        pos_list.extend(range(prefix_len, prefix_len + b))
    l1_l = max(0, int(l1_len))
    if l1_l > 0:
        l1_bid = len(block_lens) + 1
        q_bid = len(block_lens) + 2
        block_id_list.extend([l1_bid] * l1_l)
        pos_list.extend(range(prefix_len, prefix_len + l1_l))
        qc_len = max(0, total_len - len(block_id_list))
        block_id_list.extend([q_bid] * qc_len)
        pos_list.extend(range(prefix_len + l1_l, prefix_len + l1_l + qc_len))
    else:
        l1_bid = -1
        q_bid = len(block_lens) + 1
        qc_len = max(0, total_len - len(block_id_list))
        block_id_list.extend([q_bid] * qc_len)
        pos_list.extend(range(prefix_len, prefix_len + qc_len))

    block_id = torch.tensor(block_id_list[:total_len], device=device, dtype=torch.int32)
    pos_1d = torch.tensor(pos_list[:total_len], device=device, dtype=torch.int32)

    # Short sequences (<=256) use tiny exact dense bool masks in native SDPA, avoiding Inductor's
    # flex_decoding dispatch on Q_LEN < 128 (which rejects GQA-16 training backward graphs).
    if total_len <= 256:
        idx = torch.arange(total_len, device=device, dtype=torch.int32)
        q_i, k_i = idx[:, None], idx[None, :]
        g_allow = (q_i >= k_i) & ((block_id[k_i] == 0) | (block_id[q_i] == block_id[k_i]) | (block_id[q_i] == q_bid))
        if l1_l > 0:
            l_same_or_l1q = (block_id[q_i] == block_id[k_i]) | ((block_id[q_i] == q_bid) & (block_id[k_i] == l1_bid))
        else:
            l_same_or_l1q = block_id[q_i] == block_id[k_i]
        l_allow = (q_i >= k_i) & ((pos_1d[q_i] - pos_1d[k_i]) < sw) & ((block_id[k_i] == 0) | l_same_or_l1q)
        return {
            "full_attention": g_allow[None, None],
            "sliding_attention": l_allow[None, None],
        }

    def g_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (
            (block_id[kv_idx] == 0) | (block_id[q_idx] == block_id[kv_idx]) | (block_id[q_idx] == q_bid)
        )

    if l1_l > 0:
        def l_mod(b, h, q_idx, kv_idx):
            return (
                (q_idx >= kv_idx)
                & ((pos_1d[q_idx] - pos_1d[kv_idx]) < sw)
                & (
                    (block_id[kv_idx] == 0)
                    | (block_id[q_idx] == block_id[kv_idx])
                    | ((block_id[q_idx] == q_bid) & (block_id[kv_idx] == l1_bid))
                )
            )
    else:
        def l_mod(b, h, q_idx, kv_idx):
            return (
                (q_idx >= kv_idx)
                & ((pos_1d[q_idx] - pos_1d[kv_idx]) < sw)
                & ((block_id[kv_idx] == 0) | (block_id[q_idx] == block_id[kv_idx]))
            )

    return {
        "full_attention": create_block_mask(g_mod, B=1, H=None, Q_LEN=total_len, KV_LEN=total_len, device=device),
        "sliding_attention": create_block_mask(l_mod, B=1, H=None, Q_LEN=total_len, KV_LEN=total_len, device=device),
    }


def build_full_flex_masks(seq_len: int, sw: int, device: torch.device) -> dict[str, Any]:
    """Standard Full 52-layer Causal + SWA masks for privileged teacher & replay rows.

    Uses ``None`` (native Flash/cuDNN causal SDPA) for full causal layers and for SWA layers whenever
    ``seq_len <= sw`` (bit-for-bit exact and immune to short-sequence FlexAttention dispatch).
    """
    if seq_len <= sw:
        return {
            "full_attention": None,
            "sliding_attention": None,
        }

    from torch.nn.attention.flex_attention import create_block_mask

    return {
        "full_attention": None,
        "sliding_attention": create_block_mask(
            lambda b, h, q, k: (q >= k) & ((q - k) < sw), B=1, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device
        ),
    }


def build_splicemem_batch_masks(
    meta: torch.Tensor,
    seq_len: int,
    sw: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert ``splicemem_meta`` ``[B, 2 + N_blk]`` into ``(student_masks, teacher_masks)`` on ``device``.

    ``meta[0]`` packs ``[is_splice, prefix_len, blk_len_0, ..., blk_len_{k-1}]`` (0-padded).
    """
    if meta.size(0) != 1:
        raise ValueError(
            f"HALO_SPLICEMEM=1 currently expects per_device_train_batch_size=1 (got B={meta.size(0)}); "
            "scale effective batch size with gradient_accumulation_steps."
        )
    row = meta[0].tolist()
    mode = int(row[0])
    teacher_masks = build_full_flex_masks(seq_len, sw, device)
    if mode == 0:
        return teacher_masks, teacher_masks
    prefix_len = int(row[1])
    if mode == 2:
        l1_len = int(row[2])
        block_lens = [int(x) for x in row[3:] if int(x) > 0]
        student_masks = build_splice_flex_masks(prefix_len, block_lens, seq_len, sw, device, l1_len=l1_len)
        return student_masks, teacher_masks
    block_lens = [int(x) for x in row[2:] if int(x) > 0]
    student_masks = build_splice_flex_masks(prefix_len, block_lens, seq_len, sw, device, l1_len=0)
    return student_masks, teacher_masks

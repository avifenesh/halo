"""Zero-KV Dual-State parallel block speculative drafter for hybrid Mamba/GDN + GQA trunks: reads the trunk's paired
recurrent states and frozen GQA KV caches directly with zero extra KV or SSM cache."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, at_least_fp32, logit_chunk_rows
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MtpAcceptance, score_drafts
from halo.models.mtp.head import MtpHeadChain, MtpLossSplit
from halo.models.mtp.spec import (
    DUAL_STATE_SUBMODULE,
    DualStatePair,
    MtpHeadSpec,
    MtpObjective,
    resolve_dual_state_pairs,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_MAX_BLOCK_SIZE = 16
_DEFAULT_DRAFT_WIDTH = 1024
_EXTRACTOR_CHUNK_SIZE = 64
_DPACE_SURVIVAL_FLOOR = 0.20
_FEEDBACK_SHORTLIST_K = 64
_BASE_LOSS_SHARE = 0.35


class DualStateBlockMetrics(NamedTuple):
    """Per-rank multi-slot speculative block sums across scored anchors on an evaluation forward."""

    slot_overlap_sums: torch.Tensor
    slot_greedy_sums: torch.Tensor
    slot_counts: torch.Tensor
    expected_tokens_tv_sum: torch.Tensor
    expected_tokens_greedy_sum: torch.Tensor
    anchor_count: torch.Tensor


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the leading ``rotary_dim = cos.shape[-1]`` channels of ``x: [..., head_dim]``."""
    rotary_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    rotated = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    return torch.cat((rotated, x_pass), dim=-1) if x_pass.shape[-1] > 0 else rotated


def _doc_isolated_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_ids: torch.Tensor,
    *,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Exact depthwise causal 1D convolution ``x: [B, L, C]`` with ``weight: [C, 1, K]`` or ``[C, K]`` that resets at
    packed document boundaries ``doc_ids: [B, L]``."""
    w = weight.squeeze(1) if weight.dim() == 3 else weight
    kernel_size = w.shape[-1]
    out = x * w[:, kernel_size - 1].to(x.dtype)
    for lag in range(1, kernel_size):
        if lag >= x.shape[1]:
            break
        same_doc = (doc_ids[:, lag:] == doc_ids[:, :-lag]).unsqueeze(-1)
        shifted = torch.where(same_doc, x[:, :-lag], torch.zeros_like(x[:, :-lag]))
        tap = shifted * w[:, kernel_size - 1 - lag].to(x.dtype)
        out = torch.cat((out[:, :lag], out[:, lag:] + tap), dim=1)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return F.silu(out) if apply_silu else out


def extract_mamba2_anchor_states(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    a_neg: torch.Tensor,
    b_ssm: torch.Tensor,
    *,
    dt_bias: torch.Tensor,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    dt_softplus: bool = True,
    anchors: torch.Tensor,
    doc_starts: torch.Tensor | None = None,
    chunk_size: int = _EXTRACTOR_CHUNK_SIZE,
) -> torch.Tensor:
    """Exact FP32 Mamba-2 recurrent states ``S_{a}`` at ``anchors: [B, M]``, respecting packed document resets
    ``doc_starts: [B, L]`` (True at token 0 of each document) with zero ``-inf`` subtractions.

    Shapes:
      ``hidden_states``: ``[B, L, H_m, D_m]``
      ``dt``: ``[B, L, H_m]``
      ``a_neg``: ``[H_m]`` (negative continuous decay ``-exp(A_log)``)
      ``b_ssm``: ``[B, L, N_g, N_ssm]``
      returns: ``[B, M, H_m, D_m, N_ssm]`` in ``torch.float32``.
    """
    batch, length, num_heads, head_dim = hidden_states.shape
    num_groups, state_size = b_ssm.shape[2:]
    heads_per_group = num_heads // num_groups

    with torch.autocast(hidden_states.device.type, enabled=False):
        dt_f = dt.float() + dt_bias.float()
        if dt_softplus:
            dt_f = F.softplus(dt_f)
        dt_f = torch.clamp(dt_f, min=dt_limit[0], max=dt_limit[1])

        a_bar = a_neg.float().view(1, 1, num_heads) * dt_f
        x_dt = hidden_states.float() * dt_f.unsqueeze(-1)
        b_f = b_ssm.float()

        if doc_starts is None:
            starts = torch.zeros((batch, length), dtype=torch.bool, device=hidden_states.device)
            starts[:, 0] = True
        else:
            starts = doc_starts.bool().clone()
            starts[:, 0] = True
        doc_ids = starts.long().cumsum(dim=1)

        c_len = min(chunk_size, max(1, length))
        pad_len = (c_len - (length % c_len)) % c_len
        if pad_len > 0:
            a_bar = F.pad(a_bar, (0, 0, 0, pad_len))
            x_dt = F.pad(x_dt, (0, 0, 0, 0, 0, pad_len))
            b_f = F.pad(b_f, (0, 0, 0, 0, 0, pad_len))
            starts = F.pad(starts, (0, pad_len), value=False)
            last_doc = doc_ids[:, -1:].expand(-1, pad_len)
            doc_ids = torch.cat((doc_ids, last_doc), dim=1)

        num_chunks = a_bar.shape[1] // c_len
        a_chunks = a_bar.view(batch, num_chunks, c_len, num_heads)
        x_chunks = x_dt.view(batch, num_chunks, c_len, num_groups, heads_per_group, head_dim)
        b_chunks = b_f.view(batch, num_chunks, c_len, num_groups, state_size)
        start_chunks = starts.view(batch, num_chunks, c_len)
        doc_chunks = doc_ids.view(batch, num_chunks, c_len)

        a_cumsum = torch.cumsum(a_chunks, dim=2)
        end_doc = doc_chunks[:, :, -1:]
        same_as_end = doc_chunks == end_doc
        end_diff = (a_cumsum[:, :, -1:, :] - a_cumsum).masked_fill(~same_as_end.unsqueeze(-1), 0.0)
        end_decay = torch.exp(end_diff) * same_as_end.unsqueeze(-1).float()

        x_end = x_chunks * end_decay.view(batch, num_chunks, c_len, num_groups, heads_per_group, 1)
        chunk_deltas = torch.einsum("bclgn,bclgqp->bcgqpn", b_chunks, x_end).reshape(
            batch, num_chunks, num_heads, head_dim, state_size
        )
        chunk_has_reset = start_chunks.any(dim=2)
        chunk_total_decay = torch.exp(a_cumsum[:, :, -1, :])

        chunk_end_states: list[torch.Tensor] = []
        prev_state = hidden_states.new_zeros((batch, num_heads, head_dim, state_size), dtype=torch.float32)
        for chunk_idx in range(num_chunks):
            reset_mask = chunk_has_reset[:, chunk_idx].view(batch, 1, 1, 1)
            carry = torch.where(
                reset_mask,
                torch.zeros_like(prev_state),
                prev_state * chunk_total_decay[:, chunk_idx].unsqueeze(-1).unsqueeze(-1),
            )
            prev_state = carry + chunk_deltas[:, chunk_idx]
            chunk_end_states.append(prev_state)
        all_end_states = torch.stack(chunk_end_states, dim=1)

        safe_anchors = anchors.clamp(0, length - 1)
        anchor_chunk = safe_anchors // c_len
        anchor_offset = safe_anchors % c_len
        num_anchors = safe_anchors.shape[1]
        batch_idx = torch.arange(batch, device=hidden_states.device).unsqueeze(1).expand(batch, num_anchors)

        prev_chunk_idx = (anchor_chunk - 1).clamp_min(0)
        prev_states = all_end_states[batch_idx, prev_chunk_idx]
        prev_states = torch.where((anchor_chunk > 0).view(batch, num_anchors, 1, 1, 1), prev_states, 0.0)
        prev_end_doc = torch.where(anchor_chunk > 0, doc_chunks[batch_idx, prev_chunk_idx, c_len - 1], -1)

        ac_cumsum = a_cumsum[batch_idx, anchor_chunk]
        ac_x = x_chunks[batch_idx, anchor_chunk]
        ac_b = b_chunks[batch_idx, anchor_chunk]
        ac_doc = doc_chunks[batch_idx, anchor_chunk]

        u_idx = anchor_offset.unsqueeze(-1)
        anchor_doc = ac_doc.gather(2, u_idx).squeeze(-1)
        a_at_u = ac_cumsum.gather(2, u_idx.unsqueeze(-1).expand(-1, -1, 1, num_heads))

        carry_valid = (anchor_chunk > 0) & (anchor_doc == prev_end_doc)
        carry_decay = torch.exp(a_at_u.squeeze(2).masked_fill(~carry_valid.unsqueeze(-1), 0.0))
        carry_term = prev_states * (carry_decay * carry_valid.unsqueeze(-1).float()).unsqueeze(-1).unsqueeze(-1)

        pos_grid = torch.arange(c_len, device=hidden_states.device).view(1, 1, c_len)
        valid_s = (pos_grid <= u_idx) & (ac_doc == anchor_doc.unsqueeze(-1))
        intra_diff = (a_at_u - ac_cumsum).masked_fill(~valid_s.unsqueeze(-1), 0.0)
        intra_decay = torch.exp(intra_diff) * valid_s.unsqueeze(-1).float()

        x_intra = ac_x * intra_decay.view(batch, num_anchors, c_len, num_groups, heads_per_group, 1)
        intra_term = torch.einsum("bmsgn,bmsgqp->bmgqpn", ac_b, x_intra).reshape(
            batch, num_anchors, num_heads, head_dim, state_size
        )
        return carry_term + intra_term


def _recurrent_geometry(text) -> tuple[int, int, int, int]:
    """``(num_heads, head_dim, state_size, num_groups)`` of ``text``'s recurrent Mamba-2 or GDN layers."""
    if getattr(text, "mamba_num_heads", None) is not None:
        num_heads = int(text.mamba_num_heads)
        head_dim = int(text.mamba_head_dim)
        state_size = int(text.ssm_state_size)
        num_groups = int(getattr(text, "n_groups", 1))
        return num_heads, head_dim, state_size, num_groups
    num_v_heads = int(getattr(text, "linear_num_value_heads", getattr(text, "num_attention_heads", 8)))
    num_k_heads = int(getattr(text, "linear_num_key_heads", num_v_heads))
    key_dim = int(getattr(text, "linear_key_head_dim", getattr(text, "head_dim", 64)))
    val_dim = int(getattr(text, "linear_value_head_dim", key_dim))
    return num_v_heads, val_dim, key_dim, num_k_heads


def _attention_geometry(text) -> tuple[int, int]:
    """``(num_kv_heads, head_dim)`` of ``text``'s full-attention GQA layers."""
    num_heads = int(text.num_attention_heads)
    num_kv_heads = int(getattr(text, "num_key_value_heads", num_heads))
    head_dim = int(getattr(text, "head_dim", None) or (text.hidden_size // num_heads))
    return num_kv_heads, head_dim


class _RecurrentStateReader(nn.Module):
    """Slot-conditioned reader over a trunk layer's constant-size Mamba-2 or GDN recurrent state ``S_a``."""

    def __init__(self, d_draft: int, num_heads: int, head_dim: int, state_size: int, num_groups: int, eps: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.state_size = state_size
        self.num_groups = num_groups
        self.heads_per_group = num_heads // num_groups
        self.pre_norm = _RMSNorm(d_draft, eps=eps)
        self.probe_proj = nn.Linear(d_draft, num_groups * state_size, bias=False)
        self.read_norm = _RMSNorm(num_heads * head_dim, eps=eps)
        self.out_proj = nn.Linear(num_heads * head_dim, d_draft, bias=False)
        self.gate = nn.Parameter(torch.ones(d_draft))

    def forward(self, h: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """``h: [B, M, K, d_draft]``, ``state: [B, M, H_m, D_m, N_ssm]`` -> residual delta ``[B, M, K, d_draft]``."""
        batch, num_anchors, block_size, _ = h.shape
        probe = self.probe_proj(self.pre_norm(h)).view(
            batch, num_anchors, block_size, self.num_groups, self.state_size
        )
        grouped_state = state.view(
            batch, num_anchors, self.num_groups, self.heads_per_group, self.head_dim, self.state_size
        )
        with torch.autocast(h.device.type, enabled=False):
            read = torch.einsum("bmkgn,bmgqpn->bmkgqp", probe.float(), grouped_state.float())
        flat = read.reshape(batch, num_anchors, block_size, self.num_heads * self.head_dim).to(h.dtype)
        delta = self.out_proj(self.read_norm(flat))
        return delta * torch.tanh(self.gate).to(h.dtype)


class _TargetKvCrossAttention(nn.Module):
    """Zero-copy GQA cross-attention reading a trunk attention layer's cached ``(K_ctx, V_ctx)`` directly."""

    def __init__(self, d_draft: int, num_kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        groups = max(1, round(d_draft / max(1, num_kv_heads * head_dim)))
        self.num_kv_heads = num_kv_heads
        self.num_q_heads = num_kv_heads * groups
        self.head_dim = head_dim
        self.pre_norm = _RMSNorm(d_draft, eps=eps)
        self.q_proj = nn.Linear(d_draft, self.num_q_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_q_heads * head_dim, d_draft, bias=False)
        self.gate = nn.Parameter(torch.ones(d_draft))

    def forward(
        self,
        h: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``h: [B, M, K, d_draft]``, ``k_ctx/v_ctx: [B, H_kv, L_ctx, D_h]``."""
        batch, num_anchors, block_size, _ = h.shape
        q_len = num_anchors * block_size
        q = self.q_proj(self.pre_norm(h)).view(batch, q_len, self.num_q_heads, self.head_dim).transpose(1, 2)
        if q_cos_sin is not None:
            cos, sin = q_cos_sin
            q = _apply_partial_rope(q, cos, sin)
        kv_dtype = q.dtype
        attended = F.scaled_dot_product_attention(
            q,
            k_ctx.to(kv_dtype),
            v_ctx.to(kv_dtype),
            attn_mask=attn_mask,
            is_causal=False,
            enable_gqa=self.num_q_heads != self.num_kv_heads,
        )
        merged = attended.transpose(1, 2).reshape(batch, num_anchors, block_size, self.num_q_heads * self.head_dim)
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)


class _BlockSelfAttention(nn.Module):
    """Causal ``K x K`` intra-block self-attention plus diagonal depth-causal adjacent-slot message ``j - 1 -> j``."""

    def __init__(self, d_draft: int, eps: float):
        super().__init__()
        head_dim = min(64, d_draft)
        while d_draft % head_dim != 0 and head_dim > 8:
            head_dim //= 2
        self.head_dim = head_dim
        self.num_heads = d_draft // head_dim
        self.pre_norm = _RMSNorm(d_draft, eps=eps)
        self.qkv_proj = nn.Linear(d_draft, 3 * d_draft, bias=False)
        self.o_proj = nn.Linear(d_draft, d_draft, bias=False)
        self.adj_proj = nn.Linear(d_draft, d_draft, bias=False)
        self.adj_gate = nn.Parameter(torch.ones(d_draft))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        batch, num_anchors, block_size, d_draft = h.shape
        normed = self.pre_norm(h)
        flat = normed.reshape(batch * num_anchors, block_size, d_draft)
        q, k, v = self.qkv_proj(flat).chunk(3, dim=-1)
        q = q.view(batch * num_anchors, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch * num_anchors, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch * num_anchors, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o_proj(attn.transpose(1, 2).reshape(batch, num_anchors, block_size, d_draft))
        if block_size > 1:
            prev_slot = F.pad(normed[:, :, :-1, :], (0, 0, 1, 0))
            out = out + self.adj_proj(prev_slot) * torch.tanh(self.adj_gate).to(h.dtype)
        return out


class _SwiGluMlp(nn.Module):
    def __init__(self, d_draft: int, intermediate_size: int, eps: float):
        super().__init__()
        self.pre_norm = _RMSNorm(d_draft, eps=eps)
        self.gate_up_proj = nn.Linear(d_draft, 2 * intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_draft, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(self.pre_norm(h)).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _TokenFeedbackCell(nn.Module):
    """Zero-vocab-table sequential intra-block token feedback refining slots ``j >= 1`` from the frozen target
    embedding of the discrete token selected at slot ``j - 1``."""

    def __init__(self, hidden_size: int, d_draft: int, eps: float):
        super().__init__()
        self.d_draft = d_draft
        self.u_norm = _RMSNorm(d_draft, eps=eps)
        self.tok_proj = nn.Linear(hidden_size, d_draft, bias=False)
        self.gate_up = nn.Linear(3 * d_draft, 2 * d_draft, bias=False)
        self.state_proj = nn.Linear(d_draft, d_draft, bias=False)
        self.out_proj = nn.Linear(d_draft, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.full((hidden_size,), 0.25))

    def step(
        self,
        u_normed_slot: torch.Tensor,
        prev_tok_normed_emb: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single sequential refinement step for slot ``j >= 1`` (`[..., d_draft]` -> `(delta_hidden, next_state)`)."""
        t_feat = self.tok_proj(prev_tok_normed_emb)
        g, up = self.gate_up(torch.cat((u_normed_slot, t_feat, state), dim=-1)).chunk(2, dim=-1)
        next_state = state + self.state_proj(F.silu(g) * up)
        delta = self.out_proj(next_state) * torch.tanh(self.gate).to(u_normed_slot.dtype)
        return delta, next_state

    def forward_teacher_prefix(
        self,
        u_slots: torch.Tensor,
        prev_tok_normed_embs: torch.Tensor,
    ) -> torch.Tensor:
        """Compute residual hidden refinements ``[B, M, K - 1, D]`` across slots ``1 .. K - 1``."""
        _, _, block_size, _ = u_slots.shape
        u_normed = self.u_norm(u_slots[:, :, 1:, :])
        t_all = self.tok_proj(prev_tok_normed_embs)
        state = torch.zeros_like(u_slots[:, :, 0, :])
        gate = torch.tanh(self.gate).to(u_slots.dtype)
        deltas: list[torch.Tensor] = []
        for slot_offset in range(block_size - 1):
            g, up = self.gate_up(
                torch.cat((u_normed[:, :, slot_offset, :], t_all[:, :, slot_offset, :], state), dim=-1)
            ).chunk(2, dim=-1)
            state = state + self.state_proj(F.silu(g) * up)
            deltas.append(self.out_proj(state) * gate)
        return torch.stack(deltas, dim=2)


class _DualStateLayer(nn.Module):
    def __init__(
        self,
        d_draft: int,
        intermediate_size: int,
        *,
        use_ssm_state: bool,
        use_target_kv: bool,
        rec_geom: tuple[int, int, int, int],
        attn_geom: tuple[int, int],
        eps: float,
    ):
        super().__init__()
        self.ssm_reader = _RecurrentStateReader(d_draft, *rec_geom, eps=eps) if use_ssm_state else None
        self.ctx_attn = _TargetKvCrossAttention(d_draft, *attn_geom, eps=eps) if use_target_kv else None
        self.blk_attn = _BlockSelfAttention(d_draft, eps=eps)
        self.mlp = _SwiGluMlp(d_draft, intermediate_size, eps=eps)

    def forward(
        self,
        h: torch.Tensor,
        *,
        rec_state: torch.Tensor | None = None,
        kv_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        ctx_attn_mask: torch.Tensor | None = None,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.ssm_reader is not None and rec_state is not None:
            h = h + self.ssm_reader(h, rec_state)
        if self.ctx_attn is not None and kv_pair is not None:
            h = h + self.ctx_attn(h, kv_pair[0], kv_pair[1], attn_mask=ctx_attn_mask, q_cos_sin=q_cos_sin)
        h = h + self.blk_attn(h)
        h = h + self.mlp(h)
        return h


class _DualStateCore(nn.Module):
    """State-dict subtree mounted at ``mtp.dual_state.*``."""

    def __init__(
        self,
        *,
        hidden_size: int,
        d_draft: int,
        num_layers: int,
        max_block_size: int,
        use_ssm_state: bool,
        use_target_kv: bool,
        use_token_feedback: bool = True,
        rec_geom: tuple[int, int, int, int],
        attn_geom: tuple[int, int],
        trunk_norm: nn.Module,
        eps: float,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.d_draft = d_draft
        self.max_block_size = max_block_size
        intermediate_size = max(128, ((int(d_draft * 2.75) + 63) // 64) * 64)

        self.enorm = copy.deepcopy(trunk_norm)
        self.hnorm = copy.deepcopy(trunk_norm)
        self.in_proj = nn.Linear(2 * hidden_size, d_draft, bias=False)
        self.mask_embeddings = nn.Parameter(torch.empty(max_block_size, hidden_size))
        self.slot_embeddings = nn.Parameter(torch.empty(max_block_size, d_draft))
        self.layers = nn.ModuleList(
            [
                _DualStateLayer(
                    d_draft,
                    intermediate_size,
                    use_ssm_state=use_ssm_state,
                    use_target_kv=use_target_kv,
                    rec_geom=rec_geom,
                    attn_geom=attn_geom,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_proj = nn.Linear(d_draft, hidden_size, bias=False)
        self.token_feedback = _TokenFeedbackCell(hidden_size, d_draft, eps=eps) if use_token_feedback else None
        self.output_norm = copy.deepcopy(trunk_norm)
        self.reset_special_parameters()

    def reset_special_parameters(self) -> None:
        nn.init.normal_(self.mask_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_embeddings, mean=0.0, std=0.02)
        for norm in (self.enorm, self.hnorm, self.output_norm):
            if hasattr(norm, "weight") and norm.weight is not None:
                nn.init.ones_(norm.weight)
            if hasattr(norm, "bias") and norm.bias is not None:
                nn.init.zeros_(norm.bias)
        for module in self.modules():
            if isinstance(module, _RMSNorm):
                nn.init.ones_(module.weight)
        for layer in self.layers:
            if layer.ssm_reader is not None:
                nn.init.ones_(layer.ssm_reader.gate)
            if layer.ctx_attn is not None:
                nn.init.ones_(layer.ctx_attn.gate)
            nn.init.ones_(layer.blk_attn.adj_gate)
        if self.token_feedback is not None:
            nn.init.constant_(self.token_feedback.gate, 0.25)

    def forward_features(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        *,
        block_size: int,
        rec_states: list[torch.Tensor | None] | None = None,
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        ctx_attn_mask: torch.Tensor | None = None,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(u_slots: [B, M, K, d_draft], pre_norm_base: [B, M, K, D])`` before ``output_norm``."""
        if not (1 <= block_size <= self.max_block_size):
            raise ValueError(f"block_size must be in [1, {self.max_block_size}], got {block_size}")
        batch, num_anchors, hidden_size = anchor_hidden.shape
        if block_size > 1:
            masks = self.mask_embeddings[1:block_size].to(bonus_embedding.dtype)
            slot_tokens = torch.cat(
                (
                    bonus_embedding.unsqueeze(2),
                    masks.view(1, 1, block_size - 1, hidden_size).expand(batch, num_anchors, -1, -1),
                ),
                dim=2,
            )
        else:
            slot_tokens = bonus_embedding.unsqueeze(2)
        repeated_hidden = anchor_hidden.unsqueeze(2).expand(batch, num_anchors, block_size, hidden_size)
        h = self.in_proj(torch.cat((self.enorm(slot_tokens), self.hnorm(repeated_hidden)), dim=-1))
        h = h + self.slot_embeddings[:block_size].to(h.dtype).view(1, 1, block_size, self.d_draft)

        for idx, layer in enumerate(self.layers):
            rec_state = rec_states[idx] if rec_states is not None and idx < len(rec_states) else None
            kv_pair = kv_pairs[idx] if kv_pairs is not None and idx < len(kv_pairs) else None
            h = layer(h, rec_state=rec_state, kv_pair=kv_pair, ctx_attn_mask=ctx_attn_mask, q_cos_sin=q_cos_sin)
        return h, repeated_hidden + self.out_proj(h)

    def forward(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        *,
        block_size: int,
        rec_states: list[torch.Tensor | None] | None = None,
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        ctx_attn_mask: torch.Tensor | None = None,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        prefix_embeddings: torch.Tensor | None = None,
        return_conditioned: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """``bonus_embedding: [B, M, D]``, ``anchor_hidden: [B, M, D]`` -> ``[B, M, K, D]`` (or ``(base, cond)``)."""
        u_slots, pre_norm_base = self.forward_features(
            bonus_embedding,
            anchor_hidden,
            block_size=block_size,
            rec_states=rec_states,
            kv_pairs=kv_pairs,
            ctx_attn_mask=ctx_attn_mask,
            q_cos_sin=q_cos_sin,
        )
        base_draft = self.output_norm(pre_norm_base)
        if not return_conditioned:
            return base_draft
        cond_draft: torch.Tensor | None = None
        if prefix_embeddings is not None and self.token_feedback is not None:
            normed_prefix = self.enorm(prefix_embeddings)
            delta_hidden = self.token_feedback.forward_teacher_prefix(u_slots, normed_prefix)
            pre_norm_cond = torch.cat((pre_norm_base[:, :, :1, :], pre_norm_base[:, :, 1:, :] + delta_hidden), dim=2)
            cond_draft = self.output_norm(pre_norm_cond)
        return base_draft, cond_draft


class ZeroKvDualStateHead(MtpHeadChain, nn.Module):
    """Parallel block speculative drafter reading trunk Mamba-2/GDN recurrent states and frozen GQA KV caches."""

    def __init__(
        self,
        spec: MtpHeadSpec,
        pairs: tuple[DualStatePair, ...],
        core: _DualStateCore,
        *,
        default_block_size: int = 8,
        use_target_kv: bool = True,
        use_ssm_state: bool = True,
    ):
        super().__init__()
        self._mtp_spec = spec
        self.pairs = pairs
        self.default_block_size = default_block_size
        self.use_target_kv = use_target_kv
        self.use_ssm_state = use_ssm_state
        self.add_module(DUAL_STATE_SUBMODULE, core)

    @property
    def core(self) -> _DualStateCore:
        return getattr(self, DUAL_STATE_SUBMODULE)

    def reset_special_parameters(self) -> None:
        self.core.reset_special_parameters()

    def init_submodule_weights(self, module: nn.Module, *, trunk_init: Callable[[nn.Module], None]) -> None:
        """Per-submodule initializer compatible with :func:`draw_from_scratch_` keyed RNG streams, scaled to the
        drafter's own depth rather than the 52-layer trunk's ``rescale_prenorm_residual``."""
        residual_std = 0.02 / math.sqrt(max(2, 2 * len(self.pairs)))
        residual_linears = {
            lin
            for layer in self.core.layers
            for lin in (
                layer.ssm_reader.out_proj if layer.ssm_reader is not None else None,
                layer.ctx_attn.o_proj if layer.ctx_attn is not None else None,
                layer.blk_attn.o_proj,
                layer.blk_attn.adj_proj,
                layer.mlp.down_proj,
            )
            if lin is not None
        }
        if self.core.token_feedback is not None:
            residual_linears.add(self.core.token_feedback.state_proj)
            residual_linears.add(self.core.token_feedback.out_proj)
        if isinstance(module, nn.Linear):
            std = residual_std if module in residual_linears else 0.02
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            return
        trunk_init(module)
        if isinstance(module, _RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, _DualStateCore):
            nn.init.normal_(module.mask_embeddings, mean=0.0, std=0.02)
            nn.init.normal_(module.slot_embeddings, mean=0.0, std=0.02)
        elif isinstance(module, (_RecurrentStateReader, _TargetKvCrossAttention)):
            nn.init.ones_(module.gate)
        elif isinstance(module, _TokenFeedbackCell):
            nn.init.constant_(module.gate, 0.25)
        elif isinstance(module, _BlockSelfAttention):
            nn.init.ones_(module.adj_gate)

    def forward(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        *,
        block_size: int | None = None,
        rec_states: list[torch.Tensor | None] | None = None,
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
        ctx_attn_mask: torch.Tensor | None = None,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        prefix_embeddings: torch.Tensor | None = None,
        return_conditioned: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        squeeze_anchors = bonus_embedding.dim() == 2
        if squeeze_anchors:
            bonus_embedding = bonus_embedding.unsqueeze(1)
            anchor_hidden = anchor_hidden.unsqueeze(1)
        out = self.core(
            bonus_embedding,
            anchor_hidden,
            block_size=self.default_block_size if block_size is None else block_size,
            rec_states=rec_states,
            kv_pairs=kv_pairs,
            ctx_attn_mask=ctx_attn_mask,
            q_cos_sin=q_cos_sin,
            prefix_embeddings=prefix_embeddings,
            return_conditioned=return_conditioned,
        )
        if return_conditioned:
            assert isinstance(out, tuple)
            base_d, cond_d = out
            if squeeze_anchors:
                return base_d.squeeze(1), (cond_d.squeeze(1) if cond_d is not None else None)
            return base_d, cond_d
        assert isinstance(out, torch.Tensor)
        return out.squeeze(1) if squeeze_anchors else out

    def _extract_cache_views(
        self,
        past_key_values,
        *,
        kv_length: int | None = None,
    ) -> tuple[list[torch.Tensor | None], list[tuple[torch.Tensor, torch.Tensor] | None]]:
        rec_states: list[torch.Tensor | None] = []
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        cache_layers = getattr(past_key_values, "layers", None) if past_key_values is not None else None

        for pair in self.pairs:
            rec_tensor: torch.Tensor | None = None
            if self.use_ssm_state and cache_layers is not None and pair.recurrent_index < len(cache_layers):
                rec_layer = cache_layers[pair.recurrent_index]
                rec_store = getattr(rec_layer, "recurrent_states", None)
                if (
                    isinstance(rec_store, dict)
                    and 0 in rec_store
                    and rec_store[0] is not None
                    or isinstance(rec_store, list)
                    and rec_store
                    and rec_store[0] is not None
                ):
                    rec_tensor = rec_store[0].unsqueeze(1)
                elif isinstance(rec_store, torch.Tensor):
                    rec_tensor = rec_store.unsqueeze(1)
            rec_states.append(rec_tensor)

            kv_tuple: tuple[torch.Tensor, torch.Tensor] | None = None
            if self.use_target_kv and cache_layers is not None and pair.attention_index < len(cache_layers):
                attn_layer = cache_layers[pair.attention_index]
                keys = getattr(attn_layer, "keys", None)
                values = getattr(attn_layer, "values", None)
                if isinstance(keys, torch.Tensor) and isinstance(values, torch.Tensor) and keys.numel() > 0:
                    if kv_length is not None:
                        keys = keys[:, :, :kv_length, :]
                        values = values[:, :, :kv_length, :]
                    kv_tuple = (keys, values)
            kv_pairs.append(kv_tuple)
        return rec_states, kv_pairs

    @torch.no_grad()
    def draft_block_from_cache(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        past_key_values,
        *,
        block_size: int | None = None,
        kv_length: int | None = None,
        ctx_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Zero-copy inference call at ``M = 1`` anchor per batch row, reading directly from ``past_key_values``."""
        k_blocks = self.default_block_size if block_size is None else block_size
        rec_states, kv_pairs = self._extract_cache_views(past_key_values, kv_length=kv_length)
        return self.forward(
            bonus_embedding,
            anchor_hidden,
            block_size=k_blocks,
            rec_states=rec_states,
            kv_pairs=kv_pairs,
            ctx_attn_mask=ctx_attn_mask,
        )

    @torch.no_grad()
    def draft_greedy_from_cache(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        past_key_values,
        *,
        input_embeddings: nn.Module,
        output_embeddings: nn.Module,
        project_fn: Callable[[torch.Tensor], torch.Tensor],
        block_size: int | None = None,
        kv_length: int | None = None,
        ctx_attn_mask: torch.Tensor | None = None,
        shortlist_k: int = _FEEDBACK_SHORTLIST_K,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-`lm_head` parallel draft plus left-to-right token-feedback top-`shortlist_k` reranking.

        Returns ``(draft_tokens: [B, K], slot_confidences: [B, K])``.
        """
        k_blocks = self.default_block_size if block_size is None else block_size
        rec_states, kv_pairs = self._extract_cache_views(past_key_values, kv_length=kv_length)
        u_slots, pre_norm_base = self.core.forward_features(
            bonus_embedding.unsqueeze(1),
            anchor_hidden.unsqueeze(1),
            block_size=k_blocks,
            rec_states=rec_states,
            kv_pairs=kv_pairs,
            ctx_attn_mask=ctx_attn_mask,
        )
        u_slots = u_slots.squeeze(1)
        pre_norm_base = pre_norm_base.squeeze(1)
        base_hidden = self.core.output_norm(pre_norm_base)
        base_logits = project_fn(base_hidden).float()
        base_probs = torch.softmax(base_logits, dim=-1)
        confidences = base_probs.max(dim=-1).values
        draft_tokens = base_logits.argmax(dim=-1)

        fb = self.core.token_feedback
        lm_weight = getattr(output_embeddings, "weight", None)
        lm_bias = getattr(output_embeddings, "bias", None)
        if fb is None or k_blocks <= 1 or lm_weight is None:
            return draft_tokens, confidences

        k_cand = min(shortlist_k, int(base_logits.shape[-1]))
        _, top_ids = torch.topk(base_logits[:, 1:, :], k=k_cand, dim=-1)
        cand_w = F.embedding(top_ids, lm_weight)
        cand_b = F.embedding(top_ids, lm_bias.unsqueeze(-1)).squeeze(-1) if lm_bias is not None else None

        u_normed = fb.u_norm(u_slots[:, 1:, :])
        state = torch.zeros_like(u_slots[:, 0, :])
        chosen_cols = [draft_tokens[:, 0]]
        conf_cols = [confidences[:, 0]]

        for slot_offset in range(k_blocks - 1):
            prev_emb = self.core.enorm(input_embeddings(chosen_cols[-1]))
            delta, state = fb.step(u_normed[:, slot_offset, :], prev_emb, state)
            cond_h = self.core.output_norm(pre_norm_base[:, slot_offset + 1, :] + delta)
            scores = torch.bmm(cand_w[:, slot_offset, :, :].to(cond_h.dtype), cond_h.unsqueeze(-1)).squeeze(-1).float()
            if cand_b is not None:
                scores = scores + cand_b[:, slot_offset, :].float()
            cand_probs = torch.softmax(scores, dim=-1)
            best_val, best_idx = cand_probs.max(dim=-1, keepdim=True)
            next_tok = top_ids[:, slot_offset, :].gather(1, best_idx).squeeze(1)
            chosen_cols.append(next_tok)
            conf_cols.append(best_val.squeeze(1))

        return torch.stack(chosen_cols, dim=1), torch.stack(conf_cols, dim=1)


def build_dual_state_head(
    model: nn.Module,
    spec: MtpHeadSpec,
    objective: MtpObjective,
    *,
    device: str | torch.device = "meta",
) -> ZeroKvDualStateHead:
    """Build :class:`ZeroKvDualStateHead` for ``model`` on ``device`` (detached from ``model``)."""
    text = text_config(model.config)
    backbone = backbone_with_layers(model)
    pairs = resolve_dual_state_pairs(
        model.config,
        max_pairs=objective.num_draft_layers,
        ssm_pairing=objective.ssm_pairing,
    )
    hidden_size = int(text.hidden_size)
    d_draft = min(_DEFAULT_DRAFT_WIDTH, hidden_size)
    trunk_norm = getattr(backbone, spec.trunk_norm)
    eps = float(getattr(text, "rms_norm_eps", getattr(text, "layer_norm_epsilon", 1e-5)))
    rec_geom = _recurrent_geometry(text)
    attn_geom = _attention_geometry(text)

    def instantiate() -> _DualStateCore:
        return _DualStateCore(
            hidden_size=hidden_size,
            d_draft=d_draft,
            num_layers=len(pairs),
            max_block_size=max(_MAX_BLOCK_SIZE, objective.block_size),
            use_ssm_state=objective.use_ssm_state,
            use_target_kv=objective.use_target_kv,
            use_token_feedback=objective.use_token_feedback,
            rec_geom=rec_geom,
            attn_geom=attn_geom,
            trunk_norm=trunk_norm,
            eps=eps,
        )

    if str(device) == "meta":
        with init_empty_weights(include_buffers=False):
            core = instantiate()
    else:
        with torch.device(device):
            core = instantiate()

    return ZeroKvDualStateHead(
        spec,
        pairs,
        core,
        default_block_size=objective.block_size,
        use_target_kv=objective.use_target_kv,
        use_ssm_state=objective.use_ssm_state,
    )


def _attention_submodule(layer: nn.Module) -> nn.Module:
    candidate = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if candidate is None or not (hasattr(candidate, "k_proj") and hasattr(candidate, "v_proj")):
        raise ValueError(f"Expected full-attention submodule with k_proj/v_proj on {type(layer).__name__}")
    return candidate


def _recurrent_submodule(layer: nn.Module) -> nn.Module:
    candidate = getattr(layer, "mixer", None) or getattr(layer, "linear_attn", None)
    if candidate is None:
        raise ValueError(f"Expected recurrent mixer/linear_attn submodule on {type(layer).__name__}")
    return candidate


def _select_row_anchors(
    valid_anchor_mask: torch.Tensor,
    max_anchors: int,
    *,
    training: bool,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select up to ``max_anchors`` anchor indices ``[B, M]`` per row and ``anchor_active: [B, M]`` bool mask."""
    batch, max_pos = valid_anchor_mask.shape
    counts = valid_anchor_mask.sum(dim=1)
    chosen_m = int(min(max_anchors, max(1, int(counts.max().item()))))
    anchors = torch.zeros((batch, chosen_m), dtype=torch.long, device=valid_anchor_mask.device)
    active = torch.zeros((batch, chosen_m), dtype=torch.bool, device=valid_anchor_mask.device)

    for row in range(batch):
        valid_idx = torch.nonzero(valid_anchor_mask[row], as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        if n_valid == 0:
            continue
        if n_valid <= chosen_m:
            anchors[row, :n_valid] = valid_idx
            active[row, :n_valid] = True
        elif not training:
            grid = torch.linspace(0, n_valid - 1, steps=chosen_m, device=valid_idx.device).round().long()
            anchors[row] = valid_idx[grid]
            active[row] = True
        else:
            jitter = float(torch.rand((), generator=generator).item())
            bins = (
                (torch.arange(chosen_m, device=valid_idx.device, dtype=torch.float32) + jitter) * n_valid
            ) / chosen_m
            picks = bins.floor().long().clamp(0, n_valid - 1)
            anchors[row] = valid_idx[picks]
            active[row] = True
    return anchors, active


class DualStateForwardTerm:
    """Hooks running :class:`ZeroKvDualStateHead` inside ``model.forward`` on multi-anchor parallel blocks, applying
    D-PACE prefix-survival-weighted Soft-KL or Hard-CE during training and held-out acceptance scoring during eval."""

    def __init__(
        self,
        model: nn.Module,
        head: ZeroKvDualStateHead,
        objective: MtpObjective,
        *,
        init_seed: int = 42,
    ):
        self._head = head
        self._objective = objective
        self._output_embedding = model.get_output_embeddings()
        self._head_transform = resolve_head_transform(model)
        self._project = partial(self._head_transform.project, self._output_embedding)
        self._chunk_rows = logit_chunk_rows(self._output_embedding.out_features)
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(init_seed + 104729)
        text = text_config(model.config)
        self._num_kv_heads, self._head_dim = _attention_geometry(text)
        self._clear()

        backbone = backbone_with_layers(model)
        layers = decoder_layers(backbone)
        model.register_forward_pre_hook(self._capture_call, with_kwargs=True)
        layers[0].register_forward_pre_hook(self._prepare_anchors_and_embeddings, with_kwargs=True)

        for pair_idx, pair in enumerate(head.pairs):
            if head.use_target_kv:
                attn_layer = layers[pair.attention_index]
                attn_mod = _attention_submodule(attn_layer)
                attn_layer.register_forward_pre_hook(partial(self._capture_attn_pos_emb, pair_idx), with_kwargs=True)
                attn_mod.k_proj.register_forward_hook(partial(self._capture_k_proj, pair_idx, attn_mod))
                attn_mod.v_proj.register_forward_hook(partial(self._capture_v_proj, pair_idx))
            if head.use_ssm_state:
                rec_layer = layers[pair.recurrent_index]
                rec_mod = _recurrent_submodule(rec_layer)
                rec_mod.register_forward_pre_hook(partial(self._capture_rec_mask, pair_idx), with_kwargs=True)
                if hasattr(rec_mod, "in_proj") and hasattr(rec_mod, "A_log"):
                    rec_mod.in_proj.register_forward_hook(partial(self._capture_mamba2_state, pair_idx, rec_mod))

        backbone.register_forward_hook(self._run_head, with_kwargs=True)
        model.register_forward_hook(self._add_term, with_kwargs=True)

    def _clear(self) -> None:
        self._labels = self._position_ids = self._num_items = None
        self._embeddings = self._positions_2d = self._doc_starts = self._doc_ids = None
        self._anchors = self._anchor_active = None
        self._k_cache: dict[int, torch.Tensor] = {}
        self._v_cache: dict[int, torch.Tensor] = {}
        self._pos_emb_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._rec_masks: dict[int, torch.Tensor | None] = {}
        self._rec_states: dict[int, torch.Tensor] = {}
        self._term = self._head_sum = self._head_weight_sum = self._scale = None
        self._acceptance: MtpAcceptance | None = None
        self._block_metrics: DualStateBlockMetrics | None = None

    def _capture_call(self, _module, _args, kwargs) -> None:
        self._clear()
        self._labels = kwargs.get("labels")
        self._position_ids = kwargs.get("position_ids")
        self._num_items = kwargs.get("num_items_in_batch")

    def _resolve_positions(self, like: torch.Tensor) -> torch.Tensor:
        if self._position_ids is None:
            batch, length = like.shape[:2]
            return torch.arange(length, device=like.device).expand(batch, -1)
        if self._position_ids.dim() != 2:
            raise ValueError(
                f"ZeroKvDualStateHead reads document starts off [batch, length] position_ids, got shape "
                f"{tuple(self._position_ids.shape)}."
            )
        return self._position_ids

    def _prepare_anchors_and_embeddings(self, module, args, _kwargs) -> None:
        if self._labels is None:
            return
        embeddings = args[0]
        self._embeddings = embeddings
        batch, length = embeddings.shape[:2]
        positions = self._resolve_positions(embeddings)
        self._positions_2d = positions
        doc_starts = positions == 0
        doc_starts = doc_starts.clone()
        doc_starts[:, 0] = True
        self._doc_starts = doc_starts
        doc_ids = doc_starts.long().cumsum(dim=1)
        self._doc_ids = doc_ids

        if length < 3:
            self._anchors = torch.zeros((batch, 1), dtype=torch.long, device=embeddings.device)
            self._anchor_active = torch.zeros((batch, 1), dtype=torch.bool, device=embeddings.device)
            return

        valid_first_slot = (
            (self._labels[:, 2:] != LABEL_IGNORE_INDEX)
            & (doc_ids[:, 1:-1] == doc_ids[:, :-2])
            & (doc_ids[:, 2:] == doc_ids[:, :-2])
        )
        budget = self._objective.anchors_per_row if module.training else max(self._objective.anchors_per_row * 2, 128)
        self._anchors, self._anchor_active = _select_row_anchors(
            valid_first_slot,
            budget,
            training=module.training,
            generator=self._rng,
        )

    def _capture_attn_pos_emb(self, pair_idx: int, _module, _args, kwargs) -> None:
        if self._labels is None:
            return
        pos_emb = kwargs.get("position_embeddings")
        if isinstance(pos_emb, tuple) and len(pos_emb) == 2:
            self._pos_emb_cache[pair_idx] = pos_emb

    def _capture_k_proj(self, pair_idx: int, attn_mod: nn.Module, _proj, _args, output: torch.Tensor) -> None:
        if self._labels is None:
            return
        scoped = self._objective.scope != "joint"
        k = output.detach() if scoped else output
        batch, length, _ = k.shape
        k = k.view(batch, length, self._num_kv_heads, self._head_dim)
        k_norm = getattr(attn_mod, "k_norm", None)
        if k_norm is not None:
            k = k_norm(k)
        k = k.transpose(1, 2)
        pos_emb = self._pos_emb_cache.get(pair_idx)
        if pos_emb is not None and getattr(attn_mod, "rotary_emb", None) is not None:
            cos, sin = pos_emb
            k = _apply_partial_rope(k, cos.unsqueeze(1), sin.unsqueeze(1))
        self._k_cache[pair_idx] = k

    def _capture_v_proj(self, pair_idx: int, _proj, _args, output: torch.Tensor) -> None:
        if self._labels is None:
            return
        scoped = self._objective.scope != "joint"
        v = output.detach() if scoped else output
        batch, length, _ = v.shape
        self._v_cache[pair_idx] = v.view(batch, length, self._num_kv_heads, self._head_dim).transpose(1, 2)

    def _capture_rec_mask(self, pair_idx: int, _module, args, kwargs) -> None:
        if self._labels is None:
            return
        mask = kwargs.get("attention_mask")
        if mask is None and len(args) >= 3:
            mask = args[2]
        self._rec_masks[pair_idx] = mask

    def _capture_mamba2_state(self, pair_idx: int, rec_mod: nn.Module, _proj, _args, projected: torch.Tensor) -> None:
        if self._labels is None or self._anchors is None or self._doc_ids is None or self._doc_starts is None:
            return
        scoped = self._objective.scope != "joint"
        grad_ctx = torch.no_grad() if scoped else torch.enable_grad()
        with grad_ctx:
            proj = projected.detach() if scoped else projected
            batch, length, _ = proj.shape
            _, conv_in, dt = proj.split([rec_mod.intermediate_size, rec_mod.conv_dim, rec_mod.num_heads], dim=-1)
            mask = self._rec_masks.pop(pair_idx, None)
            if mask is not None and mask.dim() == 2 and mask.shape == (batch, length):
                conv_in = conv_in * mask.unsqueeze(-1).to(conv_in.dtype)
            apply_silu = getattr(rec_mod, "activation", "silu") in ("silu", "swish")
            conv_out = _doc_isolated_causal_conv1d(
                conv_in, rec_mod.conv1d.weight, rec_mod.conv1d.bias, self._doc_ids, apply_silu=apply_silu
            )
            if mask is not None and mask.dim() == 2 and mask.shape == (batch, length):
                conv_out = conv_out * mask.unsqueeze(-1).to(conv_out.dtype)
            x_ssm, b_ssm, _ = torch.split(
                conv_out,
                [
                    rec_mod.intermediate_size,
                    rec_mod.n_groups * rec_mod.ssm_state_size,
                    rec_mod.n_groups * rec_mod.ssm_state_size,
                ],
                dim=-1,
            )
            a_neg = -torch.exp(rec_mod.A_log.float())
            self._rec_states[pair_idx] = extract_mamba2_anchor_states(
                x_ssm.view(batch, length, rec_mod.num_heads, rec_mod.head_dim),
                dt,
                a_neg,
                b_ssm.view(batch, length, rec_mod.n_groups, rec_mod.ssm_state_size),
                dt_bias=rec_mod.dt_bias,
                dt_limit=tuple(rec_mod.time_step_limit),
                anchors=self._anchors,
                doc_starts=self._doc_starts,
            )

    def _build_context_mask(self, length: int, block_size: int) -> torch.Tensor:
        """Boolean SDPA mask ``[B, 1, M * K, L]`` keeping ``doc_id[t] == doc_id[a]`` and ``t <= a``."""
        anchors = self._anchors
        doc_ids = self._doc_ids
        batch, num_anchors = anchors.shape
        anchor_docs = doc_ids.gather(1, anchors)
        t_grid = torch.arange(length, device=anchors.device).view(1, 1, length)
        valid_ctx = (t_grid <= anchors.unsqueeze(-1)) & (doc_ids.unsqueeze(1) == anchor_docs.unsqueeze(-1))
        expanded = valid_ctx.unsqueeze(2).expand(batch, num_anchors, block_size, length)
        return expanded.reshape(batch, 1, num_anchors * block_size, length)

    def _gather_block_supervision(
        self,
        hidden: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather ``teacher_hidden: [B, M, K, D]``, ``targets: [B, M, K]``, and ``slot_valid: [B, M, K]``."""
        batch, length, hidden_size = hidden.shape
        anchors = self._anchors
        doc_ids = self._doc_ids
        num_anchors = anchors.shape[1]
        slots = torch.arange(block_size, device=hidden.device).view(1, 1, block_size)

        teacher_pos = anchors.unsqueeze(-1) + 1 + slots
        target_pos = anchors.unsqueeze(-1) + 2 + slots
        in_bounds = target_pos < length

        safe_teacher_pos = teacher_pos.clamp(0, length - 1)
        safe_target_pos = target_pos.clamp(0, length - 1)

        flat_teacher_idx = (
            safe_teacher_pos.reshape(batch, num_anchors * block_size).unsqueeze(-1).expand(-1, -1, hidden_size)
        )
        teacher_hidden = hidden.gather(1, flat_teacher_idx).view(batch, num_anchors, block_size, hidden_size)

        flat_target_idx = safe_target_pos.reshape(batch, num_anchors * block_size)
        targets = self._labels.gather(1, flat_target_idx).view(batch, num_anchors, block_size)
        teacher_docs = doc_ids.gather(1, flat_teacher_idx[..., 0]).view(batch, num_anchors, block_size)
        target_docs = doc_ids.gather(1, flat_target_idx).view(batch, num_anchors, block_size)
        anchor_docs = doc_ids.gather(1, anchors).unsqueeze(-1)

        slot_valid = (
            self._anchor_active.unsqueeze(-1)
            & in_bounds
            & (teacher_docs == anchor_docs)
            & (target_docs == anchor_docs)
            & (targets != LABEL_IGNORE_INDEX)
        )
        targets = targets.masked_fill(~slot_valid, LABEL_IGNORE_INDEX)
        return teacher_hidden, targets, slot_valid

    def _execute_head_blocks(
        self, hidden: torch.Tensor, *, scoped: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None, int]:
        batch, length, hidden_size = hidden.shape
        block_size = min(self._objective.block_size, max(1, length - 2))
        anchors = self._anchors
        num_anchors = anchors.shape[1]
        bonus_pos = (anchors + 1).clamp(0, length - 1)

        emb_source = self._embeddings.detach() if scoped else self._embeddings
        hid_source = hidden.detach() if scoped else hidden

        bonus_emb = emb_source.gather(1, bonus_pos.unsqueeze(-1).expand(-1, -1, hidden_size))
        anchor_hid = hid_source.gather(1, anchors.unsqueeze(-1).expand(-1, -1, hidden_size))

        prefix_emb: torch.Tensor | None = None
        if self._head.core.token_feedback is not None and block_size > 1:
            prefix_slots = torch.arange(1, block_size, device=hidden.device).view(1, 1, block_size - 1)
            prefix_pos = (anchors.unsqueeze(-1) + 1 + prefix_slots).clamp(0, length - 1)
            flat_prefix_idx = (
                prefix_pos.reshape(batch, num_anchors * (block_size - 1)).unsqueeze(-1).expand(-1, -1, hidden_size)
            )
            prefix_emb = emb_source.gather(1, flat_prefix_idx).view(batch, num_anchors, block_size - 1, hidden_size)

        if scoped and hidden.requires_grad:
            bonus_emb = bonus_emb.requires_grad_()
            anchor_hid = anchor_hid.requires_grad_()
            if prefix_emb is not None:
                prefix_emb = prefix_emb.requires_grad_()

        num_pairs = len(self._head.pairs)
        rec_states = [self._rec_states.get(i) for i in range(num_pairs)] if self._head.use_ssm_state else None
        kv_pairs = (
            [
                (self._k_cache[i], self._v_cache[i]) if i in self._k_cache and i in self._v_cache else None
                for i in range(num_pairs)
            ]
            if self._head.use_target_kv
            else None
        )
        ctx_mask = self._build_context_mask(length, block_size) if self._head.use_target_kv else None
        out = self._head(
            bonus_emb,
            anchor_hid,
            block_size=block_size,
            rec_states=rec_states,
            kv_pairs=kv_pairs,
            ctx_attn_mask=ctx_mask,
            prefix_embeddings=prefix_emb,
            return_conditioned=True,
        )
        assert isinstance(out, tuple)
        base_draft, cond_draft = out

        self._embeddings = None
        self._k_cache.clear()
        self._v_cache.clear()
        self._rec_states.clear()
        return base_draft, cond_draft, block_size

    @torch.no_grad()
    def _score_held_out(self, hidden: torch.Tensor) -> None:
        if hidden.shape[1] < 3 or not bool(self._anchor_active.any()):
            zero = hidden.new_zeros((), dtype=torch.float32)
            self._acceptance = MtpAcceptance(zero, zero, zero, hidden.new_zeros((), dtype=torch.long))
            return
        base_draft, cond_draft, block_size = self._execute_head_blocks(hidden, scoped=True)
        scored_draft = cond_draft if cond_draft is not None else base_draft
        teacher_hidden, targets, slot_valid = self._gather_block_supervision(hidden, block_size)

        valid_flat = slot_valid.reshape(-1)
        if not bool(valid_flat.any()):
            zero = hidden.new_zeros((), dtype=torch.float32)
            self._acceptance = MtpAcceptance(zero, zero, zero, hidden.new_zeros((), dtype=torch.long))
            return

        self._acceptance = score_drafts(
            self._project,
            teacher_hidden.reshape(-1, hidden.size(-1))[valid_flat],
            scored_draft.reshape(-1, scored_draft.size(-1))[valid_flat],
            targets.reshape(-1)[valid_flat],
            chunk_rows=self._chunk_rows,
        )

        num_anchors_total = scored_draft.shape[0] * scored_draft.shape[1]
        draft_blocks = scored_draft.reshape(num_anchors_total, block_size, scored_draft.size(-1))
        base_blocks = base_draft.reshape(num_anchors_total, block_size, base_draft.size(-1))
        teacher_blocks = teacher_hidden.reshape(num_anchors_total, block_size, hidden.size(-1))
        valid_blocks = slot_valid.reshape(num_anchors_total, block_size)
        anchors_per_chunk = max(1, self._chunk_rows // max(1, block_size))

        slot_overlap = hidden.new_zeros((block_size,), dtype=torch.float32)
        slot_greedy = hidden.new_zeros((block_size,), dtype=torch.float32)
        slot_counts = hidden.new_zeros((block_size,), dtype=torch.float32)
        exp_tv_sum = hidden.new_zeros((), dtype=torch.float32)
        exp_greedy_sum = hidden.new_zeros((), dtype=torch.float32)
        active_anchors = hidden.new_zeros((), dtype=torch.float32)

        for start in range(0, num_anchors_total, anchors_per_chunk):
            stop = min(num_anchors_total, start + anchors_per_chunk)
            v_mask = valid_blocks[start:stop]
            if not bool(v_mask.any()):
                continue
            d_chunk = draft_blocks[start:stop]
            t_chunk = teacher_blocks[start:stop]
            p = torch.softmax(at_least_fp32(self._project(t_chunk)), dim=-1)
            q_logits = at_least_fp32(self._project(d_chunk))
            q = torch.softmax(q_logits, dim=-1)
            if cond_draft is not None and block_size > 1:
                b_logits = at_least_fp32(self._project(base_blocks[start:stop, 1:, :]))
                k_cand = min(_FEEDBACK_SHORTLIST_K, int(b_logits.shape[-1]))
                _, top_ids = torch.topk(b_logits, k=k_cand, dim=-1)
                short_scores = q_logits[:, 1:, :].gather(-1, top_ids)
                short_pick = top_ids.gather(-1, short_scores.argmax(dim=-1, keepdim=True))
                drafted = torch.cat((q_logits[:, :1, :].argmax(dim=-1, keepdim=True), short_pick), dim=1)
            else:
                drafted = q.argmax(dim=-1, keepdim=True)
            alpha_tv = torch.minimum(p, q).sum(dim=-1) * v_mask.float()
            alpha_greedy = p.gather(-1, drafted).squeeze(-1) * v_mask.float()

            slot_overlap = slot_overlap + alpha_tv.sum(dim=0)
            slot_greedy = slot_greedy + alpha_greedy.sum(dim=0)
            slot_counts = slot_counts + v_mask.float().sum(dim=0)

            full_anchor = v_mask[:, 0]
            if bool(full_anchor.any()):
                cum_tv = torch.cumprod(alpha_tv[full_anchor], dim=1)
                cum_greedy = torch.cumprod(alpha_greedy[full_anchor], dim=1)
                exp_tv_sum = exp_tv_sum + (1.0 + cum_tv.sum(dim=1)).sum()
                exp_greedy_sum = exp_greedy_sum + (1.0 + cum_greedy.sum(dim=1)).sum()
                active_anchors = active_anchors + full_anchor.float().sum()

        self._block_metrics = DualStateBlockMetrics(
            slot_overlap, slot_greedy, slot_counts, exp_tv_sum, exp_greedy_sum, active_anchors
        )
        if is_global_main_process() and float(active_anchors.item()) > 0:
            denom = slot_counts.clamp_min(1.0)
            per_slot_g = [round(float(v), 4) for v in (slot_greedy / denom).tolist()]
            tau_g = float(exp_greedy_sum.item() / active_anchors.item())
            tau_tv = float(exp_tv_sum.item() / active_anchors.item())
            logger.info(f"[DualState Eval] tau_greedy={tau_g:.3f}, tau_tv={tau_tv:.3f}, slot_greedy={per_slot_g}")

    def _project_rows(self, rows: torch.Tensor, *, frozen_head: bool) -> torch.Tensor:
        if not frozen_head:
            return self._head_transform.project(self._output_embedding, rows)
        weight = self._output_embedding.weight.detach()
        bias = None if self._output_embedding.bias is None else self._output_embedding.bias.detach()
        return self._head_transform.project(partial(F.linear, weight=weight, bias=bias), rows)

    def _compute_survival_weighted_loss(
        self,
        draft: torch.Tensor,
        teacher_hidden: torch.Tensor,
        targets: torch.Tensor,
        slot_valid: torch.Tensor,
        *,
        scoped: bool,
        cond_draft: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, num_anchors, block_size, width = draft.shape
        total_anchors = batch * num_anchors
        draft_blocks = draft.reshape(total_anchors, block_size, width)
        cond_blocks = cond_draft.reshape(total_anchors, block_size, width) if cond_draft is not None else None
        teacher_blocks = (teacher_hidden.detach() if scoped else teacher_hidden).reshape(
            total_anchors, block_size, width
        )
        target_blocks = targets.reshape(total_anchors, block_size)
        valid_blocks = slot_valid.reshape(total_anchors, block_size)

        anchors_per_chunk = max(1, self._chunk_rows // max(1, block_size))
        weighted_loss_sum = draft.new_zeros((), dtype=torch.float32)
        weight_sum = draft.new_zeros((), dtype=torch.float32)

        def _branch_loss_and_weights(
            q_logits: torch.Tensor,
            p_probs_detached: torch.Tensor,
            p_target_live: torch.Tensor | None,
            y_chunk: torch.Tensor,
            v_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.no_grad():
                q_probs_detached = torch.softmax(q_logits.detach(), dim=-1)
                alpha = (
                    torch.minimum(p_probs_detached, q_probs_detached)
                    .sum(dim=-1)
                    .clamp(min=_DPACE_SURVIVAL_FLOOR, max=1.0)
                )
                alpha = torch.where(v_mask, alpha, torch.ones_like(alpha))
                if block_size > 1:
                    prefix_survival = torch.cat(
                        (torch.ones_like(alpha[:, :1]), torch.cumprod(alpha[:, :-1], dim=1)),
                        dim=1,
                    )
                else:
                    prefix_survival = torch.ones_like(alpha)
                weights = prefix_survival * v_mask.float()

            if self._objective.loss_type == "soft":
                log_q = F.log_softmax(q_logits, dim=-1)
                p_target = p_probs_detached if p_target_live is None else p_target_live
                slot_loss = F.kl_div(log_q, p_target, reduction="none").sum(dim=-1)
            else:
                vocab = q_logits.size(-1)
                slot_loss = F.cross_entropy(
                    q_logits.reshape(-1, vocab),
                    y_chunk.reshape(-1),
                    ignore_index=LABEL_IGNORE_INDEX,
                    reduction="none",
                ).reshape_as(weights)
            return (slot_loss * weights).sum(), weights.sum()

        for start in range(0, total_anchors, anchors_per_chunk):
            stop = min(total_anchors, start + anchors_per_chunk)
            v_mask = valid_blocks[start:stop]
            if not bool(v_mask.any()):
                continue
            d_chunk = draft_blocks[start:stop]
            t_chunk = teacher_blocks[start:stop]
            y_chunk = target_blocks[start:stop]

            with torch.no_grad():
                p_probs_detached = torch.softmax(
                    at_least_fp32(self._project_rows(t_chunk.detach(), frozen_head=True)), dim=-1
                )
            p_target_live = (
                None
                if (scoped or self._objective.loss_type != "soft")
                else torch.softmax(at_least_fp32(self._project_rows(t_chunk, frozen_head=False)), dim=-1)
            )

            q_base = at_least_fp32(self._project_rows(d_chunk, frozen_head=scoped))
            b_loss, b_w = _branch_loss_and_weights(q_base, p_probs_detached, p_target_live, y_chunk, v_mask)
            if cond_blocks is not None:
                c_chunk = cond_blocks[start:stop]
                q_cond = at_least_fp32(self._project_rows(c_chunk, frozen_head=scoped))
                c_loss, c_w = _branch_loss_and_weights(q_cond, p_probs_detached, p_target_live, y_chunk, v_mask)
                weighted_loss_sum = weighted_loss_sum + (_BASE_LOSS_SHARE * b_loss + (1.0 - _BASE_LOSS_SHARE) * c_loss)
                weight_sum = weight_sum + (_BASE_LOSS_SHARE * b_w + (1.0 - _BASE_LOSS_SHARE) * c_w)
            else:
                weighted_loss_sum = weighted_loss_sum + b_loss
                weight_sum = weight_sum + b_w

        return weighted_loss_sum, weight_sum

    def _run_head(self, module, _args, _kwargs, output):
        if self._labels is None:
            return output
        hidden = output.last_hidden_state
        if not module.training:
            self._score_held_out(hidden)
            return output

        scoped = self._objective.scope != "joint"
        if hidden.shape[1] < 3 or not bool(self._anchor_active.any()):
            zero_touch = sum(param.reshape(-1)[0].float() for param in self._head.parameters()) * 0.0
            self._scale = hidden.new_tensor(self._objective.weight)
            self._head_sum = zero_touch.detach()
            self._head_weight_sum = hidden.new_ones((), dtype=torch.float32)
            self._term = zero_touch
            return output

        base_draft, cond_draft, block_size = self._execute_head_blocks(hidden, scoped=scoped)
        teacher_hidden, targets, slot_valid = self._gather_block_supervision(hidden, block_size)
        weighted_loss_sum, weight_sum = self._compute_survival_weighted_loss(
            base_draft,
            teacher_hidden,
            targets,
            slot_valid,
            scoped=scoped,
            cond_draft=cond_draft,
        )

        ntp_targets = (self._labels[:, 1:] != LABEL_IGNORE_INDEX).sum().clamp_min(1)
        mean_head_loss = weighted_loss_sum / weight_sum.clamp_min(1.0)
        self._scale = base_draft.new_tensor(self._objective.weight)
        self._head_sum = weighted_loss_sum.detach()
        self._head_weight_sum = weight_sum.detach().clamp_min(1.0)
        self._term = mean_head_loss * ntp_targets.to(mean_head_loss.dtype)
        return output

    def _add_term(self, module, _args, _kwargs, output):
        if self._acceptance is not None:
            output.mtp_acceptance = self._acceptance
            if self._block_metrics is not None:
                output.dual_state_block_metrics = self._block_metrics
            self._clear()
            return output
        if self._term is None:
            return output
        targets = (self._labels[:, 1:] != LABEL_IGNORE_INDEX).sum()
        normalizer = targets.clamp_min(1) if self._num_items is None else self._num_items
        next_token = output.loss.detach()
        aux = getattr(output, "aux_loss", None)
        if aux is not None:
            next_token = next_token - require_router_aux_loss_coef(module.config) * aux.detach().to(next_token.dtype)
        output.mtp_loss_split = MtpLossSplit(
            next_token * normalizer,
            targets,
            self._head_sum,
            self._head_weight_sum,
        )
        output.loss = output.loss + self._scale.to(self._term.dtype) * self._term / normalizer
        self._clear()
        return output

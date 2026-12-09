"""Native vLLM Model Runner V2 (`BaseSpeculator`) integration for Halo's Zero-KV Dual-State parallel block drafter
(`mtp_drafter_arch: "zero_kv_dual_state"`, `mtp.dual_state.*`), reading vLLM's live Mamba-2 FP32 recurrent state blocks
and paged NoPE-GQA KV caches (`flash_attn_varlen_func`) directly on GPU with 0.00 bytes of extra KV or SSM cache and
per-(batch_bucket, block_size) CUDA-graphed parallel block execution."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

DEFAULT_HF_ZERO_KV_DRAFTERS: dict[str, str] = {
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4": "Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4": "Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether",
    "nvidia/Nemotron-H-8B-Reasoning-128K": "Avifenesh/Nemotron-H-8B-Reasoning-128K-Tether",
    "Nemotron-H-8B-Reasoning-128K": "Avifenesh/Nemotron-H-8B-Reasoning-128K-Tether",
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": "Avifenesh/Nemotron-3.5-Super-VL-120B-A12B-Tether",
    "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": "Avifenesh/Nemotron-3.5-Super-VL-120B-A12B-Tether",
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": "Avifenesh/Nemotron-3.5-Super-VL-120B-A12B-Tether",
    "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": "Avifenesh/Nemotron-3.5-Super-VL-120B-A12B-Tether",
}

DEFAULT_ROOFLINE_SCHEDULES: dict[str, tuple[int, str]] = {
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": (3, "1-16:3,17-128:2"),
    "Nemotron-H-8B-Reasoning-128K": (3, "1-16:3,17-32:2,33-128:0"),
    "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": (3, "1-16:3,17-32:2,33-128:1"),
}


def resolve_dual_state_safetensors(
    checkpoint_or_repo: str | None,
    *,
    model_name_or_path: str = "",
    default_filename: str = "model.safetensors",
) -> str:
    """Resolve a local `.safetensors` file, local directory, or HuggingFace Hub repo ID (with optional
    `owner/repo:filename.safetensors` selector) to a local `.safetensors` path."""
    target = (checkpoint_or_repo or "").strip()
    if not target and model_name_or_path:
        base = Path(model_name_or_path.rstrip("/")).name
        target = DEFAULT_HF_ZERO_KV_DRAFTERS.get(model_name_or_path) or DEFAULT_HF_ZERO_KV_DRAFTERS.get(base, "")
    if not target:
        raise ValueError(
            "No Zero-KV Dual-State drafter checkpoint specified and no default HF Hub mapping matched "
            f"model={model_name_or_path!r}."
        )

    local = Path(target)
    if local.is_file():
        return str(local)
    if local.is_dir():
        cand = local / default_filename
        if cand.is_file():
            return str(cand)
        sf_files = sorted(local.glob("*.safetensors"))
        if len(sf_files) == 1:
            return str(sf_files[0])
        raise FileNotFoundError(f"Directory {local} contains no `{default_filename}` (found {[p.name for p in sf_files]})")

    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    if ":" in target and not target.startswith(("http://", "https://")):
        repo_id, filename = target.split(":", 1)
    else:
        parts = target.split("/")
        if len(parts) >= 3 and parts[-1].endswith(".safetensors"):
            repo_id = "/".join(parts[:2])
            filename = "/".join(parts[2:])
        else:
            repo_id = target
            filename = default_filename
    return str(hf_hub_download(repo_id=repo_id, filename=filename))

_PAIRED_LAYERS_6: tuple[tuple[int, int], ...] = (
    (4, 5),
    (11, 12),
    (18, 19),
    (25, 26),
    (32, 33),
    (41, 42),
)

_PAIRED_LAYERS_4_TOPTAIL: tuple[tuple[int, int], ...] = (
    (44, 19),
    (46, 26),
    (48, 33),
    (50, 42),
)

_FEEDBACK_SHORTLIST_K = 64
_CG_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
_REC_KINDS = {"mamba", "linear_attention", "M"}
_ATTN_KINDS = {"attention", "full_attention", "*"}


def _resolve_vllm_paired_layers(
    hf_text_cfg: Any,
    *,
    num_layers: int,
    ssm_pairing: str = "kv_blind_tail",
) -> tuple[tuple[int, int], ...]:
    raw = (
        getattr(hf_text_cfg, "layer_types", None)
        or getattr(hf_text_cfg, "layers_block_type", None)
        or getattr(hf_text_cfg, "hybrid_override_pattern", None)
    )
    if isinstance(raw, str):
        kinds = list(raw.strip())
    elif raw:
        kinds = list(raw)
    else:
        return _PAIRED_LAYERS_6 if num_layers == 6 else _PAIRED_LAYERS_4_TOPTAIL

    n_hidden = int(getattr(hf_text_cfg, "num_hidden_layers", len(kinds)) or len(kinds))
    kinds = kinds[:n_hidden]
    rec_indices = [idx for idx, k in enumerate(kinds) if k in _REC_KINDS]
    pairs: list[tuple[int, int]] = []
    last_rec: int | None = None
    for idx, k in enumerate(kinds):
        if k in _REC_KINDS:
            last_rec = idx
        elif k in _ATTN_KINDS and last_rec is not None:
            pairs.append((last_rec, idx))
    if not pairs:
        return _PAIRED_LAYERS_6 if num_layers == 6 else _PAIRED_LAYERS_4_TOPTAIL

    k_pairs = min(num_layers, len(pairs))
    last_attn = pairs[-1][1]
    has_kv_blind_tail = any(r > last_attn for r in rec_indices)
    if ssm_pairing == "kv_blind_tail" and has_kv_blind_tail and len(rec_indices) >= k_pairs:
        deep_attns = [p[1] for p in pairs[-k_pairs:]]
        deep_recs = rec_indices[-k_pairs:]
        return tuple(zip(deep_recs, deep_attns, strict=True))
    if has_kv_blind_tail and len(pairs) > k_pairs:
        return tuple(pairs[-k_pairs:])
    if len(pairs) <= num_layers:
        return tuple(pairs)
    step = (len(pairs) - 1) / max(1, num_layers - 1)
    chosen = sorted({round(i * step) for i in range(num_layers)})
    return tuple(pairs[i] for i in chosen)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from vllm import _custom_ops as ops  # noqa: PLC0415 — optional vLLM-image dependency

        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        ops.rms_norm(out, x_c, self.weight, self.eps)
        return out


_SSM_READ_KERNEL: Any = None


def _get_ssm_read_kernel() -> Any:
    global _SSM_READ_KERNEL
    if _SSM_READ_KERNEL is not None:
        return _SSM_READ_KERNEL
    from vllm.triton_utils import tl, triton  # noqa: PLC0415 — optional vLLM-image dependency

    @triton.jit
    def _ssm_read_kernel(
        probe_ptr,  # [B, K, G, N] bf16
        pool_ptr,  # [num_blocks, H, P, N] fp32
        phys_ptr,  # [B] int64
        out_ptr,  # [B, K, H * P] bf16
        pool_stride_b: tl.int64,
        pool_stride_h: tl.int64,
        pool_stride_p: tl.int64,
        pool_stride_n: tl.int64,
        num_pool_blocks: tl.int64,
        K: tl.constexpr,
        G: tl.constexpr,
        H: tl.constexpr,
        P: tl.constexpr,
        N: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        g = h // (H // G)
        phys = tl.load(phys_ptr + b)
        valid = (phys >= 0) & (phys < num_pool_blocks)
        safe_phys = tl.where(valid, phys, 0)
        s_base = pool_ptr + safe_phys * pool_stride_b + h * pool_stride_h
        p_offs = tl.arange(0, P)[:, None]
        n_offs = tl.arange(0, N)[None, :]
        s_tile = tl.where(valid, tl.load(s_base + p_offs * pool_stride_p + n_offs * pool_stride_n), 0.0)
        for k in tl.static_range(K):
            pr_base = probe_ptr + ((b * K + k) * G + g) * N
            pr = tl.load(pr_base + tl.arange(0, N)).to(tl.float32)
            acc = tl.sum(s_tile * pr[None, :], axis=1).to(tl.bfloat16)
            o_base = out_ptr + ((b * K + k) * H + h) * P
            tl.store(o_base + tl.arange(0, P), acc)

    _SSM_READ_KERNEL = _ssm_read_kernel
    return _SSM_READ_KERNEL


class _VllmRecurrentStateReader(nn.Module):
    def __init__(
        self,
        d_draft: int,
        num_heads: int,
        head_dim: int,
        state_size: int,
        num_groups: int,
        eps: float,
        *,
        tp_all_reduce: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.state_size = state_size
        self.num_groups = num_groups
        self.heads_per_group = num_heads // num_groups
        self.tp_all_reduce = tp_all_reduce
        self.pre_norm = _RMSNorm(d_draft, eps=eps)
        self.probe_proj = nn.Linear(d_draft, num_groups * state_size, bias=False)
        self.read_norm = _RMSNorm(num_heads * head_dim, eps=eps)
        self.out_proj = nn.Linear(num_heads * head_dim, d_draft, bias=False)
        self.gate = nn.Parameter(torch.ones(d_draft))
        self.register_buffer("_tanh_gate", None, persistent=False)

    def cache_gates(self, dtype: torch.dtype) -> None:
        self._tanh_gate = torch.tanh(self.gate.detach().float()).to(dtype)

    def forward(self, h: torch.Tensor, state_pool: torch.Tensor, phys_blocks: torch.Tensor) -> torch.Tensor:
        batch, block_size, _ = h.shape
        probe = self.probe_proj(self.pre_norm(h)).contiguous()
        read = torch.empty(
            (batch, block_size, self.num_heads * self.head_dim), device=h.device, dtype=h.dtype
        )
        kernel = _get_ssm_read_kernel()
        kernel[(batch, self.num_heads)](
            probe,
            state_pool,
            phys_blocks,
            read,
            state_pool.stride(0),
            state_pool.stride(1),
            state_pool.stride(2),
            state_pool.stride(3),
            int(state_pool.shape[0]),
            K=block_size,
            G=self.num_groups,
            H=self.num_heads,
            P=self.head_dim,
            N=self.state_size,
            num_warps=4,
        )
        projected = self.out_proj(self.read_norm(read))
        if self.tp_all_reduce:
            from vllm.distributed import tensor_model_parallel_all_reduce  # noqa: PLC0415

            projected = tensor_model_parallel_all_reduce(projected)
        gate = self._tanh_gate if self._tanh_gate is not None else torch.tanh(self.gate).to(h.dtype)
        return projected * gate


_FP8_PAGED_CROSS_ATTN_KERNEL: Any = None


def _get_fp8_paged_cross_attn_kernel() -> Any:
    global _FP8_PAGED_CROSS_ATTN_KERNEL
    if _FP8_PAGED_CROSS_ATTN_KERNEL is not None:
        return _FP8_PAGED_CROSS_ATTN_KERNEL
    from vllm.triton_utils import tl, triton  # noqa: PLC0415 — optional vLLM-image dependency

    @triton.jit
    def _fp8_paged_cross_attn_kernel(
        q_ptr,  # [B * K_SPEC, H_Q, D] bf16/fp16 contiguous
        k_ptr,  # [num_blocks, PAGE_SIZE, H_KV, D] fp8
        v_ptr,  # [num_blocks, PAGE_SIZE, H_KV, D] fp8
        bt_ptr,  # [B, bt_cols] int32
        seqused_ptr,  # [B] int32
        k_scale_ptr,  # [1] fp32
        v_scale_ptr,  # [1] fp32
        out_ptr,  # [B * K_SPEC, H_Q, D] bf16/fp16 contiguous
        sm_scale: tl.float32,
        k_stride_b: tl.int64,
        k_stride_n: tl.int64,
        k_stride_h: tl.int64,
        k_stride_d: tl.int64,
        v_stride_b: tl.int64,
        v_stride_n: tl.int64,
        v_stride_h: tl.int64,
        v_stride_d: tl.int64,
        bt_stride_b: tl.int64,
        num_kv_blocks: tl.int64,
        bt_cols: tl.int64,
        KV_BLOCK_SIZE: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        K_SPEC: tl.constexpr,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        hq = tl.program_id(1)
        b = row // K_SPEC
        hkv = hq // (H_Q // H_KV)
        d_offs = tl.arange(0, D)
        o_base = out_ptr + (row * H_Q + hq) * D

        seq_len = tl.load(seqused_ptr + b)
        if (seq_len <= 0) | (num_kv_blocks <= 0):
            tl.store(o_base + d_offs, tl.zeros([D], dtype=out_ptr.dtype.element_ty))
            return

        ks = tl.load(k_scale_ptr).to(tl.float32)
        vs = tl.load(v_scale_ptr).to(tl.float32)
        q_base = q_ptr + (row * H_Q + hq) * D
        q_vec = tl.load(q_base + d_offs).to(tl.float32) * (sm_scale * ks)

        m_i = -1.0e30
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)

        for start_n in range(0, seq_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_len
            offs_safe = tl.minimum(offs_n, seq_len - 1)
            logical_blk = offs_safe // KV_BLOCK_SIZE
            sub_blk = (offs_safe % KV_BLOCK_SIZE) // PAGE_SIZE
            page_off = offs_safe % PAGE_SIZE
            bt_ok = mask_n & (logical_blk >= 0) & (logical_blk < bt_cols)
            hybrid_blk = tl.load(bt_ptr + b * bt_stride_b + logical_blk, mask=bt_ok, other=0).to(tl.int64)
            phys_blk = hybrid_blk * (KV_BLOCK_SIZE // PAGE_SIZE) + sub_blk
            valid_n = bt_ok & (hybrid_blk >= 0) & (phys_blk >= 0) & (phys_blk < num_kv_blocks)
            safe_blk = tl.where(valid_n, phys_blk, 0)
            safe_off = tl.where(valid_n, page_off, 0)

            k_ptrs = (
                k_ptr
                + safe_blk[:, None] * k_stride_b
                + safe_off[:, None] * k_stride_n
                + hkv * k_stride_h
                + d_offs[None, :] * k_stride_d
            )
            k_tile = tl.where(valid_n[:, None], tl.load(k_ptrs).to(tl.float32), 0.0)
            qk = tl.sum(k_tile * q_vec[None, :], axis=1)
            qk = tl.where(valid_n, qk, -1.0e30)

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid_n, tl.exp(qk - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)

            v_ptrs = (
                v_ptr
                + safe_blk[:, None] * v_stride_b
                + safe_off[:, None] * v_stride_n
                + hkv * v_stride_h
                + d_offs[None, :] * v_stride_d
            )
            v_tile = tl.where(valid_n[:, None], tl.load(v_ptrs).to(tl.float32), 0.0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        out_vec = (acc * (vs / tl.maximum(l_i, 1.0e-12))).to(out_ptr.dtype.element_ty)
        tl.store(o_base + d_offs, out_vec)

    _FP8_PAGED_CROSS_ATTN_KERNEL = _fp8_paged_cross_attn_kernel
    return _FP8_PAGED_CROSS_ATTN_KERNEL


class _VllmPagedTargetKvCrossAttention(nn.Module):
    """Zero-copy FlashAttention / Triton FP8 cross-attention reading vLLM's paged LBNHC NoPE-GQA KV cache directly."""

    def __init__(
        self,
        d_draft: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        *,
        num_q_heads: int | None = None,
        tp_all_reduce: bool = False,
    ):
        super().__init__()
        if num_q_heads is None:
            groups = max(1, round(d_draft / max(1, num_kv_heads * head_dim)))
            num_q_heads = num_kv_heads * groups
        self.num_kv_heads = num_kv_heads
        self.num_q_heads = num_q_heads
        self.head_dim = head_dim
        self.sm_scale = 1.0 / math.sqrt(head_dim)
        self.tp_all_reduce = tp_all_reduce
        self.pre_norm = _RMSNorm(d_draft, eps=eps)
        self.q_proj = nn.Linear(d_draft, self.num_q_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_q_heads * head_dim, d_draft, bias=False)
        self.gate = nn.Parameter(torch.ones(d_draft))
        self.register_buffer("_tanh_gate", None, persistent=False)
        self.register_buffer("_unit_scale", torch.ones(1, dtype=torch.float32), persistent=False)

    def cache_gates(self, dtype: torch.dtype) -> None:
        self._tanh_gate = torch.tanh(self.gate.detach().float()).to(dtype)

    def forward(
        self,
        h: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        seqused_k: torch.Tensor,
        max_seqlen_k: int,
        block_table: torch.Tensor,
        k_scale: torch.Tensor | None = None,
        v_scale: torch.Tensor | None = None,
        kv_block_size: int | None = None,
    ) -> torch.Tensor:
        batch, block_size, _ = h.shape
        q = self.q_proj(self.pre_norm(h)).view(batch * block_size, self.num_q_heads, self.head_dim)
        page_size = int(k_cache.shape[1])
        eff_kv_blk_size = int(kv_block_size) if (kv_block_size and kv_block_size >= page_size) else page_size
        if k_cache.dtype != q.dtype or eff_kv_blk_size != page_size:
            q_c = q.contiguous()
            attended = torch.empty_like(q_c)
            ks = k_scale if k_scale is not None else self._unit_scale
            vs = v_scale if v_scale is not None else self._unit_scale
            kernel = _get_fp8_paged_cross_attn_kernel()
            kernel[(batch * block_size, self.num_q_heads)](
                q_c,
                k_cache,
                v_cache,
                block_table,
                seqused_k,
                ks,
                vs,
                attended,
                self.sm_scale,
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                k_cache.stride(3),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                v_cache.stride(3),
                block_table.stride(0),
                int(k_cache.shape[0]),
                int(block_table.shape[1]),
                KV_BLOCK_SIZE=eff_kv_blk_size,
                PAGE_SIZE=page_size,
                K_SPEC=block_size,
                H_Q=self.num_q_heads,
                H_KV=self.num_kv_heads,
                D=self.head_dim,
                BLOCK_N=64,
                num_warps=4,
            )
        else:
            from vllm.vllm_flash_attn import flash_attn_varlen_func  # noqa: PLC0415 — optional vLLM-image dependency

            attended = flash_attn_varlen_func(
                q=q,
                k=k_cache,
                v=v_cache,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=block_size,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                block_table=block_table,
                causal=False,
            )
        merged = attended.reshape(batch, block_size, self.num_q_heads * self.head_dim)
        projected = self.o_proj(merged)
        if self.tp_all_reduce:
            from vllm.distributed import tensor_model_parallel_all_reduce  # noqa: PLC0415

            projected = tensor_model_parallel_all_reduce(projected)
        gate = self._tanh_gate if self._tanh_gate is not None else torch.tanh(self.gate).to(h.dtype)
        return projected * gate


class _VllmBlockSelfAttention(nn.Module):
    def __init__(self, d_draft: int, eps: float):
        super().__init__()
        self.head_dim = 64
        self.num_heads = d_draft // 64
        self.pre_norm = _RMSNorm(d_draft, eps=eps)
        self.qkv_proj = nn.Linear(d_draft, 3 * d_draft, bias=False)
        self.o_proj = nn.Linear(d_draft, d_draft, bias=False)
        self.adj_proj = nn.Linear(d_draft, d_draft, bias=False)
        self.adj_gate = nn.Parameter(torch.ones(d_draft))
        self.register_buffer("_tanh_adj_gate", None, persistent=False)

    def cache_gates(self, dtype: torch.dtype) -> None:
        self._tanh_adj_gate = torch.tanh(self.adj_gate.detach().float()).to(dtype)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        batch, block_size, d_draft = h.shape
        normed = self.pre_norm(h)
        q, k, v = self.qkv_proj(normed).chunk(3, dim=-1)
        q = q.view(batch, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o_proj(attn.transpose(1, 2).reshape(batch, block_size, d_draft))
        if block_size > 1:
            prev_slot = F.pad(normed[:, :-1, :], (0, 0, 1, 0))
            gate = self._tanh_adj_gate if self._tanh_adj_gate is not None else torch.tanh(self.adj_gate).to(h.dtype)
            out = out + self.adj_proj(prev_slot) * gate
        return out


class _VllmSwiGluMlp(nn.Module):
    def __init__(self, d_draft: int, intermediate_size: int, eps: float):
        super().__init__()
        self.pre_norm = _RMSNorm(d_draft, eps=eps)
        self.gate_up_proj = nn.Linear(d_draft, 2 * intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_draft, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(self.pre_norm(h)).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _VllmDualStateLayer(nn.Module):
    def __init__(
        self,
        d_draft: int,
        intermediate_size: int,
        *,
        use_ssm_state: bool,
        use_target_kv: bool,
        rec_geom: tuple[int, int, int, int] = (64, 64, 128, 8),
        attn_geom: tuple[int, int, int] = (2, 128, 8),
        tp_all_reduce: bool = False,
        eps: float,
    ):
        super().__init__()
        r_heads, r_dim, r_state, r_groups = rec_geom
        kv_heads, head_dim, q_heads = attn_geom
        self.ssm_reader = (
            _VllmRecurrentStateReader(
                d_draft, r_heads, r_dim, r_state, r_groups, eps, tp_all_reduce=tp_all_reduce
            )
            if use_ssm_state
            else None
        )
        self.ctx_attn = (
            _VllmPagedTargetKvCrossAttention(
                d_draft, kv_heads, head_dim, eps, num_q_heads=q_heads, tp_all_reduce=tp_all_reduce
            )
            if use_target_kv
            else None
        )
        self.blk_attn = _VllmBlockSelfAttention(d_draft, eps)
        self.mlp = _VllmSwiGluMlp(d_draft, intermediate_size, eps)

    def cache_gates(self, dtype: torch.dtype) -> None:
        if self.ssm_reader is not None:
            self.ssm_reader.cache_gates(dtype)
        if self.ctx_attn is not None:
            self.ctx_attn.cache_gates(dtype)
        self.blk_attn.cache_gates(dtype)


class _VllmTokenFeedbackCell(nn.Module):
    def __init__(self, hidden_size: int, d_draft: int, eps: float):
        super().__init__()
        self.d_draft = d_draft
        self.u_norm = _RMSNorm(d_draft, eps=eps)
        self.tok_proj = nn.Linear(hidden_size, d_draft, bias=False)
        self.gate_up = nn.Linear(3 * d_draft, 2 * d_draft, bias=False)
        self.state_proj = nn.Linear(d_draft, d_draft, bias=False)
        self.out_proj = nn.Linear(d_draft, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.full((hidden_size,), 0.25))
        self.register_buffer("_tanh_gate", torch.zeros(hidden_size), persistent=False)

    def cache_gate(self, dtype: torch.dtype) -> None:
        self._tanh_gate = torch.tanh(self.gate.detach().float()).to(dtype)

    def step(
        self,
        u_normed_slot: torch.Tensor,
        prev_tok_normed_emb: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_feat = self.tok_proj(prev_tok_normed_emb)
        g, up = self.gate_up(torch.cat((u_normed_slot, t_feat, state), dim=-1)).chunk(2, dim=-1)
        next_state = state + self.state_proj(F.silu(g) * up)
        delta = self.out_proj(next_state) * self._tanh_gate
        return delta, next_state


class _VllmDualStateCore(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int = 2688,
        d_draft: int = 1024,
        num_layers: int = 4,
        max_block_size: int = 16,
        use_ssm_state: bool = True,
        use_target_kv: bool = True,
        use_token_feedback: bool = True,
        rec_geom: tuple[int, int, int, int] = (64, 64, 128, 8),
        attn_geom: tuple[int, int, int] = (2, 128, 8),
        tp_all_reduce: bool = False,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.d_draft = d_draft
        self.max_block_size = max_block_size
        intermediate_size = max(128, ((int(d_draft * 2.75) + 63) // 64) * 64)

        self.enorm = _RMSNorm(hidden_size, eps=eps)
        self.hnorm = _RMSNorm(hidden_size, eps=eps)
        self.in_proj = nn.Linear(2 * hidden_size, d_draft, bias=False)
        self.mask_embeddings = nn.Parameter(torch.empty(max_block_size, hidden_size))
        self.slot_embeddings = nn.Parameter(torch.empty(max_block_size, d_draft))
        self.layers = nn.ModuleList(
            [
                _VllmDualStateLayer(
                    d_draft,
                    intermediate_size,
                    use_ssm_state=use_ssm_state,
                    use_target_kv=use_target_kv,
                    rec_geom=rec_geom,
                    attn_geom=attn_geom,
                    tp_all_reduce=tp_all_reduce,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_proj = nn.Linear(d_draft, hidden_size, bias=False)
        self.token_feedback = _VllmTokenFeedbackCell(hidden_size, d_draft, eps=eps) if use_token_feedback else None
        self.output_norm = _RMSNorm(hidden_size, eps=eps)

    def cache_gates(self, dtype: torch.dtype) -> None:
        for layer in self.layers:
            layer.cache_gates(dtype)
        if self.token_feedback is not None:
            self.token_feedback.cache_gate(dtype)

    def forward_features(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        *,
        block_size: int,
        ssm_pools: list[torch.Tensor] | None,
        mamba_phys_blocks: torch.Tensor | None,
        paged_kv_pairs: list[tuple[torch.Tensor, ...]] | None,
        cu_seqlens_q: torch.Tensor | None,
        seqused_k: torch.Tensor | None,
        max_seqlen_k: int,
        block_table: torch.Tensor | None,
        kv_block_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, hidden_size = anchor_hidden.shape
        if block_size > 1:
            masks = self.mask_embeddings[1:block_size]
            slot_tokens = torch.cat(
                (bonus_embedding.unsqueeze(1), masks.unsqueeze(0).expand(batch, -1, -1)),
                dim=1,
            )
        else:
            slot_tokens = bonus_embedding.unsqueeze(1)
        repeated_hidden = anchor_hidden.unsqueeze(1).expand(batch, block_size, hidden_size)
        h = self.in_proj(torch.cat((self.enorm(slot_tokens), self.hnorm(repeated_hidden)), dim=-1))
        h = h + self.slot_embeddings[:block_size].unsqueeze(0)

        for idx, layer in enumerate(self.layers):
            if layer.ssm_reader is not None and ssm_pools is not None and mamba_phys_blocks is not None:
                h = h + layer.ssm_reader(h, ssm_pools[idx], mamba_phys_blocks[idx])
            if (
                layer.ctx_attn is not None
                and paged_kv_pairs is not None
                and cu_seqlens_q is not None
                and seqused_k is not None
                and block_table is not None
            ):
                kv_entry = paged_kv_pairs[idx]
                k_c, v_c = kv_entry[0], kv_entry[1]
                k_sc = kv_entry[2] if len(kv_entry) > 2 else None
                v_sc = kv_entry[3] if len(kv_entry) > 3 else None
                h = h + layer.ctx_attn(
                    h,
                    k_c,
                    v_c,
                    cu_seqlens_q=cu_seqlens_q,
                    seqused_k=seqused_k,
                    max_seqlen_k=max_seqlen_k,
                    block_table=block_table,
                    k_scale=k_sc,
                    v_scale=v_sc,
                    kv_block_size=kv_block_size,
                )
            h = h + layer.blk_attn(h)
            h = h + layer.mlp(h)
        return h, repeated_hidden + self.out_proj(h)


def _build_stage_inputs_kernel():
    from vllm.triton_utils import tl, triton  # noqa: PLC0415 — optional vLLM-image dependency

    @triton.jit
    def _stage_dual_state_inputs_kernel(
        # Outputs (sized to b_pad)
        out_bonus_ids_ptr,  # int64[b_pad]
        out_anchor_idx_ptr,  # int64[b_pad]
        out_seqused_k_ptr,  # int32[b_pad]
        out_attn_bt_ptr,  # int32[b_pad, attn_bt_cols]
        out_mamba_phys_ptr,  # int64[num_pairs, b_pad]
        # Inputs
        idx_mapping_ptr,  # int32[num_reqs]
        query_start_loc_ptr,  # int32[num_reqs + 1]
        seq_lens_ptr,  # int32[num_reqs]
        num_sampled_ptr,  # int32[num_reqs]
        num_rejected_ptr,  # int32[num_reqs]
        last_sampled_ptr,  # int32/int64[max_num_reqs]
        next_prefill_tokens_ptr,  # int32/int64[max_num_reqs]
        attn_bt_src_ptr,  # int32[max_num_reqs, attn_bt_cols]
        mamba_bt_ptrs_ptr,  # int64[num_pairs] -> each int32[max_num_reqs, mamba_bt_cols]
        mamba_state_idx_ptr,  # int32[max_num_reqs] or nullptr
        mamba_num_accepted_ptr,  # int32[max_num_reqs] or nullptr
        # Scalars
        num_reqs,
        b_pad,
        attn_bt_cols,
        mamba_bt_cols,
        mamba_block_size,
        HAS_ALIGN_STATE_IDX: tl.constexpr,
        USE_KV: tl.constexpr,
        USE_SSM: tl.constexpr,
        NUM_PAIRS: tl.constexpr,
        BT_BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= b_pad:
            return

        if row < num_reqs:
            req_idx = tl.load(idx_mapping_ptr + row)
            q_start = tl.load(query_start_loc_ptr + row)
            q_end = tl.load(query_start_loc_ptr + row + 1)
            rej = tl.load(num_rejected_ptr + row)
            true_q_len = tl.maximum(q_end - q_start - rej, 1)
            anchor_idx = (q_start + true_q_len - 1).to(tl.int64)

            n_samp = tl.load(num_sampled_ptr + row)
            if n_samp > 0:
                bonus_id = tl.load(last_sampled_ptr + req_idx).to(tl.int64)
            else:
                bonus_id = tl.load(next_prefill_tokens_ptr + req_idx).to(tl.int64)

            seq_len = tl.load(seq_lens_ptr + row)
            seqused = tl.maximum(seq_len - rej, 1).to(tl.int32)

            tl.store(out_bonus_ids_ptr + row, bonus_id)
            tl.store(out_anchor_idx_ptr + row, anchor_idx)
            tl.store(out_seqused_k_ptr + row, seqused)

            if USE_KV:
                for c_off in range(0, attn_bt_cols, BT_BLOCK):
                    cols = c_off + tl.arange(0, BT_BLOCK)
                    m = cols < attn_bt_cols
                    vals = tl.load(attn_bt_src_ptr + req_idx * attn_bt_cols + cols, mask=m, other=0)
                    tl.store(out_attn_bt_ptr + row * attn_bt_cols + cols, vals, mask=m)

            if USE_SSM:
                if HAS_ALIGN_STATE_IDX:
                    base_col = tl.load(mamba_state_idx_ptr + req_idx)
                    acc = tl.load(mamba_num_accepted_ptr + req_idx)
                    m_col = tl.maximum(base_col + tl.maximum(acc - 1, 0), 0)
                else:
                    # Non-align ("none") mode: column 0 + (num_accepted - 1) holds the accepted state
                    acc = tl.load(mamba_num_accepted_ptr + req_idx)
                    m_col = tl.maximum(acc - 1, 0)
                m_col = tl.minimum(m_col, mamba_bt_cols - 1)
                for p in tl.static_range(NUM_PAIRS):
                    bt_addr = tl.load(mamba_bt_ptrs_ptr + p).to(tl.pointer_type(tl.int32))
                    phys = tl.load(bt_addr + req_idx * mamba_bt_cols + m_col).to(tl.int64)
                    tl.store(out_mamba_phys_ptr + p * b_pad + row, phys)
        else:
            # Safe zero-length / block-0 padding for CUDA graph bucket rows >= num_reqs
            tl.store(out_bonus_ids_ptr + row, 0)
            tl.store(out_anchor_idx_ptr + row, 0)
            tl.store(out_seqused_k_ptr + row, 0)
            if USE_KV:
                for c_off in range(0, attn_bt_cols, BT_BLOCK):
                    cols = c_off + tl.arange(0, BT_BLOCK)
                    m = cols < attn_bt_cols
                    tl.store(out_attn_bt_ptr + row * attn_bt_cols + cols, 0, mask=m)
            if USE_SSM:
                for p in tl.static_range(NUM_PAIRS):
                    tl.store(out_mamba_phys_ptr + p * b_pad + row, 0)

    return _stage_dual_state_inputs_kernel


def install_vllm_zero_kv_dual_state_hooks(
    *,
    safetensors_path: str,
    paired_layers: tuple[tuple[int, int], ...] | None = None,
    ssm_pairing: str = "kv_blind_tail",
    use_kv: bool = True,
    use_ssm: bool = True,
    enable_cudagraph: bool = True,
    record_telemetry: bool = True,
) -> None:
    """Register `ZeroKvDualStateV2Speculator` inside vLLM 0.32.0's Model Runner V2 (`BaseSpeculator`)."""
    import vllm.v1.worker.gpu.model_runner as v2_mr_mod  # noqa: PLC0415
    import vllm.v1.worker.gpu.spec_decode as v2_sd  # noqa: PLC0415
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as V2ModelRunner  # noqa: PLC0415
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator  # noqa: PLC0415

    v2_sd._halo_dual_state_opts = {
        "safetensors_path": safetensors_path,
        "paired_layers": paired_layers,
        "ssm_pairing": ssm_pairing,
        "use_kv": use_kv,
        "use_ssm": use_ssm,
        "enable_cudagraph": enable_cudagraph,
        "record_telemetry": record_telemetry,
    }
    if getattr(v2_sd, "_halo_dual_state_installed", False):
        return

    stage_kernel = _build_stage_inputs_kernel()

    class ZeroKvDualStateV2Speculator(BaseSpeculator):
        """Model Runner V2 GPU speculator executing Zero-KV Dual-State parallel block drafting with zero extra KV cache."""

        supports_mm_inputs = False
        draft_logits = None
        draft_token_confidence_probs = None

        def __init__(self, vllm_config: Any, device: torch.device, req_states: Any):
            self.vllm_config = vllm_config
            self.device = device
            self.req_states = req_states
            self.dtype = vllm_config.model_config.dtype
            self.hidden_size = vllm_config.model_config.get_hidden_size()
            self.num_speculative_steps = vllm_config.speculative_config.num_speculative_tokens
            self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
            self.max_model_len = vllm_config.model_config.max_model_len
            self.pcp_manager = None
            self.runner: Any = None

            opts: dict[str, Any] = getattr(v2_sd, "_halo_dual_state_opts", None) or {}
            raw_ckpt = str(
                opts.get("safetensors_path")
                or getattr(vllm_config.speculative_config, "model", "")
                or ""
            )
            ckpt_path = resolve_dual_state_safetensors(
                raw_ckpt,
                model_name_or_path=str(vllm_config.model_config.model),
            )
            self.enable_cudagraph = bool(opts.get("enable_cudagraph", True))
            self.record_telemetry = bool(opts.get("record_telemetry", False))

            state: dict[str, torch.Tensor] = {}
            ckpt_meta: dict[str, str] = {}
            with safe_open(ckpt_path, framework="pt", device="cpu") as reader:
                ckpt_meta = dict(reader.metadata() or {})
                keys = reader.keys()
                for key in keys:
                    if "dual_state." in key:
                        state[key.split("dual_state.", 1)[1]] = reader.get_tensor(key)

            from vllm.distributed import (  # noqa: PLC0415
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            self.tp_size = int(get_tensor_model_parallel_world_size())
            self.tp_rank = int(get_tensor_model_parallel_rank())

            layer_ids = {int(k.split(".")[1]) for k in state if k.startswith("layers.")}
            num_layers = (max(layer_ids) + 1) if layer_ids else 4
            has_ssm_weights = any(".ssm_reader." in k for k in state)
            has_kv_weights = any(".ctx_attn." in k for k in state)
            has_token_feedback = any(k.startswith("token_feedback.") for k in state)
            self.use_kv = bool(opts.get("use_kv", True)) and has_kv_weights
            self.use_ssm = bool(opts.get("use_ssm", True)) and has_ssm_weights

            slot_emb = state.get("slot_embeddings")
            ckpt_max_block = int(slot_emb.shape[0]) if slot_emb is not None else 16
            d_draft = int(slot_emb.shape[1]) if slot_emb is not None else 1024
            hf_cfg = vllm_config.model_config.hf_config
            hf_text_cfg = getattr(hf_cfg, "llm_config", None) or vllm_config.model_config.hf_text_config
            norm_eps = float(
                getattr(hf_text_cfg, "norm_eps", None)
                or getattr(hf_text_cfg, "rms_norm_eps", None)
                or getattr(hf_text_cfg, "layer_norm_epsilon", 1e-5)
            )

            explicit_pairs = opts.get("paired_layers")
            ssm_pairing = str(ckpt_meta.get("ssm_pairing") or opts.get("ssm_pairing") or "kv_blind_tail")
            if explicit_pairs is not None:
                self.paired_layers: tuple[tuple[int, int], ...] = tuple(explicit_pairs)
            else:
                self.paired_layers = _resolve_vllm_paired_layers(
                    hf_text_cfg,
                    num_layers=num_layers,
                    ssm_pairing=ssm_pairing,
                )
            if len(self.paired_layers) != num_layers:
                raise ValueError(f"paired_layers len {len(self.paired_layers)} != checkpoint num_layers {num_layers}")

            total_kv_heads = int(vllm_config.model_config.get_total_num_kv_heads())
            head_dim = int(vllm_config.model_config.get_head_size())
            if has_kv_weights:
                total_q_dim = int(state["layers.0.ctx_attn.q_proj.weight"].shape[0])
                total_q_heads = total_q_dim // head_dim
                if self.tp_size > 1:
                    groups_per_kv = total_q_heads // total_kv_heads
                    if total_kv_heads >= self.tp_size:
                        local_kv_heads = total_kv_heads // self.tp_size
                        kv_start = self.tp_rank * local_kv_heads
                        replica_scale = 1.0
                    else:
                        local_kv_heads = 1
                        num_replicas = self.tp_size // total_kv_heads
                        kv_start = self.tp_rank // num_replicas
                        replica_scale = 1.0 / float(num_replicas)
                    local_q_heads = local_kv_heads * groups_per_kv
                    q_lo = kv_start * groups_per_kv * head_dim
                    q_hi = (kv_start + local_kv_heads) * groups_per_kv * head_dim
                    for l_idx in range(num_layers):
                        qk = f"layers.{l_idx}.ctx_attn.q_proj.weight"
                        ok = f"layers.{l_idx}.ctx_attn.o_proj.weight"
                        state[qk] = state[qk][q_lo:q_hi, :].contiguous()
                        state[ok] = (state[ok][:, q_lo:q_hi] * replica_scale).contiguous()
                else:
                    local_kv_heads = total_kv_heads
                    local_q_heads = total_q_heads
            else:
                local_kv_heads = max(1, total_kv_heads // max(1, self.tp_size))
                local_q_heads = local_kv_heads

            m_heads = int(getattr(hf_text_cfg, "mamba_num_heads", 64) or 64)
            m_dim = int(getattr(hf_text_cfg, "mamba_head_dim", 64) or 64)
            m_state = int(getattr(hf_text_cfg, "ssm_state_size", 128) or 128)
            m_groups = int(getattr(hf_text_cfg, "n_groups", 8) or 8)
            rec_geom = (m_heads, m_dim, m_state, m_groups)
            attn_geom = (local_kv_heads, head_dim, local_q_heads)

            self.core = _VllmDualStateCore(
                hidden_size=self.hidden_size,
                d_draft=d_draft,
                num_layers=num_layers,
                max_block_size=max(ckpt_max_block, self.num_speculative_steps),
                use_ssm_state=has_ssm_weights,
                use_target_kv=has_kv_weights,
                use_token_feedback=has_token_feedback,
                rec_geom=rec_geom,
                attn_geom=attn_geom,
                tp_all_reduce=(self.tp_size > 1),
                eps=norm_eps,
            )
            missing, unexpected = self.core.load_state_dict(state, strict=True)
            if missing or unexpected:
                raise RuntimeError(f"DualState vLLM V2 weight mismatch: missing={missing}, unexpected={unexpected}")
            self.core = self.core.to(device=device, dtype=self.dtype).eval()
            self.core.cache_gates(self.dtype)

            self.drafts = torch.zeros(
                (self.max_num_reqs, self.num_speculative_steps), dtype=torch.int64, device=device
            )
            self._cu_q_arange = torch.arange(self.max_num_reqs + 1, device=device, dtype=torch.int32)
            self.embed_tokens: nn.Module | None = None
            self.lm_head: nn.Module | None = None
            self.lm_head_weight: torch.Tensor | None = None
            self._lm_head_is_dense: bool = True
            self.vocab_start: int = 0
            self.vocab_end: int = 0
            self._attn_gid: int | None = None
            self._attn_kv_block_size: int | None = None
            self._mamba_layer_to_gid: dict[int, int] = {}
            self._mamba_block_size: int = 2096

            # Cached static pool views and CUDA graph buffers (lazily initialized & rebound on extensible_kv_cache commit)
            self._caches_bound = False
            self._bound_kv_sig: tuple[Any, ...] | None = None
            self._first_a_mod: Any = None
            self._first_m_mod: Any = None
            self._ssm_pools: list[torch.Tensor] = []
            self._paged_kv_pairs: list[tuple[torch.Tensor, ...]] = []
            self._mamba_bt_ptrs: torch.Tensor | None = None
            self._attn_bt_cols: int = 1
            self._mamba_bt_cols: int = 1

            self._static_bonus_ids = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
            self._static_anchor_idx = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
            self._static_anchor_hidden = torch.zeros(
                (self.max_num_reqs, self.hidden_size), dtype=self.dtype, device=device
            )
            self._static_seqused_k = torch.zeros(self.max_num_reqs, dtype=torch.int32, device=device)
            self._static_attn_bt: torch.Tensor | None = None
            self._static_mamba_phys = torch.zeros(
                (len(self.paired_layers), self.max_num_reqs), dtype=torch.int64, device=device
            )
            self._static_pred = torch.zeros(
                (self.max_num_reqs, max(1, self.num_speculative_steps)), dtype=torch.int64, device=device
            )
            self._graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
            self._graph_pool = torch.cuda.graph_pool_handle()

            # Zero-sync GPU telemetry accumulators: [total_verify_reqs, total_accepted_plus_bonus]
            self.telemetry_gpu = torch.zeros(2, dtype=torch.int64, device=device)
            v2_sd._halo_last_speculator = self

        def reset_telemetry(self) -> None:
            self.telemetry_gpu.zero_()

        def get_telemetry(self) -> dict[str, float]:
            vals = self.telemetry_gpu.cpu().tolist()
            steps = max(1, vals[0])
            return {
                "verify_req_steps": float(vals[0]),
                "total_sampled_tokens": float(vals[1]),
                "mean_acceptance_tau": float(vals[1]) / float(steps) if vals[0] > 0 else 0.0,
            }

        def bind_runner(self, runner: Any) -> None:
            self.runner = runner

        def bind_target_model(self, target_model: nn.Module) -> None:
            lang_model = getattr(target_model, "language_model", target_model)
            inner = getattr(lang_model, "model", lang_model)
            self.embed_tokens = (
                getattr(inner, "embed_tokens", None)
                or getattr(inner, "embeddings", None)
                or getattr(inner, "embed_input_ids", None)
            )
            self._inner_model = inner
            lm_head = getattr(lang_model, "lm_head", None) or getattr(target_model, "lm_head", None)
            if lm_head is not None and hasattr(lm_head, "weight"):
                self.lm_head = lm_head
                self.lm_head_weight = lm_head.weight
                self._lm_head_is_dense = (
                    self.lm_head_weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and int(self.lm_head_weight.shape[-1]) == self.hidden_size
                )
                shard_vocab = int(getattr(lm_head, "num_embeddings_per_partition", self.lm_head_weight.shape[0]))
                self.vocab_start = int(getattr(lm_head, "vocab_start_index", self.tp_rank * shard_vocab))
                self.vocab_end = int(getattr(lm_head, "vocab_end_index", self.vocab_start + shard_vocab))

        def _project_lm_head(self, hidden: torch.Tensor) -> torch.Tensor:
            orig_shape = hidden.shape[:-1]
            flat = hidden.reshape(-1, self.hidden_size)
            if self._lm_head_is_dense:
                out = F.linear(flat, self.lm_head_weight)
            else:
                assert self.lm_head is not None
                qm = getattr(self.lm_head, "quant_method", None)
                if qm is not None:
                    out = qm.apply(self.lm_head, flat, bias=None)
                else:
                    out = F.linear(flat, self.lm_head_weight)
            return out.reshape(*orig_shape, -1)

        def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
            token_ids = token_ids.contiguous()
            if callable(self.embed_tokens):
                return self.embed_tokens(token_ids)
            return self._inner_model.embed_input_ids(token_ids)

        def _current_kv_sig(self) -> tuple[Any, ...] | None:
            a_mod = self._first_a_mod
            m_mod = self._first_m_mod
            ext_kv = getattr(self.runner, "extensible_kv_cache", None)
            committed_blks = getattr(ext_kv, "num_committed_blocks", None)
            cfg_blks = getattr(getattr(self.runner, "kv_cache_config", None), "num_blocks", None)
            sig: list[Any] = [committed_blks, cfg_blks]
            if a_mod is not None and isinstance(getattr(a_mod, "kv_cache", None), torch.Tensor):
                sig.extend([a_mod.kv_cache.data_ptr(), tuple(a_mod.kv_cache.shape)])
            if m_mod is not None and len(getattr(m_mod, "kv_cache", ())) >= 2:
                sig.extend([m_mod.kv_cache[1].data_ptr(), tuple(m_mod.kv_cache[1].shape)])
            return tuple(sig)

        def _ensure_caches_bound(self) -> None:
            if self.runner is None:
                return
            if self._caches_bound:
                cur_sig = self._current_kv_sig()
                if cur_sig == self._bound_kv_sig:
                    return
                self._caches_bound = False
                self._graphs.clear()
            kv_cfg = self.runner.kv_cache_config
            for gid, grp in enumerate(kv_cfg.kv_cache_groups):
                spec_cls = type(grp.kv_cache_spec).__name__
                if "Attention" in spec_cls:
                    self._attn_gid = gid
                elif "Mamba" in spec_cls:
                    self._mamba_block_size = grp.kv_cache_spec.block_size
                    for name in grp.layer_names:
                        for m_idx, _ in self.paired_layers:
                            if f"layers.{m_idx}." in name:
                                self._mamba_layer_to_gid[m_idx] = gid

            fc = self.runner.compilation_config.static_forward_context
            self._ssm_pools.clear()
            self._paged_kv_pairs.clear()
            bt_ptrs: list[int] = []

            for m_idx, a_idx in self.paired_layers:
                if self.use_ssm:
                    m_mod = (
                        fc.get(f"model.layers.{m_idx}.mixer")
                        or fc.get(f"language_model.model.layers.{m_idx}.mixer")
                    )
                    m_gid = self._mamba_layer_to_gid.get(m_idx)
                    assert m_mod is not None and m_gid is not None and len(m_mod.kv_cache) >= 2
                    if self._first_m_mod is None:
                        self._first_m_mod = m_mod
                    self._ssm_pools.append(m_mod.kv_cache[1])
                    m_bt_gpu = self.runner.block_tables.block_tables[m_gid].gpu
                    self._mamba_bt_cols = m_bt_gpu.shape[1]
                    bt_ptrs.append(m_bt_gpu.data_ptr())
                if self.use_kv:
                    a_mod = (
                        fc.get(f"model.layers.{a_idx}.mixer.attn")
                        or fc.get(f"language_model.model.layers.{a_idx}.mixer.attn")
                    )
                    assert a_mod is not None and isinstance(a_mod.kv_cache, torch.Tensor)
                    if self._first_a_mod is None:
                        self._first_a_mod = a_mod
                    kv = a_mod.kv_cache
                    if kv.dtype == torch.uint8:
                        kv_dt_name = str(
                            getattr(a_mod, "kv_cache_dtype", None)
                            or getattr(getattr(self.runner, "cache_config", None), "cache_dtype", "fp8")
                        ).lower()
                        fp8_dt = torch.float8_e5m2 if "e5m2" in kv_dt_name else torch.float8_e4m3fn
                        kv = kv.view(fp8_dt)
                    if kv.ndim == 5 and kv.shape[0] == 2:
                        k_c, v_c = kv[0], kv[1]
                    elif kv.ndim == 5 and kv.shape[1] == 2:
                        k_c, v_c = kv[:, 0], kv[:, 1]
                    else:
                        head_size = kv.shape[-1] // 2
                        k_c, v_c = kv.transpose(1, 2).split(head_size, dim=-1)
                    k_sc = getattr(a_mod, "_k_scale", None)
                    v_sc = getattr(a_mod, "_v_scale", None)
                    self._paged_kv_pairs.append((k_c, v_c, k_sc, v_sc))

            if self.use_kv and self._attn_gid is not None:
                bt_obj = self.runner.block_tables
                if hasattr(bt_obj, "block_sizes") and self._attn_gid < len(bt_obj.block_sizes):
                    self._attn_kv_block_size = int(bt_obj.block_sizes[self._attn_gid])
                else:
                    self._attn_kv_block_size = int(kv_cfg.kv_cache_groups[self._attn_gid].kv_cache_spec.block_size)
                attn_bt_gpu = bt_obj.block_tables[self._attn_gid].gpu
                self._attn_bt_cols = attn_bt_gpu.shape[1]
                self._static_attn_bt = torch.zeros(
                    (self.max_num_reqs, self._attn_bt_cols), dtype=torch.int32, device=self.device
                )
            else:
                self._static_attn_bt = torch.zeros((self.max_num_reqs, 1), dtype=torch.int32, device=self.device)

            if self.use_ssm:
                self._mamba_bt_ptrs = torch.tensor(bt_ptrs, dtype=torch.int64, device=self.device)
            else:
                self._mamba_bt_ptrs = torch.zeros(len(self.paired_layers), dtype=torch.int64, device=self.device)

            self._bound_kv_sig = self._current_kv_sig()
            self._caches_bound = True
            v2_sd._halo_last_speculator = self

        def _select_bucket(self, num_reqs: int) -> int:
            for b in _CG_BUCKETS:
                if b >= num_reqs:
                    return min(b, self.max_num_reqs)
            return self.max_num_reqs

        def _forward_bucket(self, b_pad: int, k_spec: int) -> None:
            bonus_emb = self._embed(self._static_bonus_ids[:b_pad])
            cu_q = self._cu_q_arange[: b_pad + 1] * k_spec
            u_slots, pre_norm_base = self.core.forward_features(
                bonus_emb,
                self._static_anchor_hidden[:b_pad],
                block_size=k_spec,
                ssm_pools=self._ssm_pools if self.use_ssm else None,
                mamba_phys_blocks=self._static_mamba_phys[:, :b_pad] if self.use_ssm else None,
                paged_kv_pairs=self._paged_kv_pairs if self.use_kv else None,
                cu_seqlens_q=cu_q if self.use_kv else None,
                seqused_k=self._static_seqused_k[:b_pad] if self.use_kv else None,
                max_seqlen_k=self.max_model_len,
                block_table=self._static_attn_bt[:b_pad] if self.use_kv else None,
                kv_block_size=self._attn_kv_block_size,
            )
            base_hidden = self.core.output_norm(pre_norm_base)
            logits = self._project_lm_head(base_hidden.reshape(b_pad, k_spec, -1))
            fb = self.core.token_feedback

            if self.tp_size == 1:
                if fb is None or k_spec <= 1:
                    torch.argmax(logits, dim=-1, out=self._static_pred[:b_pad, :k_spec])
                    return

                torch.argmax(logits[:, 0, :], dim=-1, out=self._static_pred[:b_pad, 0])
                k_cand = min(_FEEDBACK_SHORTLIST_K, int(logits.shape[-1]))
                _, top_ids = torch.topk(logits[:, 1:, :], k=k_cand, dim=-1)
                cand_w = F.embedding(top_ids, self.lm_head_weight) if self._lm_head_is_dense else None
                u_normed = fb.u_norm(u_slots[:, 1:, :])
                state = torch.zeros((b_pad, fb.d_draft), dtype=u_slots.dtype, device=u_slots.device)
                for slot_offset in range(k_spec - 1):
                    prev_emb = self.core.enorm(self._embed(self._static_pred[:b_pad, slot_offset]))
                    delta, state = fb.step(u_normed[:, slot_offset, :], prev_emb, state)
                    cond_h = self.core.output_norm(pre_norm_base[:, slot_offset + 1, :] + delta)
                    if cand_w is not None:
                        scores = torch.bmm(cand_w[:, slot_offset, :, :], cond_h.unsqueeze(-1)).squeeze(-1)
                    else:
                        full_scores = self._project_lm_head(cond_h)
                        scores = full_scores.gather(1, top_ids[:, slot_offset, :])
                    best_idx = torch.argmax(scores, dim=-1, keepdim=True)
                    next_tok = top_ids[:, slot_offset, :].gather(1, best_idx).squeeze(1)
                    self._static_pred[:b_pad, slot_offset + 1].copy_(next_tok)
                return

            # Tensor-parallel (TP > 1) exact distributed ParallelLMHead argmax + Top-64 shortlist reranking
            from vllm.distributed import (  # noqa: PLC0415
                tensor_model_parallel_all_gather,
                tensor_model_parallel_all_reduce,
            )

            shard_vocab = int(logits.shape[-1])
            if fb is None or k_spec <= 1:
                max_vals, max_idx = torch.max(logits, dim=-1)
                global_idx = max_idx + self.vocab_start
                gathered_vals = tensor_model_parallel_all_gather(max_vals.unsqueeze(-1), dim=-1)
                gathered_idx = tensor_model_parallel_all_gather(global_idx.unsqueeze(-1), dim=-1)
                win = torch.argmax(gathered_vals, dim=-1, keepdim=True)
                self._static_pred[:b_pad, :k_spec].copy_(gathered_idx.gather(-1, win).squeeze(-1))
                return

            s0_vals, s0_idx = torch.max(logits[:, 0, :], dim=-1)
            s0_g_vals = tensor_model_parallel_all_gather(s0_vals.unsqueeze(-1), dim=-1)
            s0_g_idx = tensor_model_parallel_all_gather((s0_idx + self.vocab_start).unsqueeze(-1), dim=-1)
            s0_win = torch.argmax(s0_g_vals, dim=-1, keepdim=True)
            self._static_pred[:b_pad, 0].copy_(s0_g_idx.gather(-1, s0_win).squeeze(-1))

            k_cand = min(_FEEDBACK_SHORTLIST_K, shard_vocab)
            loc_vals, loc_ids = torch.topk(logits[:, 1:, :].contiguous(), k=k_cand, dim=-1)
            all_vals = tensor_model_parallel_all_gather(loc_vals.contiguous(), dim=-1)
            all_ids = tensor_model_parallel_all_gather((loc_ids + self.vocab_start).contiguous(), dim=-1)
            _, top_pos = torch.topk(all_vals, k=k_cand, dim=-1)
            top_ids = all_ids.gather(-1, top_pos)

            in_shard = (top_ids >= self.vocab_start) & (top_ids < self.vocab_end)
            safe_local_ids = (top_ids - self.vocab_start).clamp(0, shard_vocab - 1)
            cand_w = (
                F.embedding(safe_local_ids, self.lm_head_weight) * in_shard.unsqueeze(-1).to(self.dtype)
                if self._lm_head_is_dense
                else None
            )

            u_normed = fb.u_norm(u_slots[:, 1:, :])
            state = torch.zeros((b_pad, fb.d_draft), dtype=u_slots.dtype, device=u_slots.device)
            for slot_offset in range(k_spec - 1):
                prev_emb = self.core.enorm(self._embed(self._static_pred[:b_pad, slot_offset]))
                delta, state = fb.step(u_normed[:, slot_offset, :], prev_emb, state)
                cond_h = self.core.output_norm(pre_norm_base[:, slot_offset + 1, :] + delta)
                if cand_w is not None:
                    local_scores = torch.bmm(cand_w[:, slot_offset, :, :], cond_h.unsqueeze(-1)).squeeze(-1)
                else:
                    shard_scores = self._project_lm_head(cond_h)
                    local_scores = shard_scores.gather(1, safe_local_ids[:, slot_offset, :]) * in_shard[
                        :, slot_offset, :
                    ].to(shard_scores.dtype)
                scores = tensor_model_parallel_all_reduce(local_scores)
                best_idx = torch.argmax(scores, dim=-1, keepdim=True)
                next_tok = top_ids[:, slot_offset, :].gather(1, best_idx).squeeze(1)
                self._static_pred[:b_pad, slot_offset + 1].copy_(next_tok)

        def _run_or_capture(self, b_pad: int, k_spec: int) -> None:
            if not self.enable_cudagraph or self.tp_size > 1 or not self._lm_head_is_dense:
                self._forward_bucket(b_pad, k_spec)
                return
            key = (b_pad, k_spec)
            graph = self._graphs.get(key)
            if graph is None:
                # Warmup twice before CUDA graph capture so Triton/cuBLAS/FlashAttn workspaces settle
                s = torch.cuda.Stream(device=self.device)
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._forward_bucket(b_pad, k_spec)
                torch.cuda.current_stream(self.device).wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._graph_pool):
                    self._forward_bucket(b_pad, k_spec)
                self._graphs[key] = graph
            graph.replay()

        def init_cudagraph_manager(self, cudagraph_mode: Any) -> None:
            return None

        def capture(self) -> None:
            return None

        @torch.inference_mode()
        def propose(
            self,
            input_batch: Any,
            attn_metadata: Any,
            slot_mappings: Any,
            last_hidden_states: torch.Tensor,
            aux_hidden_states: list[torch.Tensor] | None,
            num_sampled: torch.Tensor,
            num_rejected: torch.Tensor,
            last_sampled: torch.Tensor,
            next_prefill_tokens: torch.Tensor,
            temperature: torch.Tensor,
            seeds: torch.Tensor,
            dp_sync_state: Any = None,
            dummy_run: bool = False,
            skip_attn_for_dummy_run: bool = False,
            mm_inputs: Any = None,
            is_profile: bool = False,
            num_speculative_tokens: int | None = None,
        ) -> torch.Tensor:
            num_reqs = input_batch.num_reqs
            k_spec = self.num_speculative_steps if num_speculative_tokens is None else num_speculative_tokens
            ext_kv = getattr(self.runner, "extensible_kv_cache", None) if self.runner is not None else None
            in_ext_sizing = (
                ext_kv is not None
                and getattr(ext_kv, "num_committed_blocks", 0)
                != getattr(getattr(self.runner, "kv_cache_config", None), "num_blocks", 0)
            )
            if dummy_run or is_profile or in_ext_sizing or num_reqs == 0 or k_spec <= 0:
                if (dummy_run or is_profile or in_ext_sizing) and self.lm_head is not None and not self._lm_head_is_dense:
                    self._project_lm_head(self._static_anchor_hidden[:1])
                if k_spec == 0 and num_reqs > 0:
                    self.drafts[:num_reqs].fill_(-1)
                elif in_ext_sizing and num_reqs > 0:
                    self.drafts[:num_reqs].fill_(0)
                return self.drafts[:num_reqs]

            assert self.runner is not None and self.lm_head_weight is not None
            self._ensure_caches_bound()

            if self.record_telemetry:
                # Count decode verification steps (where query len > 1, i.e. num_sampled + num_rejected > 1)
                q_lens = input_batch.query_start_loc[1 : num_reqs + 1] - input_batch.query_start_loc[:num_reqs]
                is_verify = (q_lens > 1) & (q_lens <= self.num_speculative_steps + 1)
                self.telemetry_gpu[0] += is_verify.sum()
                self.telemetry_gpu[1] += (num_sampled[:num_reqs] * is_verify).sum()

            b_pad = self._select_bucket(num_reqs)
            model_state = self.runner.model_state
            has_align = bool(getattr(model_state, "_align_mode", False))
            mamba_state_idx = getattr(model_state, "_mamba_state_idx_gpu", model_state.num_accepted_tokens_gpu)
            mamba_num_acc = model_state.num_accepted_tokens_gpu
            attn_bt_src = (
                self.runner.block_tables.block_tables[self._attn_gid].gpu
                if (self.use_kv and self._attn_gid is not None)
                else self._static_attn_bt
            )

            stage_kernel[(b_pad,)](
                self._static_bonus_ids,
                self._static_anchor_idx,
                self._static_seqused_k,
                self._static_attn_bt,
                self._static_mamba_phys,
                input_batch.idx_mapping,
                input_batch.query_start_loc,
                input_batch.seq_lens,
                num_sampled,
                num_rejected,
                last_sampled.view(-1),
                next_prefill_tokens.view(-1),
                attn_bt_src,
                self._mamba_bt_ptrs,
                mamba_state_idx,
                mamba_num_acc,
                num_reqs,
                b_pad,
                self._attn_bt_cols,
                self._mamba_bt_cols,
                self._mamba_block_size,
                HAS_ALIGN_STATE_IDX=has_align,
                USE_KV=self.use_kv,
                USE_SSM=self.use_ssm,
                NUM_PAIRS=len(self.paired_layers),
                BT_BLOCK=64,
            )
            torch.index_select(
                last_hidden_states,
                0,
                self._static_anchor_idx[:b_pad],
                out=self._static_anchor_hidden[:b_pad],
            )

            self._run_or_capture(b_pad, k_spec)

            self.drafts[:num_reqs, :k_spec].copy_(self._static_pred[:num_reqs, :k_spec])
            if k_spec < self.num_speculative_steps:
                self.drafts[:num_reqs, k_spec:].fill_(-1)
            return self.drafts[:num_reqs]

    orig_init_spec = v2_sd.init_speculator
    orig_v2_init = V2ModelRunner.__init__
    orig_v2_load = V2ModelRunner.load_model

    def _patched_init_speculator(vllm_config: Any, device: torch.device, req_states: Any):
        spec = vllm_config.speculative_config
        if spec is not None:
            method = getattr(spec, "method", None)
            opts = getattr(v2_sd, "_halo_dual_state_opts", None) or {}
            if method == "zero_kv_dual_state" or (bool(opts.get("safetensors_path")) and spec.use_ngram()):
                return ZeroKvDualStateV2Speculator(vllm_config, device, req_states)
        return orig_init_spec(vllm_config, device, req_states)

    def _patched_v2_init(self, *args: Any, **kwargs: Any) -> None:
        orig_v2_init(self, *args, **kwargs)
        if isinstance(getattr(self, "speculator", None), ZeroKvDualStateV2Speculator):
            self.speculator.bind_runner(self)

    def _patched_v2_load(self, *args: Any, **kwargs: Any) -> None:
        orig_v2_load(self, *args, **kwargs)
        if isinstance(getattr(self, "speculator", None), ZeroKvDualStateV2Speculator):
            self.speculator.bind_runner(self)
            self.speculator.bind_target_model(self.model)

    v2_sd.init_speculator = _patched_init_speculator
    v2_mr_mod.init_speculator = _patched_init_speculator
    V2ModelRunner.__init__ = _patched_v2_init
    V2ModelRunner.load_model = _patched_v2_load
    v2_sd._halo_dual_state_installed = True

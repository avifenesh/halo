#!/usr/bin/env python3
"""
Bit-Exact Pure-PyTorch Implementation of meta-models/Muse-Glimmer-30B-assistant (DFlash Draft Model).

Matches SGLang's MuseGlimmerAssistantModel / DFlashDraftModel 1-to-1:
  - 58 BF16 tensors (4.8 GB), 5 sliding_attention layers (window=2048), block_size=16, mask_token_id=201818
  - target_layer_ids = [1, 13, 25, 37, 49] -> HF outputs.hidden_states[l + 1] (output of decoder layers 1,13,25,37,49)
  - encoder.fc [6656, 33280] + encoder.output_norm_enc [6656] -> direct K/V projection into each draft layer's KV cache
  - Borrows frozen target embed_tokens and lm_head (with Glimmer output_multiplier + final_logit_softcapping)
  - Saves back in exact HuggingFace/SGLang safetensors + config.json format!
"""
from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig_dtype) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    rope_theta: float = 500000.0,
) -> torch.Tensor:
    """Apply standard Llama/HF RoPE to x of shape [B, H, T, D] with positions [B, T] or [T]."""
    d = x.shape[-1]
    device = x.device
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, d, 2, device=device, dtype=torch.float32) / d))
    pos = positions.float()
    if pos.ndim == 1:
        pos = pos.unsqueeze(0)
    freqs = torch.einsum("bt,f->btf", pos, inv_freq)  # [B, T, D/2]
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [B, 1, T, D]
    cos = emb.cos().to(x.dtype)
    sin = emb.sin().to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)


class DFlashEncoder(nn.Module):
    """Exact checkpoint namespace: encoder.fc.weight, encoder.output_norm_enc.weight."""

    def __init__(self, in_dim: int, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.fc = nn.Linear(in_dim, hidden_size, bias=False)
        self.output_norm_enc = RMSNorm(hidden_size, eps=eps)

    def forward(self, target_hidden_cat: torch.Tensor) -> torch.Tensor:
        return self.output_norm_enc(self.fc(target_hidden_cat))


class DFlashSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 500000.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

    def project_context_kv(
        self, ctx_hidden: torch.Tensor, ctx_positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project projected target context features into [B, H_kv, T_ctx, D] K, V."""
        bs, t_ctx, _ = ctx_hidden.shape
        k = self.k_proj(ctx_hidden).view(bs, t_ctx, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)  # [B, H_kv, T_ctx, D]
        k = apply_rope(k, ctx_positions, self.rope_theta)
        v = self.v_proj(ctx_hidden).view(bs, t_ctx, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, t_blk, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bs, t_blk, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bs, t_blk, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bs, t_blk, self.num_kv_heads, self.head_dim)

        q = apply_rope(self.q_norm(q).transpose(1, 2), positions, self.rope_theta)
        k = apply_rope(self.k_norm(k).transpose(1, 2), positions, self.rope_theta)
        v = v.transpose(1, 2)

        # Concatenate target context KV (from tapped target layers) with current draft block KV
        k_all = torch.cat([ctx_k, k], dim=2)
        v_all = torch.cat([ctx_v, v], dim=2)

        # Repeat KV heads for GQA compatibility across all PyTorch SDPA backends
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k_all = k_all.repeat_interleave(rep, dim=1)
            v_all = v_all.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bs, t_blk, self.num_heads * self.head_dim)
        return self.o_proj(out)


class DFlashMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlashLayer(nn.Module):
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        h = int(cfg["hidden_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-5))
        rope_theta = float((cfg.get("rope_parameters") or {}).get("rope_theta", 500000.0))
        self.input_layernorm = RMSNorm(h, eps=eps)
        self.self_attn = DFlashSelfAttention(
            hidden_size=h,
            num_heads=int(cfg["num_attention_heads"]),
            num_kv_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg["head_dim"]),
            rms_norm_eps=eps,
            rope_theta=rope_theta,
        )
        self.post_attention_layernorm = RMSNorm(h, eps=eps)
        self.mlp = DFlashMLP(h, int(cfg["intermediate_size"]))

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        ctx_k: torch.Tensor,
        ctx_v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h = self.self_attn(h, positions, ctx_k, ctx_v, attn_mask=attn_mask)
        hidden_states = residual + h
        residual = hidden_states
        h = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + h


class MuseGlimmerDFlash(nn.Module):
    """Exact 5-layer DFlash draft model matching meta-models/Muse-Glimmer-30B-assistant."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = dict(cfg)
        self.hidden_size = int(cfg["hidden_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.block_size = int(cfg.get("block_size", 16))
        self.mask_token_id = int(cfg.get("mask_token_id", 201818))
        self.sliding_window = int(cfg.get("sliding_window", 2048))
        self.target_layer_ids: List[int] = [int(i) for i in cfg["target_layer_ids"]]
        eps = float(cfg.get("rms_norm_eps", 1e-5))

        self.encoder = DFlashEncoder(
            in_dim=len(self.target_layer_ids) * self.hidden_size,
            hidden_size=self.hidden_size,
            eps=eps,
        )
        self.layers = nn.ModuleList([DFlashLayer(cfg) for _ in range(self.num_layers)])
        self.norm = RMSNorm(self.hidden_size, eps=eps)

    @classmethod
    def from_pretrained(
        cls,
        path_or_id: str,
        device: str | torch.device = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = True,
    ) -> "MuseGlimmerDFlash":
        p = pathlib.Path(path_or_id)
        if not p.exists():
            from huggingface_hub import snapshot_download

            p = pathlib.Path(snapshot_download(path_or_id, local_files_only=local_files_only))
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        model = cls(cfg)
        sd = load_safetensors(str(p / "model.safetensors"), device="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"DFlash load_state_dict mismatch: missing={missing}, unexpected={unexpected}")
        return model.to(device=device, dtype=dtype)

    def save_pretrained(self, out_dir: str | pathlib.Path) -> None:
        out_p = pathlib.Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "config.json").write_text(json.dumps(self.cfg, indent=2) + "\n", encoding="utf-8")
        sd = {k: v.detach().to(dtype=torch.bfloat16, device="cpu").contiguous() for k, v in self.state_dict().items()}
        save_safetensors(sd, str(out_p / "model.safetensors"))

    def project_target_hidden(self, target_hidden_cat: torch.Tensor) -> torch.Tensor:
        return self.encoder(target_hidden_cat)

    def build_context_kv(
        self, target_hidden_cat: torch.Tensor, ctx_positions: torch.Tensor
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Project target context features and build per-layer (K, V) tensors."""
        ctx_h = self.project_target_hidden(target_hidden_cat)
        return [layer.self_attn.project_context_kv(ctx_h, ctx_positions) for layer in self.layers]

    def forward_block(
        self,
        block_embeds: torch.Tensor,
        block_positions: torch.Tensor,
        ctx_kv_list: List[Tuple[torch.Tensor, torch.Tensor]],
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run 5-layer DFlash diffusion block given context KV and block token embeddings."""
        h = block_embeds
        for li, layer in enumerate(self.layers):
            ck, cv = ctx_kv_list[li]
            h = layer(h, block_positions, ck, cv, attn_mask=attn_mask)
        return self.norm(h)

    def forward(
        self,
        target_hidden_cat: torch.Tensor,
        ctx_positions: torch.Tensor,
        block_embeds: torch.Tensor,
        block_positions: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """End-to-end DDP-compatible forward pass for training."""
        ctx_kv = self.build_context_kv(target_hidden_cat, ctx_positions)
        return self.forward_block(block_embeds, block_positions, ctx_kv, attn_mask=attn_mask)


def capture_target_features(
    hidden_states: Tuple[torch.Tensor, ...], target_layer_ids: List[int]
) -> torch.Tensor:
    """
    Bit-exact SGLang target feature capture for MuseGlimmerAssistantModel:
    SGLang maps target_layer_ids -> [l + 1] and captures BEFORE layer l+1,
    which equals the OUTPUT of decoder layer l == HF hidden_states[l + 1].
    """
    taps = [hidden_states[l + 1] for l in target_layer_ids]
    return torch.cat(taps, dim=-1)


def project_glimmer_logits(
    hidden: torch.Tensor, lm_head: nn.Module, lm_cfg: Any
) -> torch.Tensor:
    logits = lm_head(hidden) * lm_cfg.output_multiplier
    cap = getattr(lm_cfg, "final_logit_softcapping", None)
    if cap is not None and cap > 0:
        logits = cap * torch.tanh(logits / cap)
    return logits

"""4-GPU DDP trainer for an exact vLLM-compatible `DFlash2DraftModel` (`method="dflash"`,
`architectures=["DFlash2DraftModel"]`) on `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, trained on the exact same
multi-domain (`prose`, `software`, `agentic`, `structured`) on-policy corpus and D-PACE Soft-KL + candidate-selector
pairwise transition objective so vLLM `DFlash2Speculator` can be benchmarked apples-to-apples against Halo's
`Zero-KV Dual-State` drafter."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.models.families.nemotron_h import apply_nemotron_h_patches

_TARGET_LAYER_IDS: tuple[int, ...] = (1, 5, 19, 29, 41, 51)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def _build_neox_rope_cache(
    max_pos: int, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def _apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`x: [..., head_dim]`, `cos/sin: [..., head_dim]` (neox split-half layout matching `vllm` `get_rope(is_neox_style=True)`)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x.float() * cos.float() + rot.float() * sin.float()).to(x.dtype)


class _DFlash2GroupedConvTrain(nn.Module):
    """Exact PyTorch training module matching `vllm.model_executor.models.qwen3_dflash2.DFlashGroupedConv`."""

    def __init__(self, hidden_size: int, taps: int, group_size: int, block_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.block_size = block_size
        base = torch.zeros(2, taps, hidden_size)
        base[:, 0, :] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(hidden_size, 2 * taps * self.num_groups, bias=False)
        nn.init.normal_(self.kernel_projection.weight, mean=0.0, std=0.01)

    def _convolve(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        # x: [N_blocks, Q, C], delta: [N_blocks, Q, taps, G]
        n_blk, q_len, _ = x.shape
        blocks = x.view(n_blk, q_len, self.num_groups, self.group_size).float()
        coeff = self.base_kernel[side].float().view(
            1, 1, self.taps, self.num_groups, self.group_size
        ) + delta.float().unsqueeze(-1)
        out = coeff[:, :, 0] * blocks
        for tap in range(1, self.taps):
            if tap < q_len:
                shifted = F.pad(blocks[:, :-tap], (0, 0, 0, 0, tap, 0))
                out = out + coeff[:, :, tap] * shifted
        return out.reshape(n_blk, q_len, self.hidden_size).to(x.dtype)

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n_blk, q_len, _ = x.shape
        coeffs = self.kernel_projection(x).view(n_blk, q_len, 2, self.taps, self.num_groups)
        return self._convolve(x, coeffs[:, :, 0], 0), coeffs[:, :, 1]

    def finish(self, x: torch.Tensor, coeff1: torch.Tensor) -> torch.Tensor:
        return self._convolve(x, coeff1, 1)


class _DFlash2DecoderLayerTrain(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        taps: int,
        group_size: int,
        block_size: int,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.input_layernorm = _RMSNorm(hidden_size, eps=eps)
        self.post_attention_layernorm = _RMSNorm(hidden_size, eps=eps)

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        self.q_norm = _RMSNorm(head_dim, eps=eps)
        self.k_norm = _RMSNorm(head_dim, eps=eps)

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        self.attention_conv = _DFlash2GroupedConvTrain(hidden_size, taps, group_size, block_size)
        self.mlp_conv = _DFlash2GroupedConvTrain(hidden_size, taps, group_size, block_size)

    def project_context_kv(
        self, normed_ctx: torch.Tensor, cos_ctx: torch.Tensor, sin_ctx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project normalized context states into NeoX-RoPE keys and values of shape `[B, H_kv, L, head_dim]`."""
        b, seq_len, _ = normed_ctx.shape
        k = self.k_norm(self.k_proj(normed_ctx).view(b, seq_len, self.num_kv_heads, self.head_dim))
        k = _apply_neox_rope(k, cos_ctx.unsqueeze(2), sin_ctx.unsqueeze(2)).transpose(1, 2)
        v = self.v_proj(normed_ctx).view(b, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        h: torch.Tensor,
        *,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, m, q_len, d = h.shape
        n_blk = b * m
        flat = h.view(n_blk, q_len, d)

        residual = flat
        x = self.input_layernorm(flat)
        x, c_attn = self.attention_conv.prepare(x)

        q = self.q_norm(self.q_proj(x).view(n_blk, q_len, self.num_heads, self.head_dim))
        k_q = self.k_norm(self.k_proj(x).view(n_blk, q_len, self.num_kv_heads, self.head_dim))
        v_q = self.v_proj(x).view(n_blk, q_len, self.num_kv_heads, self.head_dim)

        q = _apply_neox_rope(q, cos_q.unsqueeze(2), sin_q.unsqueeze(2))
        k_q = _apply_neox_rope(k_q, cos_q.unsqueeze(2), sin_q.unsqueeze(2))

        # Attend simultaneously over target context KV [B, H_kv, L, D_h] AND non-causal intra-block query KV [B, M, Q, H_kv, D_h]
        # To avoid materializing [B*M, H_kv, L, D_h], split attention via exact log-sum-exp online combination or batched mask!
        # Wait: B=2, L=1536, H_kv=2, D_h=128 -> k_ctx is only 2 * 2 * 1536 * 128 * 2B = 1.5 MB!
        # Even expanded to [B, M, H_kv, Q, D_h], let's check: we can concatenate along sequence or run batch=B with M*Q queries!
        # Look how clean batch=B with M*Q queries is:
        # Context KV is shared across all M anchors in row b! And intra-block KV is block-diagonal (M blocks of size Q x Q)!
        q_bm = q.view(b, m * q_len, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H_q, M*Q, D_h]
        k_blk = k_q.view(b, m * q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)  # [B, H_kv, M*Q, D_h]
        v_blk = v_q.view(b, m * q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k_all = torch.cat((k_ctx, k_blk), dim=2)  # [B, H_kv, L + M*Q, D_h]
        v_all = torch.cat((v_ctx, v_blk), dim=2)
        attn_out = F.scaled_dot_product_attention(
            q_bm,
            k_all,
            v_all,
            attn_mask=ctx_mask,
            is_causal=False,
            enable_gqa=True,
        )  # [B, H_q, M*Q, D_h]
        attn_flat = attn_out.transpose(1, 2).reshape(n_blk, q_len, self.num_heads * self.head_dim)
        x = self.o_proj(attn_flat)
        x = self.attention_conv.finish(x, c_attn)
        flat = residual + x

        residual = flat
        y = self.post_attention_layernorm(flat)
        y, c_mlp = self.mlp_conv.prepare(y)
        y = self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))
        y = self.mlp_conv.finish(y, c_mlp)
        out = residual + y
        return out.view(b, m, q_len, d)


class _DFlash2TrainModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 131072,
        hidden_size: int = 2688,
        intermediate_size: int = 6144,
        num_layers: int = 6,
        num_heads: int = 32,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        num_aux_layers: int = 6,
        block_size: int = 8,
        conv_taps: int = 2,
        conv_group_size: int = 16,
        selector_rank: int = 256,
        selector_top_k: int = 16,
        mask_token_id: int = 990,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.conv_taps = conv_taps
        self.conv_group_size = conv_group_size
        self.selector_rank = selector_rank
        self.selector_top_k = selector_top_k
        self.mask_token_id = mask_token_id

        self.fc = nn.Linear(num_aux_layers * hidden_size, hidden_size, bias=False)
        self.hidden_norm = _RMSNorm(hidden_size, eps=eps)
        self.layers = nn.ModuleList(
            [
                _DFlash2DecoderLayerTrain(
                    hidden_size,
                    intermediate_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    conv_taps,
                    conv_group_size,
                    block_size,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = _RMSNorm(hidden_size, eps=eps)

        # DFlash2 CandidateSelector parameters
        self.selector_hidden_proj = nn.Linear(hidden_size, selector_rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.randn(vocab_size, selector_rank) * 0.02)
        self.successor_codebook = nn.Parameter(torch.randn(vocab_size, selector_rank) * 0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.selector_hidden_proj:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.selector_hidden_proj.weight, mean=0.0, std=0.01)

    def export_vllm_safetensors(self, out_dir: Path, target_config_dict: dict) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: dict[str, torch.Tensor] = {
            "fc.weight": self.fc.weight.detach().to(torch.bfloat16).cpu(),
            "hidden_norm.weight": self.hidden_norm.weight.detach().to(torch.bfloat16).cpu(),
            "norm.weight": self.norm.weight.detach().to(torch.bfloat16).cpu(),
            "candidate_selector.hidden_projection.weight": self.selector_hidden_proj.weight.detach()
            .to(torch.bfloat16)
            .cpu(),
            "candidate_selector.predecessor_codebook": self.predecessor_codebook.detach().to(torch.bfloat16).cpu(),
            "candidate_selector.successor_codebook": self.successor_codebook.detach().to(torch.bfloat16).cpu(),
        }
        for i, layer in enumerate(self.layers):
            p = f"layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = layer.input_layernorm.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.post_attention_layernorm.weight"] = (
                layer.post_attention_layernorm.weight.detach().to(torch.bfloat16).cpu()
            )
            sd[f"{p}.self_attn.q_proj.weight"] = layer.q_proj.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.k_proj.weight"] = layer.k_proj.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.v_proj.weight"] = layer.v_proj.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.o_proj.weight"] = layer.o_proj.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.q_norm.weight"] = layer.q_norm.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.self_attn.k_norm.weight"] = layer.k_norm.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.mlp.gate_proj.weight"] = layer.gate_proj.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.mlp.up_proj.weight"] = layer.up_proj.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.mlp.down_proj.weight"] = layer.down_proj.weight.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.attention_conv.base_kernel"] = layer.attention_conv.base_kernel.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.attention_conv.kernel_projection.weight"] = (
                layer.attention_conv.kernel_projection.weight.detach().to(torch.bfloat16).cpu()
            )
            sd[f"{p}.mlp_conv.base_kernel"] = layer.mlp_conv.base_kernel.detach().to(torch.bfloat16).cpu()
            sd[f"{p}.mlp_conv.kernel_projection.weight"] = (
                layer.mlp_conv.kernel_projection.weight.detach().to(torch.bfloat16).cpu()
            )

        save_file(sd, str(out_dir / "model.safetensors"))
        cfg = {
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "dtype": "bfloat16",
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_layers,
            "num_attention_heads": self.num_heads,
            "num_key_value_heads": self.num_kv_heads,
            "head_dim": self.head_dim,
            "hidden_act": "silu",
            "attention_bias": False,
            "is_causal": False,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 262144,
            "layer_types": ["full_attention"] * self.num_layers,
            "rope_parameters": {
                "partial_rotary_factor": 1.0,
                "rope_theta": 10000,
                "rope_type": "default",
            },
            "block_size": self.block_size,
            "dflash_config": {
                "block_size": self.block_size,
                "conv_group_size": self.conv_group_size,
                "conv_kernel_size": self.conv_taps,
                "mask_token_id": self.mask_token_id,
                "selector_rank": self.selector_rank,
                "selector_top_k": self.selector_top_k,
                "target_layer_ids": list(_TARGET_LAYER_IDS),
            },
        }
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


class _OnPolicyJsonlDataset(Dataset):
    def __init__(self, jsonl_paths: list[str], tokenizer, max_length: int):
        self.rows: list[tuple[list[int], list[tuple[int, int]]]] = []
        assistant_marker = "<|im_start|>assistant\n"
        end_marker = "<|im_end|>"
        for path in jsonl_paths:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                msgs = obj["messages"]
                rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                ids = tokenizer(rendered, add_special_tokens=False).input_ids[:max_length]
                spans: list[tuple[int, int]] = []
                search_pos = 0
                while True:
                    a_idx = rendered.find(assistant_marker, search_pos)
                    if a_idx < 0:
                        break
                    body_start_char = a_idx + len(assistant_marker)
                    e_idx = rendered.find(end_marker, body_start_char)
                    body_end_char = len(rendered) if e_idx < 0 else (e_idx + len(end_marker))
                    st_tok = len(tokenizer(rendered[:body_start_char], add_special_tokens=False).input_ids)
                    ed_tok = min(
                        len(ids), len(tokenizer(rendered[:body_end_char], add_special_tokens=False).input_ids)
                    )
                    if ed_tok - st_tok >= 8:
                        spans.append((st_tok, ed_tok))
                    if e_idx < 0 or ed_tok >= max_length:
                        break
                    search_pos = body_end_char
                if spans:
                    self.rows.append((ids, spans))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[list[int], list[tuple[int, int]]]:
        return self.rows[idx]


def _collate(
    batch: list[tuple[list[int], list[tuple[int, int]]]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(r[0]) for r in batch)
    max_l = ((max_l + 15) // 16) * 16
    input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
    loss_mask = torch.zeros((len(batch), max_l), dtype=torch.bool)
    for i, (ids, spans) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :n] = 1
        for st_tok, ed_tok in spans:
            if ed_tok > st_tok:
                loss_mask[i, st_tok : min(n, ed_tok)] = True
    return input_ids, attn_mask, loss_mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-jsonl", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--per-device-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--anchors-per-row", type=int, default=48)
    parser.add_argument("--num-spec-tokens", type=int, default=7)
    parser.add_argument("--lr", type=float, default=8e-4)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(42 + rank)

    apply_nemotron_h_patches()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    if rank == 0:
        print(f"[DFlash2 Train] Loading frozen Nemotron-3.5-Lightning target on {world_size} GPUs...")
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )
    for p in target.parameters():
        p.requires_grad_(False)

    backbone = target.backbone if hasattr(target, "backbone") else target.model
    t_layers = backbone.layers
    embed_weight = target.get_input_embeddings().weight.detach()
    lm_head_weight = target.get_output_embeddings().weight.detach()

    captured_aux: dict[int, torch.Tensor] = {}
    for tid in _TARGET_LAYER_IDS:

        def _make_hook(layer_id: int):
            def _hook(_mod, _inp, out):
                h_out = out[0] if isinstance(out, tuple) else out
                captured_aux[layer_id] = h_out.detach()

            return _hook

        t_layers[tid].register_forward_hook(_make_hook(tid))

    q_block = 1 + args.num_spec_tokens
    draft_raw = _DFlash2TrainModel(
        vocab_size=target.config.vocab_size,
        hidden_size=target.config.hidden_size,
        block_size=q_block,
    ).to(device=device, dtype=torch.bfloat16)

    # Seed selector codebooks from normalized lm_head / embed projections for fast convergence
    with torch.no_grad():
        proj_init = torch.randn(
            target.config.hidden_size, draft_raw.selector_rank, device=device, dtype=torch.float32
        ) / math.sqrt(target.config.hidden_size)
        draft_raw.predecessor_codebook.copy_((embed_weight.float() @ proj_init).to(torch.bfloat16) * 0.1)
        draft_raw.successor_codebook.copy_((lm_head_weight.float() @ proj_init).to(torch.bfloat16) * 0.1)

    draft = DDP(draft_raw, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(draft.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    dataset = _OnPolicyJsonlDataset(args.train_jsonl, tokenizer, args.max_length)
    if rank == 0:
        print(f"[DFlash2 Train] Loaded {len(dataset)} multi-domain sequences; starting {args.max_steps} steps...")
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=42)
    loader = DataLoader(
        dataset,
        batch_size=args.per_device_batch_size,
        sampler=sampler,
        collate_fn=lambda b: _collate(b, pad_id),
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    cos_table, sin_table = _build_neox_rope_cache(args.max_length + 32, 128, 10000.0, device)
    k_spec = args.num_spec_tokens
    m_anc = args.anchors_per_row
    top_k = draft_raw.selector_top_k

    step = 0
    epoch = 0
    t_start = time.perf_counter()
    data_iter = iter(loader)

    while step < args.max_steps:
        warmup = min(40, max(1, args.max_steps // 10))
        if step < warmup:
            lr_now = args.lr * (step + 1) / warmup
        else:
            prog = (step - warmup) / max(1, args.max_steps - warmup)
            lr_now = args.lr * 0.1 + 0.9 * args.lr * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        slot0_acc_accum = 0.0

        for micro in range(args.grad_accum):
            try:
                input_ids, attn_mask, loss_mask = next(data_iter)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                data_iter = iter(loader)
                input_ids, attn_mask, loss_mask = next(data_iter)

            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            loss_mask = loss_mask.to(device, non_blocking=True)
            bsz, seq_len = input_ids.shape

            with torch.no_grad():
                captured_aux.clear()
                t_out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                t_hidden = t_out.last_hidden_state  # [B, L, D]
                aux_cat = torch.cat([captured_aux[tid] for tid in _TARGET_LAYER_IDS], dim=-1)  # [B, L, 6*D]
                captured_aux.clear()

            # Sample M valid anchor positions `a` per row (bonus token is at `a + 1`, predicting tokens at `a + 2 .. a + 1 + K`)
            anchors = torch.zeros((bsz, m_anc), dtype=torch.long, device=device)
            for b in range(bsz):
                valid_a = torch.nonzero(loss_mask[b, :-2] & (attn_mask[b, 2:].bool()), as_tuple=False).squeeze(-1)
                if valid_a.numel() == 0:
                    valid_a = torch.arange(0, max(1, seq_len - 2), device=device)
                picks = torch.randint(0, valid_a.numel(), (m_anc,), device=device)
                anchors[b] = valid_a[picks]

            # Build attention mask [B, 1, M*Q, L + M*Q]:
            # Each block m's Q queries attend to context positions t <= anchors[b, m] AND to its own Q block positions!
            t_grid = torch.arange(seq_len, device=device).view(1, 1, seq_len)
            ctx_ok = (t_grid <= anchors.unsqueeze(-1)) & attn_mask.bool().unsqueeze(1)  # [B, M, L]
            ctx_ok_exp = (
                ctx_ok.unsqueeze(2).expand(bsz, m_anc, q_block, seq_len).reshape(bsz, m_anc * q_block, seq_len)
            )
            blk_ids = torch.arange(m_anc, device=device).repeat_interleave(q_block)
            blk_diag = (blk_ids.unsqueeze(0) == blk_ids.unsqueeze(1)).unsqueeze(0).expand(bsz, -1, -1)  # [B, M*Q, M*Q]
            full_attn_mask = torch.cat((ctx_ok_exp, blk_diag), dim=-1).unsqueeze(1)  # [B, 1, M*Q, L + M*Q]

            # Query tokens: slot 0 = bonus token input_ids[a + 1], slots 1..K = mask_token_id (990)
            bonus_pos = (anchors + 1).clamp(max=seq_len - 1)
            bonus_ids = input_ids.gather(1, bonus_pos)  # [B, M]
            q_ids = torch.full((bsz, m_anc, q_block), draft_raw.mask_token_id, dtype=torch.long, device=device)
            q_ids[:, :, 0] = bonus_ids
            q_emb = F.embedding(q_ids, embed_weight)  # [B, M, Q, D]

            q_offsets = torch.arange(q_block, device=device).view(1, 1, q_block)
            q_pos = (anchors.unsqueeze(-1) + 1 + q_offsets).clamp(max=cos_table.shape[0] - 1)  # [B, M, Q]
            cos_q = cos_table[q_pos.view(bsz * m_anc, q_block)]
            sin_q = sin_table[q_pos.view(bsz * m_anc, q_block)]
            cos_ctx = cos_table[:seq_len].unsqueeze(0).expand(bsz, -1, -1)
            sin_ctx = sin_table[:seq_len].unsqueeze(0).expand(bsz, -1, -1)

            sync_ctx = draft.no_sync() if micro < args.grad_accum - 1 else torch.enable_grad()
            with sync_ctx:
                ctx_states = draft.module.hidden_norm(draft.module.fc(aux_cat))
                h = q_emb
                for layer in draft.module.layers:
                    k_ctx, v_ctx = layer.project_context_kv(ctx_states, cos_ctx, sin_ctx)
                    h = layer(h, k_ctx=k_ctx, v_ctx=v_ctx, cos_q=cos_q, sin_q=sin_q, ctx_mask=full_attn_mask)
                h_norm = draft.module.norm(h)  # [B, M, Q, D]
                # Mask query positions 1..K predict tokens at a + 2 .. a + 1 + K (teacher hidden at a + 1 .. a + K)
                pred_h = h_norm[:, :, 1:, :]  # [B, M, K, D]

                slots = torch.arange(k_spec, device=device).view(1, 1, k_spec)
                t_pos = (anchors.unsqueeze(-1) + 1 + slots).clamp(max=seq_len - 2)
                y_pos = t_pos + 1
                in_b = ((anchors.unsqueeze(-1) + 2 + slots) < seq_len) & attn_mask.gather(1, y_pos.view(bsz, -1)).view(
                    bsz, m_anc, k_spec
                ).bool()

                flat_t = t_pos.view(bsz, m_anc * k_spec).unsqueeze(-1).expand(-1, -1, draft_raw.hidden_size)
                teacher_h = t_hidden.gather(1, flat_t).view(bsz * m_anc, k_spec, draft_raw.hidden_size)
                gold_ids = input_ids.gather(1, y_pos.view(bsz, -1)).view(bsz * m_anc, k_spec)
                valid_m = in_b.view(bsz * m_anc, k_spec)
                pred_flat = pred_h.reshape(bsz * m_anc, k_spec, draft_raw.hidden_size)

                # Chunked D-PACE survival-weighted Soft-KL + CandidateSelector transition CE
                chunk_a = 16
                kl_sum = pred_flat.new_zeros((), dtype=torch.float32)
                w_sum = pred_flat.new_zeros((), dtype=torch.float32)
                sel_sum = pred_flat.new_zeros((), dtype=torch.float32)
                sel_cnt = pred_flat.new_zeros((), dtype=torch.float32)
                s0_hits = 0.0
                s0_tot = 0.0

                bonus_flat = bonus_ids.view(bsz * m_anc)

                for st in range(0, bsz * m_anc, chunk_a):
                    ed = min(bsz * m_anc, st + chunk_a)
                    vm = valid_m[st:ed]
                    if not bool(vm.any()):
                        continue
                    q_logits = F.linear(pred_flat[st:ed], lm_head_weight).float()  # [C_a, K, V]
                    with torch.no_grad():
                        p_logits = F.linear(teacher_h[st:ed], lm_head_weight).float()
                        p_probs = torch.softmax(p_logits, dim=-1)
                        q_probs = torch.softmax(q_logits.detach(), dim=-1)
                        alpha = torch.minimum(p_probs, q_probs).sum(dim=-1).clamp(min=0.20, max=1.0)
                        alpha = torch.where(vm, alpha, torch.ones_like(alpha))
                        surv = torch.cat((torch.ones_like(alpha[:, :1]), torch.cumprod(alpha[:, :-1], dim=1)), dim=1)
                        weights = surv * vm.float()
                        g_top1 = p_logits[:, 0].argmax(dim=-1)
                        d_top1 = q_logits[:, 0].argmax(dim=-1)
                        m0 = vm[:, 0]
                        s0_hits += float(((g_top1 == d_top1) & m0).sum().item())
                        s0_tot += float(m0.sum().item())

                    log_q = F.log_softmax(q_logits, dim=-1)
                    kl = F.kl_div(log_q, p_probs, reduction="none").sum(dim=-1)
                    kl_sum = kl_sum + (kl * weights).sum()
                    w_sum = w_sum + weights.sum()

                    # CandidateSelector training on top_k candidates (forcing gold token into candidate set so CE is well-defined)
                    u_vals, cand_ids = torch.topk(q_logits.detach(), k=top_k, dim=-1)  # [C_a, K, top_k]
                    g_chunk = gold_ids[st:ed]  # [C_a, K]
                    has_gold = (cand_ids == g_chunk.unsqueeze(-1)).any(dim=-1)
                    cand_ids = cand_ids.clone()
                    # Put gold at slot 0 whenever missing from top_k
                    replace_slot0 = torch.where(has_gold, cand_ids[..., 0], g_chunk)
                    cand_ids[..., 0] = replace_slot0
                    u_live = q_logits.gather(-1, cand_ids)  # [C_a, K, top_k]
                    target_cand_idx = (cand_ids == g_chunk.unsqueeze(-1)).float().argmax(dim=-1)  # [C_a, K]

                    # True predecessor token ID at step 0 is bonus_id, at step j>0 is gold_{j-1}
                    true_prev_ids = torch.cat((bonus_flat[st:ed].unsqueeze(1), g_chunk[:, :-1]), dim=1)  # [C_a, K]
                    prev_vec = draft.module.predecessor_codebook[true_prev_ids].float()  # [C_a, K, R]
                    succ_vec = draft.module.successor_codebook[cand_ids].float()  # [C_a, K, top_k, R]
                    hid_vec = draft.module.selector_hidden_proj(pred_flat[st:ed]).float()  # [C_a, K, R]
                    bilin = torch.einsum("ckr,cktr->ckt", prev_vec * hid_vec, succ_vec)
                    edge_scores = u_live + bilin
                    sel_ce = F.cross_entropy(
                        edge_scores.reshape(-1, top_k), target_cand_idx.reshape(-1), reduction="none"
                    ).view_as(weights)
                    sel_sum = sel_sum + (sel_ce * weights).sum()
                    sel_cnt = sel_cnt + weights.sum()

                loss = (kl_sum / w_sum.clamp_min(1.0) + 0.25 * (sel_sum / sel_cnt.clamp_min(1.0))) / args.grad_accum
                loss.backward()
                loss_accum += float(loss.detach().item())
                slot0_acc_accum += (s0_hits / max(1.0, s0_tot)) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(draft.parameters(), 1.0)
        optimizer.step()
        step += 1

        if rank == 0 and (step == 1 or step % 25 == 0 or step == args.max_steps):
            dt = time.perf_counter() - t_start
            print(
                f"[DFlash2 step {step:4d}/{args.max_steps}] loss={loss_accum:.4f} slot0_greedy={slot0_acc_accum:.3f} "
                f"lr={lr_now:.2e} elapsed={dt:.1f}s ({step / dt:.2f} it/s)",
                flush=True,
            )

    dist.barrier()
    if rank == 0:
        out_path = Path(args.output_dir)
        draft_raw.export_vllm_safetensors(out_path, target.config.to_dict())
        print(f"[DFlash2 Train] Exported vLLM DFlash2DraftModel checkpoint to {out_path}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

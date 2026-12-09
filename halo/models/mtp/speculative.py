"""Lossless speculative decoding for :class:`ZeroKvDualStateHead` on hybrid Mamba-2/GDN + GQA trunks, with zero-copy
GQA KV rollback, sub-millisecond Mamba-2 accepted-prefix state commit, and MoE-HBM dynamic block-width selection."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.mtp.dual_state import ZeroKvDualStateHead
from halo.models.mtp.head import find_mtp_head


@dataclass
class SpeculativeDecodeResult:
    """Generated token sequence and telemetry from :func:`speculative_decode_dual_state`."""

    token_ids: torch.Tensor
    generated_tokens: int
    draft_steps: int
    total_drafted_tokens: int
    total_accepted_drafts: int
    mean_accepted_tokens_per_step: float
    mean_chosen_block_size: float
    elapsed_seconds: float
    tokens_per_second: float


def select_dynamic_block_width(
    slot_confidences: torch.Tensor,
    *,
    batch_size: int = 1,
    num_routed_experts: int = 128,
    experts_per_token: int = 6,
    moe_weight_fraction: float = 0.91,
    draft_overhead: float = 0.04,
    min_width: int = 1,
) -> int:
    """Choose block width ``gamma* in [min_width, gamma_max]`` maximizing expected tokens per unit MoE-HBM verify time.

    ``slot_confidences`` holds per-slot acceptance estimates ``alpha_hat_j in [0, 1]`` of shape ``[gamma_max]`` (or
    ``[B, gamma_max]``, averaged across active rows).
    """
    alphas = slot_confidences.float().mean(dim=0) if slot_confidences.dim() == 2 else slot_confidences.float()
    gamma_max = int(alphas.numel())
    if gamma_max <= 1:
        return 1

    survival = torch.cumprod(alphas.clamp(0.0, 1.0), dim=0)
    cumulative_gain = torch.cumsum(survival, dim=0)

    has_moe = num_routed_experts > 1 and experts_per_token > 0 and num_routed_experts > experts_per_token
    miss_prob = 1.0 - (experts_per_token / num_routed_experts) if has_moe else 0.0
    ar_expert_frac = max(1e-4, 1.0 - (miss_prob**batch_size)) if has_moe else 1.0
    fixed_frac = 1.0 - moe_weight_fraction if has_moe else 0.95

    best_gamma = max(1, min(min_width, gamma_max))
    best_efficiency = -1.0
    for gamma in range(best_gamma, gamma_max + 1):
        expected_tokens = 1.0 + float(cumulative_gain[gamma - 1].item())
        total_verify_tokens = batch_size * (1 + gamma)
        moe_ratio = ((1.0 - (miss_prob**total_verify_tokens)) / ar_expert_frac) if has_moe else 1.0
        verify_cost = fixed_frac + (moe_weight_fraction * moe_ratio if has_moe else 0.0) + 0.015 * gamma
        efficiency = expected_tokens / (draft_overhead + verify_cost)
        if efficiency > best_efficiency:
            best_efficiency = efficiency
            best_gamma = gamma
    return best_gamma


def _mamba2_mixers(model: nn.Module) -> dict[int, nn.Module]:
    backbone = backbone_with_layers(model)
    layers = decoder_layers(backbone)
    found: dict[int, nn.Module] = {}
    for idx, layer in enumerate(layers):
        mixer = getattr(layer, "mixer", None)
        if mixer is not None and hasattr(mixer, "A_log") and hasattr(mixer, "in_proj") and hasattr(mixer, "conv1d"):
            found[idx] = mixer
    return found


def _snapshot_recurrent_caches(cache: DynamicCache) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Clone only the constant-size ``(conv_state, recurrent_state)`` tensors (``O(1)`` memory, zero GQA KV copies)."""
    snap: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for idx, layer in enumerate(getattr(cache, "layers", ())):
        conv_store = getattr(layer, "conv_states", None)
        rec_store = getattr(layer, "recurrent_states", None)
        if (
            isinstance(conv_store, dict)
            and 0 in conv_store
            and isinstance(rec_store, dict)
            and 0 in rec_store
            and conv_store[0] is not None
            and rec_store[0] is not None
        ):
            snap[idx] = (conv_store[0].clone(), rec_store[0].clone())
    return snap


def _crop_gqa_caches(cache: DynamicCache, target_len: int) -> None:
    """Zero-copy view slice rolling back GQA KV layers to ``target_len`` committed tokens."""
    for layer in getattr(cache, "layers", ()):
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if (
            isinstance(keys, torch.Tensor)
            and isinstance(values, torch.Tensor)
            and keys.dim() == 4
            and keys.shape[2] > target_len
        ):
            layer.keys = keys[:, :, :target_len, :]
            layer.values = values[:, :, :target_len, :]


def _advance_mamba2_state_from_projected(
    mixer: nn.Module,
    conv_state: torch.Tensor,
    recurrent_state: torch.Tensor,
    projected_prefix: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token update of ``(conv_state, recurrent_state)`` over ``projected_prefix: [B, S, P]`` without
    re-running the trunk or loading MoE weights."""
    _, conv_seq, dt_seq = projected_prefix.split(
        [mixer.intermediate_size, mixer.conv_dim, mixer.num_heads],
        dim=-1,
    )
    weight = mixer.conv1d.weight.squeeze(1)
    bias = mixer.conv1d.bias
    apply_silu = getattr(mixer, "activation", "silu") in ("silu", "swish")
    a_neg = -torch.exp(mixer.A_log.float())
    dt_bias = mixer.dt_bias.float()
    dt_min, dt_max = mixer.time_step_limit
    heads_per_group = mixer.num_heads // mixer.n_groups

    conv = conv_state.clone()
    state = recurrent_state.clone().float()
    steps = projected_prefix.shape[1]

    for step in range(steps):
        x_col = conv_seq[:, step, :]
        conv = torch.cat((conv[:, :, 1:], x_col.unsqueeze(-1)), dim=-1)
        conv_act = (conv * weight.to(conv.dtype).unsqueeze(0)).sum(dim=-1)
        if bias is not None:
            conv_act = conv_act + bias.to(conv_act.dtype)
        if apply_silu:
            conv_act = F.silu(conv_act)

        x_ssm, b_ssm, _ = torch.split(
            conv_act,
            [
                mixer.intermediate_size,
                mixer.n_groups * mixer.ssm_state_size,
                mixer.n_groups * mixer.ssm_state_size,
            ],
            dim=-1,
        )
        dt = F.softplus(dt_seq[:, step, :].float() + dt_bias)
        dt = torch.clamp(dt, min=dt_min, max=dt_max)

        decay = torch.exp(a_neg.view(1, mixer.num_heads, 1, 1) * dt.view(-1, mixer.num_heads, 1, 1))
        x_dt = x_ssm.float().view(-1, mixer.num_heads, mixer.head_dim) * dt.unsqueeze(-1)
        b_rep = b_ssm.float().view(-1, mixer.n_groups, mixer.ssm_state_size).repeat_interleave(heads_per_group, dim=1)
        state = state * decay + x_dt.unsqueeze(-1) * b_rep.unsqueeze(2)

    return conv, state.to(recurrent_state.dtype)


def _sample_from_probs(probs: torch.Tensor, generator: torch.Generator | None) -> torch.Tensor:
    return torch.multinomial(probs, num_samples=1, generator=generator)


@dataclass
class BatchedSpeculativeDecodeResult:
    """Batched ``C >= 1`` generation telemetry from :func:`speculative_decode_dual_state_batched`."""

    sequences: list[torch.Tensor]
    concurrency: int
    generated_tokens_total: int
    generated_tokens_per_row: list[int]
    draft_steps: int
    total_drafted_tokens: int
    total_accepted_drafts: int
    mean_accepted_tokens_per_row_step: float
    mean_chosen_block_size: float
    elapsed_seconds: float
    aggregate_tokens_per_second: float
    per_stream_tokens_per_second: float


def _compact_gqa_caches_left(
    cache: DynamicCache,
    valid_mask_before: torch.Tensor,
    accepted_per_row: torch.Tensor,
    gamma: int,
) -> tuple[torch.Tensor, int]:
    """Compact heterogeneous per-row accepted prefixes ``[B, L_before + 1 + gamma]`` into left-padded GQA KV tensors
    ``[B, H_kv, L_new_max, D_h]`` and return ``(valid_mask_after: [B, L_new_max], L_new_max)``."""
    batch, len_before = valid_mask_before.shape
    device = valid_mask_before.device
    step_slots = torch.arange(1 + gamma, device=device).unsqueeze(0)
    step_keep = step_slots <= accepted_per_row.unsqueeze(1)
    full_keep = torch.cat((valid_mask_before, step_keep), dim=1)
    new_lens = full_keep.sum(dim=1)
    new_max = int(new_lens.max().item())

    gather_idx = torch.zeros((batch, new_max), dtype=torch.long, device=device)
    valid_after = torch.zeros((batch, new_max), dtype=torch.bool, device=device)
    for row in range(batch):
        kept = torch.nonzero(full_keep[row], as_tuple=False).squeeze(-1)
        k_len = int(kept.numel())
        pad_left = new_max - k_len
        if k_len > 0:
            gather_idx[row, pad_left:] = kept
            valid_after[row, pad_left:] = True

    for layer in getattr(cache, "layers", ()):
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if isinstance(keys, torch.Tensor) and isinstance(values, torch.Tensor) and keys.dim() == 4:
            _, num_kv_heads, _, head_dim = keys.shape
            exp_idx = gather_idx.view(batch, 1, new_max, 1).expand(batch, num_kv_heads, new_max, head_dim)
            layer.keys = keys.gather(2, exp_idx).contiguous()
            layer.values = values.gather(2, exp_idx).contiguous()

    return valid_after, new_max


@torch.no_grad()
def speculative_decode_dual_state_batched(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    head: ZeroKvDualStateHead | None = None,
    max_new_tokens: int = 128,
    max_block_size: int | None = None,
    dynamic_width: bool = True,
    eos_token_id: int | None = None,
) -> BatchedSpeculativeDecodeResult:
    """Lossless greedy speculative decoding at arbitrary concurrency ``C = input_ids.shape[0] >= 1`` (left-padded or
    equal-length prompts), handling heterogeneous per-row acceptance lengths ``k_b in [0, gamma]`` in lockstep."""
    if input_ids.dim() != 2 or input_ids.shape[0] < 1:
        raise ValueError(f"Expected 2D [C, prompt_len] input_ids, got {tuple(input_ids.shape)}")
    batch_c, prompt_width = input_ids.shape
    device = input_ids.device

    if attention_mask is None:
        valid_mask = torch.ones((batch_c, prompt_width), dtype=torch.bool, device=device)
    else:
        valid_mask = attention_mask.to(device=device, dtype=torch.bool)

    if batch_c == 1 and bool(valid_mask.all()):
        res1 = speculative_decode_dual_state(
            model,
            input_ids,
            head=head,
            max_new_tokens=max_new_tokens,
            max_block_size=max_block_size,
            dynamic_width=dynamic_width,
            temperature=0.0,
            eos_token_id=eos_token_id,
        )
        return BatchedSpeculativeDecodeResult(
            sequences=[res1.token_ids[0]],
            concurrency=1,
            generated_tokens_total=res1.generated_tokens,
            generated_tokens_per_row=[res1.generated_tokens],
            draft_steps=res1.draft_steps,
            total_drafted_tokens=res1.total_drafted_tokens,
            total_accepted_drafts=res1.total_accepted_drafts,
            mean_accepted_tokens_per_row_step=res1.mean_accepted_tokens_per_step,
            mean_chosen_block_size=res1.mean_chosen_block_size,
            elapsed_seconds=res1.elapsed_seconds,
            aggregate_tokens_per_second=res1.tokens_per_second,
            per_stream_tokens_per_second=res1.tokens_per_second,
        )

    resolved_head = head if head is not None else find_mtp_head(model)
    if not isinstance(resolved_head, ZeroKvDualStateHead):
        raise ValueError("Model carries no attached ZeroKvDualStateHead.")

    model.eval()
    resolved_head.eval()
    backbone = backbone_with_layers(model)
    input_emb_layer = model.get_input_embeddings()
    project = partial(resolve_head_transform(model).project, model.get_output_embeddings())
    text = text_config(model.config)
    num_routed_experts = int(getattr(text, "n_routed_experts", getattr(text, "num_experts", 1)) or 1)
    experts_per_token = int(getattr(text, "num_experts_per_tok", 0) or 0)
    gamma_cap = resolved_head.default_block_size if max_block_size is None else max_block_size

    mixers = _mamba2_mixers(model)
    captured_proj: dict[int, torch.Tensor] = {}
    capturing = False
    handles = []

    def make_hook(layer_idx: int):
        def _hook(_mod, _args, out: torch.Tensor) -> None:
            if capturing:
                captured_proj[layer_idx] = out

        return _hook

    for layer_idx, mixer in mixers.items():
        handles.append(mixer.in_proj.register_forward_hook(make_hook(layer_idx)))

    try:
        if input_ids.is_cuda:
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()

        prefill = backbone(
            input_ids=input_ids,
            attention_mask=valid_mask.long(),
            use_cache=True,
        )
        cache = prefill.past_key_values
        assert cache is not None
        anchor_hidden = prefill.last_hidden_state[:, -1, :]
        bonus_tokens = project(anchor_hidden).float().argmax(dim=-1, keepdim=True)

        generated: list[list[int]] = [[int(bonus_tokens[b, 0].item())] for b in range(batch_c)]
        finished = [
            len(generated[b]) >= max_new_tokens or (eos_token_id is not None and generated[b][-1] == eos_token_id)
            for b in range(batch_c)
        ]

        draft_steps = 0
        active_row_steps = 0
        total_drafted_active = 0
        total_accepted_active = 0
        chosen_widths_sum = 0

        while not all(finished):
            max_rem = max((max_new_tokens - len(generated[b])) for b in range(batch_c) if not finished[b])
            step_cap = min(gamma_cap, max_rem)
            bonus_emb = input_emb_layer(bonus_tokens).squeeze(1)

            ctx_mask = None
            if resolved_head.use_target_kv and not bool(valid_mask.all()):
                ctx_mask = valid_mask.view(batch_c, 1, 1, valid_mask.shape[1]).expand(
                    batch_c, 1, step_cap, valid_mask.shape[1]
                )

            draft_tokens_all, conf_all = resolved_head.draft_greedy_from_cache(
                bonus_emb,
                anchor_hidden,
                cache,
                input_embeddings=input_emb_layer,
                output_embeddings=model.get_output_embeddings(),
                project_fn=project,
                block_size=step_cap,
                kv_length=valid_mask.shape[1],
                ctx_attn_mask=ctx_mask,
            )
            active_indices = [b for b in range(batch_c) if not finished[b]]
            active_t = torch.tensor(active_indices, dtype=torch.long, device=device)

            if dynamic_width and step_cap > 1:
                confidences = conf_all[active_t]
                gamma = select_dynamic_block_width(
                    confidences,
                    batch_size=len(active_indices),
                    num_routed_experts=num_routed_experts,
                    experts_per_token=experts_per_token,
                )
                gamma = min(gamma, step_cap)
            else:
                gamma = step_cap

            draft_tokens = draft_tokens_all[:, :gamma]
            verify_input = torch.cat((bonus_tokens, draft_tokens), dim=1)
            verify_attn_mask = torch.cat(
                (valid_mask, torch.ones((batch_c, 1 + gamma), dtype=torch.bool, device=device)),
                dim=1,
            )

            mamba_snapshot = _snapshot_recurrent_caches(cache)
            captured_proj.clear()
            capturing = True
            verify_out = backbone(
                input_ids=verify_input,
                attention_mask=verify_attn_mask.long(),
                past_key_values=cache,
                use_cache=True,
            )
            capturing = False

            verify_hidden = verify_out.last_hidden_state
            target_greedy = project(verify_hidden).float().argmax(dim=-1)

            accepted_per_row = torch.zeros((batch_c,), dtype=torch.long, device=device)
            next_bonus = bonus_tokens.clone()

            for b in range(batch_c):
                if finished[b]:
                    accepted_per_row[b] = 0
                    continue
                active_row_steps += 1
                total_drafted_active += gamma
                acc = 0
                row_bonus: int | None = None
                hit_eos = False
                for j in range(gamma):
                    cand = int(draft_tokens[b, j].item())
                    gold = int(target_greedy[b, j].item())
                    if cand == gold:
                        acc += 1
                        generated[b].append(cand)
                        if eos_token_id is not None and cand == eos_token_id:
                            hit_eos = True
                            break
                        if len(generated[b]) >= max_new_tokens:
                            break
                    else:
                        row_bonus = gold
                        break
                total_accepted_active += acc
                accepted_per_row[b] = acc
                if hit_eos or len(generated[b]) >= max_new_tokens:
                    finished[b] = True
                else:
                    if row_bonus is None:
                        row_bonus = int(target_greedy[b, acc].item())
                    next_bonus[b, 0] = row_bonus
                    generated[b].append(row_bonus)
                    if len(generated[b]) >= max_new_tokens or (eos_token_id is not None and row_bonus == eos_token_id):
                        finished[b] = True

            draft_steps += 1
            chosen_widths_sum += gamma
            if all(finished):
                break

            if bool((accepted_per_row == gamma).all()):
                valid_mask = verify_attn_mask
            else:
                valid_mask, _ = _compact_gqa_caches_left(cache, valid_mask, accepted_per_row, gamma)
                for layer_idx, (snap_conv, snap_rec) in mamba_snapshot.items():
                    mixer = mixers[layer_idx]
                    proj_all = captured_proj[layer_idx]
                    for b in range(batch_c):
                        acc_b = int(accepted_per_row[b].item())
                        if acc_b == gamma:
                            continue
                        new_c, new_r = _advance_mamba2_state_from_projected(
                            mixer,
                            snap_conv[b : b + 1],
                            snap_rec[b : b + 1],
                            proj_all[b : b + 1, : 1 + acc_b, :],
                        )
                        cache.layers[layer_idx].conv_states[0][b : b + 1].copy_(new_c)
                        cache.layers[layer_idx].recurrent_states[0][b : b + 1].copy_(new_r)

            row_idx = torch.arange(batch_c, device=device)
            anchor_hidden = verify_hidden[row_idx, accepted_per_row, :]
            bonus_tokens = next_bonus

        captured_proj.clear()
        if input_ids.is_cuda:
            torch.cuda.synchronize(device)
        elapsed = max(1e-9, time.perf_counter() - t_start)

        sequences: list[torch.Tensor] = []
        gen_counts: list[int] = []
        for b in range(batch_c):
            prompt_unpadded = input_ids[b][
                valid_mask[b, :prompt_width] if valid_mask.shape[1] >= prompt_width else slice(None)
            ]
            if attention_mask is not None:
                prompt_unpadded = input_ids[b][attention_mask[b].to(device=device, dtype=torch.bool)]
            else:
                prompt_unpadded = input_ids[b]
            gen_slice = generated[b][:max_new_tokens]
            gen_counts.append(len(gen_slice))
            gen_t = torch.tensor(gen_slice, dtype=input_ids.dtype, device=device)
            sequences.append(torch.cat((prompt_unpadded, gen_t), dim=0))

        tot_gen = sum(gen_counts)
        mean_tau = (total_accepted_active + active_row_steps) / max(1, active_row_steps)
        mean_gamma = chosen_widths_sum / max(1, draft_steps)
        return BatchedSpeculativeDecodeResult(
            sequences=sequences,
            concurrency=batch_c,
            generated_tokens_total=tot_gen,
            generated_tokens_per_row=gen_counts,
            draft_steps=draft_steps,
            total_drafted_tokens=total_drafted_active,
            total_accepted_drafts=total_accepted_active,
            mean_accepted_tokens_per_row_step=mean_tau,
            mean_chosen_block_size=mean_gamma,
            elapsed_seconds=elapsed,
            aggregate_tokens_per_second=tot_gen / elapsed,
            per_stream_tokens_per_second=(tot_gen / max(1, batch_c)) / elapsed,
        )
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def speculative_decode_dual_state(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    head: ZeroKvDualStateHead | None = None,
    max_new_tokens: int = 128,
    max_block_size: int | None = None,
    dynamic_width: bool = True,
    temperature: float = 0.0,
    eos_token_id: int | None = None,
    seed: int = 42,
) -> SpeculativeDecodeResult:
    """Lossless speculative generation for ``model`` + :class:`ZeroKvDualStateHead` (`batch_size == 1`).

    At ``temperature == 0.0``, produces the exact greedy token sequence of ``model`` while drafting up to
    ``max_block_size`` tokens in parallel per verification pass with zero extra KV or SSM cache.
    At ``temperature > 0.0``, uses exact Leviathan-Kalman-Matias speculative rejection sampling.
    """
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(
            f"speculative_decode_dual_state expects [1, prompt_len] input_ids, got {tuple(input_ids.shape)}"
        )
    resolved_head = head if head is not None else find_mtp_head(model)
    if not isinstance(resolved_head, ZeroKvDualStateHead):
        raise ValueError("Model carries no attached ZeroKvDualStateHead.")

    model.eval()
    resolved_head.eval()
    backbone = backbone_with_layers(model)
    input_emb_layer = model.get_input_embeddings()
    output_emb_layer = model.get_output_embeddings()
    project = partial(resolve_head_transform(model).project, output_emb_layer)
    text = text_config(model.config)
    num_routed_experts = int(getattr(text, "n_routed_experts", getattr(text, "num_experts", 1)) or 1)
    experts_per_token = int(getattr(text, "num_experts_per_tok", 0) or 0)
    gamma_cap = resolved_head.default_block_size if max_block_size is None else max_block_size

    rng: torch.Generator | None = None
    if temperature > 0.0:
        rng = torch.Generator(device=input_ids.device)
        rng.manual_seed(seed)

    mixers = _mamba2_mixers(model)
    captured_proj: dict[int, torch.Tensor] = {}
    capturing = False
    handles = []

    def make_hook(layer_idx: int):
        def _hook(_mod, _args, out: torch.Tensor) -> None:
            if capturing:
                captured_proj[layer_idx] = out

        return _hook

    for layer_idx, mixer in mixers.items():
        handles.append(mixer.in_proj.register_forward_hook(make_hook(layer_idx)))

    try:
        if input_ids.is_cuda:
            torch.cuda.synchronize(input_ids.device)
        t_start = time.perf_counter()

        prefill = backbone(input_ids=input_ids, use_cache=True)
        cache = prefill.past_key_values
        assert cache is not None
        committed_len = int(input_ids.shape[1])
        anchor_hidden = prefill.last_hidden_state[:, -1, :]

        first_logits = project(anchor_hidden).float()
        if temperature <= 0.0:
            bonus_token = first_logits.argmax(dim=-1, keepdim=True)
        else:
            bonus_token = _sample_from_probs(torch.softmax(first_logits / temperature, dim=-1), rng)

        generated: list[int] = [int(bonus_token.item())]
        if max_new_tokens <= 1 or (eos_token_id is not None and generated[-1] == eos_token_id):
            if input_ids.is_cuda:
                torch.cuda.synchronize(input_ids.device)
            elapsed = max(1e-9, time.perf_counter() - t_start)
            full_ids = torch.cat((input_ids, bonus_token), dim=1)
            return SpeculativeDecodeResult(full_ids, 1, 0, 0, 0, 1.0, 0.0, elapsed, 1.0 / elapsed)

        draft_steps = 0
        total_drafted = 0
        total_accepted = 0
        chosen_widths_sum = 0

        while len(generated) < max_new_tokens:
            remaining = max_new_tokens - len(generated)
            step_cap = min(gamma_cap, remaining)
            bonus_emb = input_emb_layer(bonus_token).squeeze(1)

            if temperature <= 0.0:
                draft_tokens_all, conf_all = resolved_head.draft_greedy_from_cache(
                    bonus_emb,
                    anchor_hidden,
                    cache,
                    input_embeddings=input_emb_layer,
                    output_embeddings=output_emb_layer,
                    project_fn=project,
                    block_size=step_cap,
                    kv_length=committed_len,
                )
                confidences = conf_all.squeeze(0)
                gamma = (
                    select_dynamic_block_width(
                        confidences,
                        batch_size=1,
                        num_routed_experts=num_routed_experts,
                        experts_per_token=experts_per_token,
                    )
                    if dynamic_width and step_cap > 1
                    else step_cap
                )
                gamma = min(gamma, step_cap)
                draft_tokens = draft_tokens_all[:, :gamma]
            else:
                draft_hidden = resolved_head.draft_block_from_cache(
                    bonus_emb,
                    anchor_hidden,
                    cache,
                    block_size=step_cap,
                    kv_length=committed_len,
                )
                draft_logits = project(draft_hidden).float()
                draft_probs = torch.softmax(draft_logits / temperature, dim=-1)
                confidences = draft_probs.max(dim=-1).values.squeeze(0)
                gamma = (
                    select_dynamic_block_width(
                        confidences,
                        batch_size=1,
                        num_routed_experts=num_routed_experts,
                        experts_per_token=experts_per_token,
                    )
                    if dynamic_width and step_cap > 1
                    else step_cap
                )
                gamma = min(gamma, step_cap)
                sampled_slots = [_sample_from_probs(draft_probs[:, j, :], rng) for j in range(gamma)]
                draft_tokens = torch.cat(sampled_slots, dim=1)

            verify_input = torch.cat((bonus_token, draft_tokens), dim=1)
            mamba_snapshot = _snapshot_recurrent_caches(cache)
            captured_proj.clear()
            capturing = True
            verify_out = backbone(input_ids=verify_input, past_key_values=cache, use_cache=True)
            capturing = False

            verify_hidden = verify_out.last_hidden_state
            target_logits = project(verify_hidden).float()

            accepted = 0
            next_bonus: torch.Tensor | None = None
            hit_eos = False

            if temperature <= 0.0:
                target_greedy = target_logits.argmax(dim=-1)
                for j in range(gamma):
                    cand = int(draft_tokens[0, j].item())
                    gold = int(target_greedy[0, j].item())
                    if cand == gold:
                        accepted += 1
                        generated.append(cand)
                        if eos_token_id is not None and cand == eos_token_id:
                            hit_eos = True
                            break
                        if len(generated) >= max_new_tokens:
                            break
                    else:
                        next_bonus = target_greedy[:, j : j + 1]
                        break
                if next_bonus is None and not hit_eos and len(generated) < max_new_tokens:
                    next_bonus = target_greedy[:, accepted : accepted + 1]
            else:
                target_probs = torch.softmax(target_logits / temperature, dim=-1)
                for j in range(gamma):
                    cand_idx = draft_tokens[:, j : j + 1]
                    p_val = target_probs[:, j, :].gather(-1, cand_idx)
                    q_val = draft_probs[:, j, :].gather(-1, cand_idx).clamp_min(1e-12)
                    u = torch.rand(p_val.shape, device=p_val.device, generator=rng)
                    if bool((u <= (p_val / q_val)).all()):
                        accepted += 1
                        cand = int(cand_idx.item())
                        generated.append(cand)
                        if eos_token_id is not None and cand == eos_token_id:
                            hit_eos = True
                            break
                        if len(generated) >= max_new_tokens:
                            break
                    else:
                        residual = (target_probs[:, j, :] - draft_probs[:, j, :]).clamp_min(0.0)
                        res_sum = residual.sum(dim=-1, keepdim=True)
                        residual = torch.where(
                            res_sum > 1e-12, residual / res_sum.clamp_min(1e-12), target_probs[:, j, :]
                        )
                        next_bonus = _sample_from_probs(residual, rng)
                        break
                if next_bonus is None and not hit_eos and len(generated) < max_new_tokens:
                    next_bonus = _sample_from_probs(target_probs[:, accepted, :], rng)

            draft_steps += 1
            total_drafted += gamma
            total_accepted += accepted
            chosen_widths_sum += gamma

            if hit_eos or len(generated) >= max_new_tokens:
                break

            committed_step = 1 + accepted
            new_committed_len = committed_len + committed_step
            if accepted < gamma:
                _crop_gqa_caches(cache, new_committed_len)
                for layer_idx, (snap_conv, snap_rec) in mamba_snapshot.items():
                    proj_prefix = captured_proj[layer_idx][:, :committed_step, :]
                    new_conv, new_rec = _advance_mamba2_state_from_projected(
                        mixers[layer_idx], snap_conv, snap_rec, proj_prefix
                    )
                    cache.layers[layer_idx].conv_states[0].copy_(new_conv)
                    cache.layers[layer_idx].recurrent_states[0].copy_(new_rec)

            committed_len = new_committed_len
            anchor_hidden = verify_hidden[:, accepted, :]
            assert next_bonus is not None
            bonus_token = next_bonus
            generated.append(int(bonus_token.item()))
            if eos_token_id is not None and generated[-1] == eos_token_id:
                break

        captured_proj.clear()
        if input_ids.is_cuda:
            torch.cuda.synchronize(input_ids.device)
        elapsed = max(1e-9, time.perf_counter() - t_start)

        gen_tensor = torch.tensor([generated[:max_new_tokens]], dtype=input_ids.dtype, device=input_ids.device)
        full_ids = torch.cat((input_ids, gen_tensor), dim=1)
        n_gen = int(gen_tensor.shape[1])
        mean_tau = (total_accepted + draft_steps) / max(1, draft_steps)
        mean_gamma = chosen_widths_sum / max(1, draft_steps)
        return SpeculativeDecodeResult(
            token_ids=full_ids,
            generated_tokens=n_gen,
            draft_steps=draft_steps,
            total_drafted_tokens=total_drafted,
            total_accepted_drafts=total_accepted,
            mean_accepted_tokens_per_step=mean_tau,
            mean_chosen_block_size=mean_gamma,
            elapsed_seconds=elapsed,
            tokens_per_second=n_gen / elapsed,
        )
    finally:
        for handle in handles:
            handle.remove()

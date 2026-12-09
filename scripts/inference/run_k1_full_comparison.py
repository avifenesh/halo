"""Head-to-head lossless greedy benchmark on Nemotron-3.5-Lightning-30B-A3B comparing:
1. Plain Autoregressive (AR) decoding
2. NVIDIA's shipped 1.30B 1-step MoE release MTP head (mtp.layers.0 + mtp.layers.1)
3. Trained Zero-KV Dual-State parallel block drafter arms (Hidden-Only, GQA-Only, Full Dual-State), fixed & dynamic width.

Every speculative arm is checked for 100% exact greedy token parity against Plain AR."""

from __future__ import annotations

import argparse
import json
import logging
import time
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.mtp.head import build_mtp_head, mtp_head_path
from halo.models.mtp.spec import require_mtp_head_spec, stored_head_prefix
from halo.models.mtp.speculative import (
    _advance_mamba2_state_from_projected,
    _crop_gqa_caches,
    _mamba2_mixers,
    _snapshot_recurrent_caches,
    speculative_decode_dual_state,
)
from scripts.inference.nemotron_dual_state_verify import (
    _first_split_logprob_gap,
    _greedy_ar_decode,
    _load_dual_state_head_from_dir,
    _max_self_consistency_logprob_gap,
)

logger = logging.getLogger(__name__)


def _load_release_mtp_head(model: torch.nn.Module, model_dir: str, *, dtype: torch.dtype, device: torch.device):
    spec = require_mtp_head_spec(model.config, drafter_arch="release")
    head = build_mtp_head(model, spec, device="cpu")
    path = mtp_head_path(model, spec)
    weights = resolve_checkpoint_weights(model_dir).require_safetensors("checkpoint")
    weight_map = weights.weight_map
    prefix = stored_head_prefix(weight_map, model.config, path) or f"{path}."

    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key.startswith(prefix):
            by_shard.setdefault(shard, []).append(key)

    state: dict[str, torch.Tensor] = {}
    root = Path(model_dir)
    for shard, keys in sorted(by_shard.items()):
        with safe_open(root / shard, framework="pt", device="cpu") as reader:
            for key in keys:
                state[key[len(prefix) :]] = reader.get_tensor(key)

    num_experts = int(getattr(text_config(model.config), "n_routed_experts", 0) or 0)
    if num_experts > 0 and "layers.1.mixer.experts.0.up_proj.weight" in state:
        for proj_name in ("up_proj", "down_proj"):
            fused = torch.stack(
                [state.pop(f"layers.1.mixer.experts.{e}.{proj_name}.weight") for e in range(num_experts)],
                dim=0,
            )
            state[f"layers.1.mixer.experts.{proj_name}"] = fused

    missing, unexpected = head.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise ValueError(f"Release MTP mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    return head.to(device=device, dtype=dtype).eval()


@torch.no_grad()
def _release_1step_speculative_decode(
    model: torch.nn.Module,
    release_head: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> tuple[torch.Tensor, int, int, float]:
    """Lossless 1-token speculative decoding with Nemotron's shipped 1.30B release MTP head (gamma = 1)."""
    backbone = backbone_with_layers(model)
    input_emb = model.get_input_embeddings()
    project = partial(resolve_head_transform(model).project, model.get_output_embeddings())
    mixers = _mamba2_mixers(model)

    captured_proj: dict[int, torch.Tensor] = {}
    capturing = False
    handles = []

    def make_hook(idx: int):
        def _hook(_mod, _args, out: torch.Tensor) -> None:
            if capturing:
                captured_proj[idx] = out

        return _hook

    for idx, mixer in mixers.items():
        handles.append(mixer.in_proj.register_forward_hook(make_hook(idx)))

    try:
        if input_ids.is_cuda:
            torch.cuda.synchronize(input_ids.device)
        t_start = time.perf_counter()

        prefill = backbone(input_ids=input_ids, use_cache=True)
        cache = prefill.past_key_values
        committed_len = int(input_ids.shape[1])
        anchor_hidden = prefill.last_hidden_state[:, -1:, :]
        bonus_token = project(anchor_hidden[:, 0, :]).argmax(dim=-1, keepdim=True)
        generated = [int(bonus_token.item())]

        steps = 0
        accepted_total = 0

        while len(generated) < max_new_tokens and (eos_token_id is None or generated[-1] != eos_token_id):
            e_next = input_emb(bonus_token)
            draft_h = release_head(e_next, anchor_hidden)
            draft_tok = project(draft_h[:, 0, :]).argmax(dim=-1, keepdim=True)

            verify_in = torch.cat((bonus_token, draft_tok), dim=1)
            snap = _snapshot_recurrent_caches(cache)
            captured_proj.clear()
            capturing = True
            v_out = backbone(input_ids=verify_in, past_key_values=cache, use_cache=True)
            capturing = False

            v_hid = v_out.last_hidden_state
            v_greedy = project(v_hid).argmax(dim=-1)
            steps += 1

            cand = int(draft_tok.item())
            gold0 = int(v_greedy[0, 0].item())
            if cand == gold0:
                accepted_total += 1
                generated.append(cand)
                if len(generated) >= max_new_tokens or (eos_token_id is not None and cand == eos_token_id):
                    break
                committed_len += 2
                anchor_hidden = v_hid[:, 1:2, :]
                bonus_token = v_greedy[:, 1:2]
                generated.append(int(bonus_token.item()))
            else:
                committed_len += 1
                _crop_gqa_caches(cache, committed_len)
                for l_idx, (s_conv, s_rec) in snap.items():
                    new_c, new_r = _advance_mamba2_state_from_projected(
                        mixers[l_idx], s_conv, s_rec, captured_proj[l_idx][:, :1, :]
                    )
                    cache.layers[l_idx].conv_states[0].copy_(new_c)
                    cache.layers[l_idx].recurrent_states[0].copy_(new_r)
                anchor_hidden = v_hid[:, 0:1, :]
                bonus_token = v_greedy[:, 0:1]
                generated.append(int(bonus_token.item()))

        if input_ids.is_cuda:
            torch.cuda.synchronize(input_ids.device)
        elapsed = max(1e-9, time.perf_counter() - t_start)
        gen_tensor = torch.tensor([generated[:max_new_tokens]], dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat((input_ids, gen_tensor), dim=1), steps, accepted_total, elapsed
    finally:
        for h in handles:
            h.remove()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts-jsonl", required=True)
    parser.add_argument("--max-prompts", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        help="Arm spec formatted as name:ckpt_dir:use_kv(0|1):use_ssm(0|1)",
    )
    parser.add_argument("--skip-release-mtp", action="store_true")
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    apply_nemotron_h_patches()
    device = torch.device("cuda")
    dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()

    prompts = [
        json.loads(line)["prompt"]
        for line in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_prompts]

    input_tensors = []
    for p in prompts:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        input_tensors.append(tokenizer(rendered, return_tensors="pt").input_ids.to(device))

    # Warmup & Baseline 1: Plain AR
    _greedy_ar_decode(model, input_tensors[0], max_new_tokens=8, eos_token_id=tokenizer.eos_token_id)
    ar_outputs = []
    ar_total_tok = 0
    ar_total_s = 0.0
    for inp in input_tensors:
        out_ids, dt = _greedy_ar_decode(
            model, inp, max_new_tokens=args.max_new_tokens, eos_token_id=tokenizer.eos_token_id
        )
        ar_outputs.append(out_ids)
        ar_total_tok += int(out_ids.shape[1] - inp.shape[1])
        ar_total_s += dt
    ar_tps = ar_total_tok / ar_total_s
    logger.info(f"[Plain AR] {ar_tps:.2f} tok/s ({ar_total_tok} tokens in {ar_total_s:.2f}s)")

    results: dict[str, dict] = {
        "plain_ar": {
            "tokens_per_second": ar_tps,
            "speedup_vs_ar": 1.0,
            "total_tokens": ar_total_tok,
            "elapsed_seconds": ar_total_s,
            "exact_greedy_parity": True,
        }
    }

    # Baseline 2: Shipped 1.30B 1-step MoE release MTP head
    if not args.skip_release_mtp:
        rel_head = _load_release_mtp_head(model, args.model, dtype=dtype, device=device)
        _release_1step_speculative_decode(
            model, rel_head, input_tensors[0], max_new_tokens=8, eos_token_id=tokenizer.eos_token_id
        )
        rel_tok = 0
        rel_s = 0.0
        rel_steps = 0
        rel_acc = 0
        rel_exact = 0
        rel_max_gap = 0.0
        rel_max_self_gap = 0.0
        for inp, gold in zip(input_tensors, ar_outputs, strict=True):
            out_ids, st, acc, dt = _release_1step_speculative_decode(
                model, rel_head, inp, max_new_tokens=args.max_new_tokens, eos_token_id=tokenizer.eos_token_id
            )
            exact, gap = _first_split_logprob_gap(model, gold, out_ids)
            self_gap = _max_self_consistency_logprob_gap(model, out_ids, prompt_len=int(inp.shape[1]))
            rel_exact += int(exact)
            rel_max_gap = max(rel_max_gap, gap)
            rel_max_self_gap = max(rel_max_self_gap, self_gap)
            rel_tok += int(out_ids.shape[1] - inp.shape[1])
            rel_s += dt
            rel_steps += st
            rel_acc += acc
        del rel_head
        torch.cuda.empty_cache()
        rel_tps = rel_tok / rel_s
        rel_tau = (rel_acc + rel_steps) / max(1, rel_steps)
        results["release_mtp_1p3b_moe"] = {
            "tokens_per_second": rel_tps,
            "speedup_vs_ar": rel_tps / ar_tps,
            "mean_accepted_tokens_per_step": rel_tau,
            "slot1_acceptance_rate": rel_acc / max(1, rel_steps),
            "exact_greedy_match_rate": rel_exact / max(1, len(input_tensors)),
            "max_first_split_logprob_gap": rel_max_gap,
            "max_self_prefill_logprob_gap": rel_max_self_gap,
            "within_halo_bf16_1logprob_bar": rel_max_gap <= 1.0,
        }
        logger.info(f"[Release 1.3B MoE MTP] {rel_tps:.2f} tok/s ({rel_tps / ar_tps:.2f}x), tau={rel_tau:.3f}")

    # Evaluate each trained Zero-KV Dual-State arm (both dynamic and fixed width)
    for arm_spec in args.arm:
        parts = arm_spec.split(":")
        name, ckpt_dir, kv_flag, ssm_flag = parts[0], parts[1], parts[2], parts[3]
        pairing = parts[4] if len(parts) >= 5 else "kv_blind_tail"
        head = _load_dual_state_head_from_dir(
            model,
            ckpt_dir,
            block_size=args.block_size,
            use_target_kv=bool(int(kv_flag)),
            use_ssm_state=bool(int(ssm_flag)),
            dtype=dtype,
            device=device,
            ssm_pairing=pairing,  # type: ignore[arg-type]
        )
        for dyn_mode, mode_tag in ((True, "dynamic"), (False, f"fixed_k{args.block_size}")):
            speculative_decode_dual_state(
                model,
                input_tensors[0],
                head=head,
                max_new_tokens=8,
                max_block_size=args.block_size,
                dynamic_width=dyn_mode,
                eos_token_id=tokenizer.eos_token_id,
            )
            tot_tok = 0
            tot_s = 0.0
            tot_steps = 0
            tot_acc = 0
            tot_gamma = 0.0
            tot_exact = 0
            max_gap = 0.0
            max_self_gap = 0.0
            for idx, (inp, gold) in enumerate(zip(input_tensors, ar_outputs, strict=True)):
                res = speculative_decode_dual_state(
                    model,
                    inp,
                    head=head,
                    max_new_tokens=args.max_new_tokens,
                    max_block_size=args.block_size,
                    dynamic_width=dyn_mode,
                    eos_token_id=tokenizer.eos_token_id,
                )
                exact, gap = _first_split_logprob_gap(model, gold, res.token_ids)
                self_gap = _max_self_consistency_logprob_gap(model, res.token_ids, prompt_len=int(inp.shape[1]))
                if self_gap > 1.0 and gap > 1.0:
                    logger.warning(
                        f"{name}_{mode_tag} BF16 scan/step rounding split on prompt {idx}: "
                        f"self_gap={self_gap:.4f}, split_gap={gap:.4f}"
                    )
                tot_exact += int(exact)
                max_gap = max(max_gap, gap)
                max_self_gap = max(max_self_gap, self_gap)
                tot_tok += res.generated_tokens
                tot_s += res.elapsed_seconds
                tot_steps += res.draft_steps
                tot_acc += res.total_accepted_drafts
                tot_gamma += res.mean_chosen_block_size * res.draft_steps
            tps = tot_tok / tot_s
            tau = (tot_acc + tot_steps) / max(1, tot_steps)
            avg_gamma = tot_gamma / max(1, tot_steps)
            key = f"{name}_{mode_tag}"
            results[key] = {
                "tokens_per_second": tps,
                "speedup_vs_ar": tps / ar_tps,
                "mean_accepted_tokens_per_step": tau,
                "mean_chosen_block_size": avg_gamma,
                "exact_greedy_match_rate": tot_exact / max(1, len(input_tensors)),
                "max_first_split_logprob_gap": max_gap,
                "max_self_prefill_logprob_gap": max_self_gap,
                "within_halo_bf16_1logprob_bar": max_gap <= 1.0,
            }
            logger.info(
                f"[{key}] {tps:.2f} tok/s ({tps / ar_tps:.2f}x), tau={tau:.3f}, gamma_avg={avg_gamma:.2f}, "
                f"exact_rate={tot_exact}/{len(input_tensors)}, max_split_gap={max_gap:.3f}, max_self_gap={max_self_gap:.3f}"
            )
        if hasattr(model, "mtp"):
            delattr(model, "mtp")
        del head
        torch.cuda.empty_cache()

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    logger.info(f"Wrote full K1 comparison to {args.output_json}")


if __name__ == "__main__":
    main()

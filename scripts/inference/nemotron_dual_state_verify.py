"""Verify lossless greedy parity and measure speculative decoding throughput of a trained Zero-KV Dual-State drafter
checkpoint against plain autoregressive decoding on Nemotron-H / hybrid trunks."""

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
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.mtp.dual_state import ZeroKvDualStateHead, build_dual_state_head
from halo.models.mtp.head import attach_mtp_head_module, mtp_head_path
from halo.models.mtp.spec import (
    DUAL_STATE_SUBMODULE,
    MtpObjective,
    MtpSsmPairing,
    require_mtp_head_spec,
    stored_head_prefix,
)
from halo.models.mtp.speculative import speculative_decode_dual_state
from scripts.inference.vllm_zero_kv_dual_state_proposer import (
    DEFAULT_HF_ZERO_KV_DRAFTERS,
    resolve_dual_state_safetensors,
)

logger = logging.getLogger(__name__)

_DEFAULT_PROMPTS: tuple[str, ...] = (
    "Write an iterative Python implementation of tarjan_scc(graph: dict[int, list[int]]) -> list[list[int]] with unit tests.",
    "Derive the closed-form expected number of unique MoE experts activated when B*N tokens each select top-k of E experts uniformly.",
    "Implement a lock-free ring buffer in Rust using AtomicUsize with Acquire/Release ordering and explain why SeqCst is unnecessary.",
    "Given f(x) = sum_{n=1}^infty x^n / n^2 for |x| <= 1, prove that f(x) + f(1 - x) = pi^2/6 - ln(x)ln(1 - x).",
)


def _resolve_head_checkpoint_dir(head_dir: str) -> str:
    root = Path(head_dir)
    if (root / "model.safetensors.index.json").is_file() or (root / "model.safetensors").is_file():
        return str(root)
    candidates = sorted(
        (p for p in root.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.partition("-")[2]) if p.name.partition("-")[2].isdigit() else -1,
    )
    if candidates:
        return str(candidates[-1])
    return str(root)


def _load_dual_state_head_from_dir(
    model: torch.nn.Module,
    head_dir: str,
    *,
    block_size: int,
    use_target_kv: bool,
    use_ssm_state: bool,
    dtype: torch.dtype,
    device: torch.device,
    ssm_pairing: MtpSsmPairing = "kv_blind_tail",
) -> ZeroKvDualStateHead:
    spec = require_mtp_head_spec(model.config, drafter_arch="zero_kv_dual_state")
    path = mtp_head_path(model, spec)
    state: dict[str, torch.Tensor] = {}

    head_path = Path(head_dir)
    if not head_path.exists():
        resolved_sf = resolve_dual_state_safetensors(
            head_dir, model_name_or_path=getattr(model.config, "_name_or_path", "")
        )
        head_path = Path(resolved_sf)
    elif (
        head_path.is_dir()
        and (head_path / "model.safetensors").is_file()
        and not (head_path / "config.json").is_file()
    ):
        head_path = head_path / "model.safetensors"

    if head_path.is_file() and head_path.suffix == ".safetensors":
        with safe_open(head_path, framework="pt", device="cpu") as reader:
            keys = reader.keys()
            for key in keys:
                if f"{DUAL_STATE_SUBMODULE}." in key:
                    rel_tail = key.split(f"{DUAL_STATE_SUBMODULE}.", 1)[1]
                    state[f"{DUAL_STATE_SUBMODULE}.{rel_tail}"] = reader.get_tensor(key)
        if not state:
            raise ValueError(f"No *{DUAL_STATE_SUBMODULE}.* weights found in {head_path}")
    else:
        resolved_dir = _resolve_head_checkpoint_dir(head_dir)
        weights = resolve_checkpoint_weights(resolved_dir).require_safetensors("checkpoint")
        weight_map = weights.weight_map
        prefix = stored_head_prefix(weight_map, model.config, path) or f"{path}."
        target_prefix = f"{prefix}{DUAL_STATE_SUBMODULE}."

        by_shard: dict[str, list[str]] = {}
        for key, shard in weight_map.items():
            if key.startswith(target_prefix):
                by_shard.setdefault(shard, []).append(key)
        if not by_shard:
            raise ValueError(f"No {target_prefix}* weights found in {resolved_dir}")

        root = Path(resolved_dir)
        for shard, keys in sorted(by_shard.items()):
            with safe_open(root / shard, framework="pt", device="cpu") as reader:
                for key in keys:
                    rel_key = key[len(prefix) :]
                    state[rel_key] = reader.get_tensor(key)

    layer_indices = {int(k.split(".")[2]) for k in state if k.startswith(f"{DUAL_STATE_SUBMODULE}.layers.")}
    num_draft_layers = (max(layer_indices) + 1) if layer_indices else 6
    has_ssm = any(".ssm_reader." in k for k in state)
    has_kv = any(".ctx_attn." in k for k in state)
    has_token_feedback = any(k.startswith(f"{DUAL_STATE_SUBMODULE}.token_feedback.") for k in state)
    pos_emb_key = f"{DUAL_STATE_SUBMODULE}.slot_embeddings"
    ckpt_max_block = int(state[pos_emb_key].shape[0]) if pos_emb_key in state else block_size

    objective = MtpObjective(
        weight=1.0,
        loss_type="soft",
        scope="head_only",
        drafter_arch="zero_kv_dual_state",
        block_size=max(block_size, ckpt_max_block),
        use_target_kv=use_target_kv and has_kv,
        use_ssm_state=use_ssm_state and has_ssm,
        num_draft_layers=num_draft_layers,
        ssm_pairing=ssm_pairing,
        use_token_feedback=has_token_feedback,
    )
    head = build_dual_state_head(model, spec, objective, device="cpu")

    missing, unexpected = head.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise ValueError(f"Mismatched dual-state weights: missing={missing}, unexpected={unexpected}")
    head = head.to(device=device, dtype=dtype)
    attach_mtp_head_module(model, head, spec)
    return head


@torch.no_grad()
def _max_self_consistency_logprob_gap(model: torch.nn.Module, seq: torch.Tensor, *, prompt_len: int) -> float:
    """Measure the widest target log-probability gap between ``seq``'s generated tokens and a single full-sequence
    prefill of ``seq`` (verifying zero speculative state-rollback corruption beyond BF16 batch-shape tie breaks)."""
    if seq.shape[1] <= prompt_len:
        return 0.0
    logits = model(seq).logits[0, prompt_len - 1 : -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    best_logp = logp.max(dim=-1).values
    chosen_tokens = seq[0, prompt_len:].unsqueeze(-1)
    chosen_logp = logp.gather(-1, chosen_tokens).squeeze(-1)
    return float((best_logp - chosen_logp).max().item())


@torch.no_grad()
def _first_split_logprob_gap(
    model: torch.nn.Module, ar_out: torch.Tensor, spec_out: torch.Tensor
) -> tuple[bool, float]:
    """Check token parity and, under BF16 batch-shape rounding splits (agent-docs/optimization/mtp-heads.md#serving),
    measure the target log-probability gap at the first divergence point (must stay <= 1.0 logprob)."""
    min_len = min(ar_out.shape[1], spec_out.shape[1])
    ar_slice = ar_out[:, :min_len]
    spec_slice = spec_out[:, :min_len]
    if torch.equal(ar_slice, spec_slice) and ar_out.shape[1] == spec_out.shape[1]:
        return True, 0.0
    diffs = (ar_slice != spec_slice).nonzero(as_tuple=False)
    if len(diffs) == 0:
        return False, 0.0
    pos = int(diffs[0, 1].item())
    t_ar = int(ar_slice[0, pos].item())
    t_sp = int(spec_slice[0, pos].item())
    logits = model(ar_slice[:, :pos]).logits[0, -1].float()
    logp = torch.log_softmax(logits, dim=-1)
    return False, abs(float(logp[t_ar].item() - logp[t_sp].item()))


@torch.no_grad()
def _greedy_ar_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> tuple[torch.Tensor, float]:
    model.eval()
    backbone = backbone_with_layers(model)
    project = partial(resolve_head_transform(model).project, model.get_output_embeddings())

    if input_ids.is_cuda:
        torch.cuda.synchronize(input_ids.device)
    t_start = time.perf_counter()

    out = backbone(input_ids=input_ids, use_cache=True)
    cache = out.past_key_values
    next_tok = project(out.last_hidden_state[:, -1, :]).argmax(dim=-1, keepdim=True)
    generated = [int(next_tok.item())]

    while len(generated) < max_new_tokens and (eos_token_id is None or generated[-1] != eos_token_id):
        out = backbone(input_ids=next_tok, past_key_values=cache, use_cache=True)
        next_tok = project(out.last_hidden_state[:, -1, :]).argmax(dim=-1, keepdim=True)
        generated.append(int(next_tok.item()))

    if input_ids.is_cuda:
        torch.cuda.synchronize(input_ids.device)
    elapsed = max(1e-9, time.perf_counter() - t_start)
    gen_tensor = torch.tensor([generated], dtype=input_ids.dtype, device=input_ids.device)
    return torch.cat((input_ids, gen_tensor), dim=1), elapsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Trunk checkpoint path or HuggingFace Hub ID.")
    parser.add_argument(
        "--head-checkpoint", default=None, help="Checkpoint directory storing mtp.dual_state.* weights."
    )
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--no-dynamic-width", action="store_true")
    parser.add_argument("--no-target-kv", action="store_true")
    parser.add_argument("--no-ssm-state", action="store_true")
    parser.add_argument(
        "--ssm-pairing",
        choices=("kv_blind_tail", "preceding"),
        default="kv_blind_tail",
        help="Target Mamba-2 layer pairing policy when use_ssm_state is active.",
    )
    parser.add_argument("--prompts-jsonl", default=None, help="Optional JSONL with a 'prompt' field per line.")
    parser.add_argument("--output-json", default=None, help="Optional path to write JSON verification summary.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    apply_nemotron_h_patches()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    if args.head_checkpoint:
        head_dir = args.head_checkpoint
    else:
        base_name = Path(args.model.rstrip("/")).name
        head_dir = (
            DEFAULT_HF_ZERO_KV_DRAFTERS.get(args.model) or DEFAULT_HF_ZERO_KV_DRAFTERS.get(base_name) or args.model
        )
    head = _load_dual_state_head_from_dir(
        model,
        head_dir,
        block_size=args.block_size,
        use_target_kv=not args.no_target_kv,
        use_ssm_state=not args.no_ssm_state,
        dtype=dtype,
        device=device,
        ssm_pairing=args.ssm_pairing,
    )

    prompts = list(_DEFAULT_PROMPTS)
    if args.prompts_jsonl is not None:
        prompts = [
            json.loads(line)["prompt"]
            for line in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    records = []
    ar_tokens = 0
    ar_time = 0.0
    spec_tokens = 0
    spec_time = 0.0

    for idx, prompt in enumerate(prompts):
        messages = [{"role": "user", "content": prompt}]
        if getattr(tokenizer, "chat_template", None):
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            rendered = prompt
        input_ids = tokenizer(rendered, return_tensors="pt").input_ids.to(device)

        if idx == 0:
            _greedy_ar_decode(model, input_ids, max_new_tokens=8, eos_token_id=tokenizer.eos_token_id)
            speculative_decode_dual_state(
                model,
                input_ids,
                head=head,
                max_new_tokens=8,
                max_block_size=args.block_size,
                dynamic_width=not args.no_dynamic_width,
                eos_token_id=tokenizer.eos_token_id,
            )

        ar_out, ar_dt = _greedy_ar_decode(
            model,
            input_ids,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
        )
        spec_res = speculative_decode_dual_state(
            model,
            input_ids,
            head=head,
            max_new_tokens=args.max_new_tokens,
            max_block_size=args.block_size,
            dynamic_width=not args.no_dynamic_width,
            eos_token_id=tokenizer.eos_token_id,
        )
        exact_match, split_gap = _first_split_logprob_gap(model, ar_out, spec_res.token_ids)
        self_gap = _max_self_consistency_logprob_gap(model, spec_res.token_ids, prompt_len=int(input_ids.shape[1]))
        if not exact_match and split_gap > 1.0:
            raise AssertionError(
                f"Greedy parity first-split logprob gap {split_gap:.4f} > 1.0 on prompt {idx} (self_gap={self_gap:.4f})"
            )

        n_gen = spec_res.generated_tokens
        ar_tokens += n_gen
        ar_time += ar_dt
        spec_tokens += n_gen
        spec_time += spec_res.elapsed_seconds
        records.append(
            {
                "prompt_index": idx,
                "generated_tokens": n_gen,
                "exact_greedy_match": exact_match,
                "first_split_logprob_gap": split_gap,
                "max_self_prefill_logprob_gap": self_gap,
                "ar_tok_per_s": n_gen / ar_dt,
                "spec_tok_per_s": spec_res.tokens_per_second,
                "speedup": (n_gen / spec_res.elapsed_seconds) / (n_gen / ar_dt),
                "mean_accepted_tokens_per_step": spec_res.mean_accepted_tokens_per_step,
                "mean_chosen_block_size": spec_res.mean_chosen_block_size,
            }
        )
        logger.info(
            f"[Prompt {idx}] exact_match={exact_match} (gap={split_gap:.3f}) tau={spec_res.mean_accepted_tokens_per_step:.2f} "
            f"gamma_avg={spec_res.mean_chosen_block_size:.2f} AR={n_gen / ar_dt:.1f} tok/s "
            f"Spec={spec_res.tokens_per_second:.1f} tok/s ({(n_gen / spec_res.elapsed_seconds) / (n_gen / ar_dt):.2f}x)"
        )

    max_gap = max((r["first_split_logprob_gap"] for r in records), default=0.0)
    max_self_gap = max((r["max_self_prefill_logprob_gap"] for r in records), default=0.0)
    exact_rate = sum(1 for r in records if r["exact_greedy_match"]) / max(1, len(records))
    summary = {
        "model": args.model,
        "head_checkpoint": head_dir,
        "num_prompts": len(records),
        "exact_greedy_match_rate": exact_rate,
        "max_first_split_logprob_gap": max_gap,
        "max_self_prefill_logprob_gap": max_self_gap,
        "within_halo_bf16_1logprob_bar": max_gap <= 1.0,
        "overall_ar_tok_per_s": ar_tokens / max(1e-9, ar_time),
        "overall_spec_tok_per_s": spec_tokens / max(1e-9, spec_time),
        "overall_wall_speedup": (spec_tokens / max(1e-9, spec_time)) / max(1e-9, ar_tokens / max(1e-9, ar_time)),
        "mean_accepted_tokens_per_step": sum(r["mean_accepted_tokens_per_step"] for r in records)
        / max(1, len(records)),
        "mean_chosen_block_size": sum(r["mean_chosen_block_size"] for r in records) / max(1, len(records)),
        "records": records,
    }
    logger.info(f"Verification summary: {json.dumps({k: v for k, v in summary.items() if k != 'records'}, indent=2)}")
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

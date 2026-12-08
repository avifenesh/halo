# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- Category for optimization tracks: N/A
- Reference row for optimization tracks: N/A
- Best-use tracks: `firecrawl`
- Team lead: `@avifenesh`
- Branch of the public fork that holds the final code: `ft-nemotron-dualstate`

## What changed and why

`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` combines 23 Mamba-2 layers with 49.08 MB of constant FP32 state, 6 literal-NoPE GQA layers at 6.0 KiB per token, and 23 sparse MoE layers with 128 routed `relu2` experts at `top-6` holding 93.0% of trunk weights. Its shipped 1.30B 1-step MoE `mtp.*` tail reaches 0.83 to 0.85 single-token acceptance yet yields limited served gain. Single-token lookahead cannot amortize trunk MoE HBM amplification plus the tail's own 128-expert pass. Standard Transformer block drafters such as `DFlash` allocate a separate 5-layer KV cache of 2.68 GB per sequence at 128K context and cannot read the 23 Mamba-2 recurrent states.

We add `mtp_drafter_arch: "zero_kv_dual_state"` to Halo in `halo/models/mtp/dual_state.py`, `halo/models/mtp/spec.py`, `halo/models/mtp/speculative.py`, `halo/model_loading/parallel/mtp_head.py`, and `halo/configs/sft.py`:
1. Zero-KV Dual-State Block Architecture with 135.8M dense parameters and 0.00 bytes of extra KV or SSM cache: pairs Nemotron's 6 GQA layers `5, 12, 19, 26, 33, 42` with their preceding Mamba-2 layers `4, 11, 18, 25, 32, 41`. Each draft block reads the paired FP32 Mamba-2 anchor state via `extract_mamba2_anchor_states` with packed-document resets and cross-attends directly over the frozen NoPE GQA KV caches, followed by `K x K` causal block self-attention and diagonal adjacent-slot gating.
2. D-PACE Prefix-Survival Soft-KL Post-Training in Halo SFT and FSDP2: trains multi-anchor parallel blocks at `mtp_block_size: 8` and `mtp_anchors_per_row: 64` under detached prefix-survival weights minimizing teacher-to-draft forward KL under `mtp_loss_type: soft` and `mtp_train_scope: head_only`. The head integrates with Halo FSDP2 sharding, checkpoint save and resume, and held-out `mtp_acceptance` scoring.
3. Lossless Deferred-Commit Speculative Verification and FP32 Mamba-2 Step Parity Fix: `speculative_decode_dual_state` snapshots only the constant 49 MB Mamba-2 state, rolls back rejected GQA slots via view slicing, and advances accepted Mamba-2 prefixes directly from captured `in_proj` activations without a second trunk pass. During verification we also found and fixed an FP32-to-BF16 state-contraction truncation bug in upstream `transformers` `mamba2_selective_state_update` in `halo/models/families/nemotron_h.py` and opened upstream PR `https://github.com/huggingface/transformers/pull/51892`.

## Result

Measured on `RTX 6000 PRO` inside `halo:blackwell-1.3.0` at `temperature = 0.0` and `seed = 42` after 350 FSDP2 training steps in 5.8 minutes on 4,096 SHA-256-disjoint on-policy greedy completions harvested with `halo:vllm-0.32.0`.

### 3-Repeat Champion Verification

`16` disjoint held-out prompts x `128` new tokens x `3` repeats in `artifacts/nemotron_dual_state/champion_3repeat_summary.json`:

| Arm | Drafter Params | Extra KV/SSM Cache | Mean `tok/s` | Per-Repeat `tok/s` | Speedup vs Plain AR | Mean `tau` | Max First-Split Logprob Gap |
|---|---:|---:|---:|---|---:|---:|---:|
| Plain Autoregressive | `0` | `0.00 B` | `40.642 ± 0.221` | `40.48, 40.89, 40.56` | `1.000x` | `1.000` | `0.000` |
| Shipped `1.30B` MoE Release MTP | `1,300M` | `+GQA+MoE` | `49.613 ± 0.421` | `49.97, 49.72, 49.15` | `1.221x` | `1.852` | `1.500` |
| Zero-KV Dual-State dynamic width | `135.8M` | `0.00 B` | `55.988 ± 0.722` | `56.22, 56.56, 55.18` | `1.378x` | `2.293` | `0.875` |
| Zero-KV Dual-State `K = 8` block | `135.8M` | `0.00 B` | `58.782 ± 0.707` | `59.00, 59.36, 57.99` | `1.446x` | `2.906` | `0.875` |

### 3-Arm Causal Ablation

`24` disjoint held-out prompts x `128` new tokens = `3,072` tokens per arm in `artifacts/nemotron_dual_state/k1_v2_full_comparison.json`:

| Causal Ablation Arm | Held-Out `eval_mtp_acceptance_tv` | Held-Out `eval_mtp_acceptance_greedy` | Deep-Slot Accuracy `slot 3, 6, 7` | Served `tau` at `K = 8` | Served `tok/s` `K = 8 / dyn` | Max First-Split Logprob Gap |
|---|---:|---:|---|---:|---:|---:|
| Arm A Hidden-Only | `0.1877` | `0.2529` | `0.1904, 0.1001, 0.0791` | `2.853` | `59.54 / 56.20` | `1.250` |
| Arm B Zero-KV NoPE-GQA Only | `0.1961` | `0.2609` | `0.2036, 0.1040, 0.0870` | `2.914` | `59.74 / 58.09` | `1.250` |
| Arm C Full Zero-KV Dual-State | `0.1966` | `0.2603` | `0.2077, 0.1068, 0.0886` | `2.926` | `58.68 / 55.94` | `0.875` |

## Platforms used

- Firecrawl: Halo partner credits used for the 2025-2026 speculative decoding and hybrid SSM/MoE prior-art audit across DFlash, DSpine, DFly, D-PACE, Soft-MTP, HybridSpec, ReplaySSM, and MoE-Spec.

## How to reproduce

```bash
# 1. Train the Zero-KV Dual-State block drafter over frozen Nemotron-3.5-Lightning with Halo FSDP2:
torchrun --nproc_per_node=4 scripts/training/sft.py \
  examples/sft/nemotron_h/nemotron-3.5-lightning-dual-state-drafter.yaml \
  --report_to=none --seed=42

# 2. Run head-to-head lossless greedy verification against Plain AR and Release MTP:
python3 scripts/inference/run_k1_full_comparison.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --prompts-jsonl data/k1_4k/eval_holdout_64.jsonl \
  --max-prompts 16 --max-new-tokens 128 --block-size 8 \
  --arm arm_c_full_dual_state:checkpoints/nemotron-3.5-lightning-dual-state-drafter:1:1 \
  --output-json artifacts/nemotron_dual_state/champion_eval.json
```

Runs on `RTX 6000 PRO`: 1 GPU for inference verification in about 4 minutes, and 4 GPUs under FSDP2 for training.

## What it builds on

- DFlash: Block Diffusion for Flash Speculative Decoding, Chen et al. 2026: https://arxiv.org/abs/2602.06036
- DSpine: Breaking Token Independence in Parallel Block Drafters, 2026: https://arxiv.org/abs/2609.36173
- DFly / D-Cut: Block Speculative Decoding with Target KV Reuse, 2026: https://arxiv.org/abs/2607.25852
- D-PACE: Prefix-Survival Weighted Block Drafter Training, 2026: https://arxiv.org/abs/2605.18810
- Soft-MTP: Distributional Multi-Token Prediction Objective, 2026: https://arxiv.org/abs/2610.38331
- HybridSpec: Speculative Decoding for Hybrid Mamba-Attention Models, 2026: https://arxiv.org/abs/2611.04055
- ReplaySSM: State Rollback and Replay for SSM Speculative Decoding, 2026: https://arxiv.org/abs/2610.13778
- MoE-Spec: Expert-Aware Speculative Decoding for Mixture-of-Experts, 2026: https://arxiv.org/abs/2602.16052

## Limits

- `final_review` remains `false` pending HuggingFace Hub upload of the standalone 259.0 MiB BF16 `mtp.dual_state.*` safetensors checkpoint and final owner sign-off.
- In HuggingFace eager mode without `mamba_ssm` or `causal_conv1d` CUDA extensions, `_grouped_chunk_scan` pads multi-token verification blocks to `chunk_size = 128`, so fixed `K = 8` parallel drafting at `58.78 tok/s` outperforms `batch = 1` dynamic width truncation at `55.99 tok/s`.
- At 350 steps, adding the 6 FP32 Mamba-2 state readers in Arm C raises mean accepted length to `tau = 2.926` with peak shard `3.077`, reaches the highest `eval_mtp_acceptance_tv` of `0.1966` and deep-slot accuracy, and keeps `max_first_split_logprob_gap` at `0.875 <= 1.0`, while adding 1.8% drafting latency relative to Arm B Zero-KV GQA-Only at `58.68` vs `59.74 tok/s`.

## Acknowledgment

- Rules read and accepted by: `@avifenesh`, `2026-12-08`

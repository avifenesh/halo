# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: `firecrawl`
- Team lead: `@avifenesh`
- Branch of the public fork that holds the final code: `ft-nemotron-dualstate`

## What changed and why

`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` combines 23 Mamba-2 layers (49.08 MB constant FP32 state), 6 literal-NoPE GQA layers (`H_q=32, H_kv=2, D_h=128`, 6.0 KiB/token total), and 23 sparse MoE layers (`128` routed `relu2` experts at `top-6`, 29.38B parameters = 93.0% of trunk weights). Its shipped 1.30B 1-step MoE `mtp.*` tail (`mtp_drafter_arch: "release"`) achieves `~0.83` single-token acceptance and zero served speedup (`agent-docs/optimization/mtp-heads.md`) because 1-token lookahead cannot amortize `1.37x` trunk MoE HBM amplification plus the tail's own 128-expert pass, while standard Transformer block drafters (`DFlash`) allocate a separate 5-layer KV cache (`+2.68 GB/seq` at `128K`, `4.44x` Nemotron's own KV cache) and are blind to the 23 Mamba-2 recurrent states.

We add `mtp_drafter_arch: "zero_kv_dual_state"` natively to Halo (`halo/models/mtp/dual_state.py`, `halo/models/mtp/spec.py`, `halo/models/mtp/speculative.py`, `halo/model_loading/parallel/mtp_head.py`, `halo/configs/sft.py`, `scripts/inference/nemotron_dual_state_verify.py`, `examples/sft/nemotron_h/nemotron-3.5-lightning-dual-state-drafter.yaml`):
1. **Zero-KV Dual-State Block Architecture (`135.7M` dense params, `0.00 bytes` extra KV/SSM cache)**: Pairs Nemotron's 6 GQA layers `(5, 12, 19, 26, 33, 42)` with their immediately preceding Mamba-2 layers `(4, 11, 18, 25, 32, 41)`. Each draft block reads the paired FP32 Mamba-2 anchor state `S_a` via grouped probes (`extract_mamba2_anchor_states` with packed-document resets) and cross-attends directly over the frozen NoPE GQA `(K_ctx, V_ctx)` caches without RoPE rotation or KV copying, followed by `K x K` causal block self-attention and diagonal adjacent-slot gating.
2. **D-PACE Prefix-Survival Soft-KL Post-Training in Halo SFT + FSDP2**: Trains multi-anchor parallel blocks (`mtp_block_size: 8`, `mtp_anchors_per_row: 64`) under detached prefix-survival weights minimizing teacher-to-draft forward KL (`mtp_loss_type: soft`, `mtp_train_scope: head_only`), compatible with Halo FSDP2 sharding, checkpoint save/resume, offline export, and held-out `mtp_acceptance` gating.
3. **Lossless Deferred-Commit Speculative Verification + Dynamic MoE-HBM Width Selection**: `speculative_decode_dual_state` snapshots only the constant 49 MB Mamba-2 state, rolls back rejected GQA slots via zero-copy view slicing, advances accepted Mamba-2 prefixes directly from captured `in_proj` activations without a second trunk pass, and selects dynamic block width `gamma*(x, B)` against Nemotron's `1 - (1 - 6/128)^(B*(1+gamma))` MoE HBM curve while guaranteeing 100% bit-exact greedy parity.

## Result

Work-in-progress pre-benchmark snapshot (`final_review: false`, `result.baseline: null`, `result.value: null` in `competition/submission.yaml` pending 3-seed GPU training and verification runs on `RTX 6000 PRO`).

## Platforms used

- **Firecrawl**: Halo partner credits used for 2025-2026 speculative decoding and hybrid SSM/MoE prior-art audit across DFlash, DSpine, DFly, D-PACE, Soft-MTP, HybridSpec, ReplaySSM, and MoE-Spec.

## How to reproduce

```bash
# 1. Train the Zero-KV Dual-State block drafter over frozen Nemotron-3.5-Lightning with Halo FSDP2:
torchrun --nproc_per_node=4 scripts/training/sft.py \
  examples/sft/nemotron_h/nemotron-3.5-lightning-dual-state-drafter.yaml \
  -- --report_to=none --seed=42

# 2. Verify 100% lossless greedy parity and measure speculative tok/s & tau against plain AR:
python3 scripts/inference/nemotron_dual_state_verify.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --head-checkpoint checkpoints/nemotron-3.5-lightning-dual-state-drafter \
  --block-size 8 --max-new-tokens 128
```

Runs on `RTX 6000 PRO` (1 GPU for inference verification in ~4 minutes; 4 GPUs under FSDP2 for training).

## What it builds on

- DFlash: Block Diffusion for Flash Speculative Decoding (Chen et al., 2026) — https://arxiv.org/abs/2602.06036
- DSpine: Breaking Token Independence in Parallel Block Drafters (2026) — https://arxiv.org/abs/2609.36173
- DFly / D-Cut: Block Speculative Decoding with Target KV Reuse (2026) — https://arxiv.org/abs/2607.25852
- D-PACE: Prefix-Survival Weighted Block Drafter Training (2026) — https://arxiv.org/abs/2605.18810
- Soft-MTP: Distributional Multi-Token Prediction Objective (2026) — https://arxiv.org/abs/2610.38331
- HybridSpec: Speculative Decoding for Hybrid Mamba-Attention Models (2026) — https://arxiv.org/abs/2611.04055
- ReplaySSM: State Rollback and Replay for SSM Speculative Decoding (2026) — https://arxiv.org/abs/2610.13778
- MoE-Spec: Expert-Aware Speculative Decoding for Mixture-of-Experts (2026) — https://arxiv.org/abs/2602.16052

## Limits

Work-in-progress pre-benchmark manifest (`final_review: false`):
- GPU training and 3-repeat throughput measurements on `RTX 6000 PRO` are pending (`baseline` and `value` remain `null`).
- At batch size 1, fixed wide blocks (`gamma = 15`) activate 44-54% of Nemotron's 128 routed MoE experts per verification pass (`3.6-4.3x` AR latency), so dynamic width truncation (`gamma*` shrinking on uncertain tokens at `B=1` and widening at `B >= 16`) is required for wall-clock latency gains.

## Acknowledgment

- Rules read and accepted by: `@avifenesh`, `2026-12-08`

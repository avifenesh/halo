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

`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` combines 23 Mamba-2 layers with 49.08 MB of constant FP32 state, 6 literal-NoPE GQA layers at 6.0 KiB per token, and 23 sparse 128-expert `top-6` `relu2` MoE layers. Those MoE layers hold 93.0% of trunk weights. Its shipped `1.30B` 1-step MoE `mtp.*` tail runs its own 128-expert layer and drops vLLM KV capacity from `1,980` to `1,484` blocks, or `75.0%`. Full-attention Transformer drafters such as `570M` `DFlash` cannot read the 23 Mamba-2 states. They allocate 6 separate draft KV layers and cut vLLM KV capacity to `845` blocks, or `42.7%`.

We add `mtp_drafter_arch: "zero_kv_dual_state"` to Halo in `halo/models/mtp/dual_state.py`, `halo/models/mtp/spec.py`, `halo/models/mtp/speculative.py`, `halo/model_loading/parallel/mtp_head.py`, and `halo/configs/sft.py`, and serve it in `halo:vllm-0.32.0` Model Runner V2 via `scripts/inference/vllm_zero_kv_dual_state_proposer.py`:
1. Zero-KV Dual-State Architecture with `135.8M` dense parameters, `259.02 MiB` BF16 across `109` tensors, and `0.00` bytes of extra KV or SSM cache: pairs Nemotron's 6 GQA layers `5, 12, 19, 26, 33, 42` with preceding Mamba-2 layers `4, 11, 18, 25, 32, 41`. Each layer reads live FP32 Mamba-2 recurrent states through `extract_mamba2_anchor_states` during training and a `0.0225 ms` zero-copy Triton kernel in vLLM. It cross-attends directly over frozen NoPE-GQA paged KV in `0.039 ms`, then applies causal block self-attention, adjacent-slot gating, and CUDA graphs in `1.08` to `1.23 ms` end-to-end.
2. Multi-Domain, Multi-Turn D-PACE Soft-KL Post-Training in Halo SFT and FSDP2: trained for `1,100` 4-GPU FSDP2 steps at `max_length: 4096`, `mtp_block_size: 8`, and `mtp_anchors_per_row: 64` across `18,494` SHA-256-disjoint on-policy greedy conversations. The corpus merges `11,998` balanced `prose`, `software`, `agentic`, and `structured` rows, `2,400` 1-to-4 turn and long-context rows, and `4,096` seed rows. Held-out 8-slot `eval_mtp_acceptance_greedy` rose from `0.2381` to `0.3637` for a `+52.8%` gain, and `eval_mtp_acceptance_tv` rose from `0.1794` to `0.3073` for `+71.3%` across `186,600` positions. We also trained a `570M` `DFlash2DraftModel` for `850` 4-GPU DDP steps on the exact same `18,494`-row corpus as a controlled architecture baseline.
3. Lossless Speculative Verification and Upstream `transformers` Fix: `speculative_decode_dual_state` verifies blocks losslessly and fixes an FP32-to-BF16 state-truncation bug in upstream `transformers` `mamba2_selective_state_update` in `halo/models/families/nemotron_h.py`, submitted upstream as PR `https://github.com/huggingface/transformers/pull/51892`.

## Result

Measured on `1x RTX 6000 PRO` with `96` GB VRAM at `temperature = 0.0` and `seed = 42`.

### Production `halo:vllm-0.32.0` Model Runner V2 Tuned Matrix Across `928` Cells

Measured with `VLLM_COMPILE` and `FULL_AND_PIECEWISE` CUDA graphs at `max_model_len = 12288`, `gpu_memory_utilization = 0.90`, and `max_new_tokens = 256` in `artifacts/nemotron_dual_state/vllm_tuned_matrix_summary.json`. Allocated KV blocks are `1980` for Plain at `100.0%`, `1930` for Dual-State `K=2` at `97.5%` and `1907` for dynamic at `96.3%`, `1632` for Shipped DSpark at `82.4%`, `1493` and `1484` for Shipped `1.30B` Release MTP at `75.4%` and `75.0%`, `887` for Same-Corpus DFlash2 at `44.8%`, and `845` for Shipped DFlash at `42.7%`. Dual-State `K=2` preserves `2.18x` the KV blocks of Same-Corpus DFlash2 and `2.28x` those of Shipped DFlash.

#### 4-Domain Mean Throughput in `tok/s` Across Concurrency at `P = 512`

| Concurrency | Plain vLLM | Dual-State `K=2` / `tau` | Dual-State Dynamic / `tau` | Same-Corpus DFlash2 `570M` | Shipped DFlash `570M` | Shipped `1.30B` MTP `K=1` / Tuned | Shipped DSpark `570M` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `C = 1` | `187.5` | `243.6 / 2.38` | `236.1 / 2.60` | `165.9` | `236.6` | `242.1 / 241.7` | `283.0` |
| `C = 4` | `402.7` | `503.2 / 2.35` | `500.2 / 2.36` | `341.2` | `470.7` | `504.0 / 505.0` | `611.9` |
| `C = 8` | `632.8` | `712.6 / 2.35` | `734.5 / 2.37` | `488.9` | `693.0` | `749.6 / 751.5` | `901.2` |
| `C = 16` | `888.0` | `873.5 / 2.06` | `1092.6 / 2.36` | `748.6` | `1060.3` | `1102.7 / 1103.8` | `1405.5` |
| `C = 32` | `1378.3` | `1267.2 / 2.04` | `1576.1 / 1.81` | `1214.5` | `1576.6` | `1671.7 / 1675.1` | `1850.1` |
| `C = 64` | `1974.7` | `1824.5 / 2.04` | `1899.0 / 1.79` | `1678.4` | `1606.6` | `2311.0 / 1797.8` | `1298.9` |
| `C = 96` | `2338.3` | `2694.4 / 2.32` | `2313.5 / 2.00` | `1955.3` | `1539.9` | `2755.2 / 2194.3` | `1596.9` |
| `C = 128` | `2592.2` | `3169.7 / 2.41` | `2088.9 / 2.37` | `1898.5` | `1500.2` | `3095.5 / 2405.8` | `1352.0` |

Per-domain throughput at `P = 512, C = 1` moves from `189.23` to `240.76` on `prose`, `186.97` to `230.83` on `code`, `187.27` to `264.40` on `agentic` at `1.412x` and `tau = 2.93`, and `186.45` to `245.98` on `structured`. At `C = 128`, `Dual-State K=2` reaches `3574.98 tok/s` on `agentic`, `3100.98` on `prose`, `3048.47` on `structured`, and `2954.41` on `code`. `Dual-State dynamic` beats same-corpus `Trained DFlash2` on `116/116` cells with a `1.357x` mean speedup and up to `1.855x` under `K=2` at `C = 128`, and beats `Shipped DFlash` on `87/116` cells up to a `2.11x` mean at `C = 128`.

#### Prompt Lengths `P = 64..8192` and Multi-Turn Conversations `Turns 2..4`

| Regime | Plain vLLM | Zero-KV Dual-State | Same-Corpus DFlash2 | Shipped DFlash | Shipped `1.30B` MTP `K=1` | Shipped DSpark |
|---|---:|---:|---:|---:|---:|---:|
| `T=1, P=64, C=1 / C=96` | `190.8 / 2713.6` | `243.2 / 3155.2` | `176.2 / 2371.9` | `216.7 / 1704.3` | `242.6 / 3341.8` | `271.3 / 1751.2` |
| `T=1, P=2048, C=1 / C=16 / C=48` | `182.3 / 711.1 / 1105.8` | `223.6 / 832.1 / 1226.6` | `149.6 / 597.1 / 929.6` | `215.6 / 812.7 / 1205.9` | `228.7 / 823.6 / 1269.2` | `278.2 / 1020.0 / 1165.0` |
| `T=1, P=8192, C=1 / C=4 / C=16` | `158.2 / 277.0 / 416.0` | `168.7 / 298.2 / 443.6` | `114.4 / 213.6 / 338.9` | `167.9 / 282.5 / 431.8` | `175.2 / 296.1 / 430.1` | `210.8 / 344.3 / 512.4` |
| `Turn 2 @ 1024, C=1 / C=16` | `184.8 / 859.6` | `230.0 / 982.3` | `162.1 / 693.5` | `202.6 / 929.6` | `237.6 / 1006.9` | `282.8 / 1223.8` |
| `Turn 3 @ 2048, C=1 / C=16` | `181.6 / 769.2` | `222.1 / 877.1` | `157.6 / 633.6` | `227.2 / 856.9` | `227.0 / 902.3` | `274.5 / 1069.1` |
| `Turn 4 @ 4096, C=1 / C=16` | `173.7 / 621.4` | `206.7 / 670.2` | `140.7 / 509.4` | `200.9 / 664.6` | `207.4 / 672.5` | `254.8 / 810.3` |

### Standalone `halo:blackwell-1.3.0` 3-Repeat Verification

Across `16` disjoint prompts x `128` tokens x `3` repeats in `artifacts/nemotron_dual_state/champion_3repeat_summary.json`, Plain AR reaches `40.642 ± 0.221 tok/s` and Shipped `1.30B` Release MTP reaches `49.613 ± 0.421` at `1.221x` and `tau = 1.852` with a `1.500` max logprob gap. Dual-State dynamic reaches `55.988 ± 0.722` at `1.378x` and `tau = 2.293`, and Dual-State `K = 8` reaches `58.782 ± 0.707` at `1.446x` and `tau = 2.906` with a `0.875 <= 1.0` max logprob gap.

## Platforms used

- Firecrawl: Halo partner credits used for the 2025-2026 speculative decoding and hybrid SSM/MoE prior-art audit across DFlash, DSpine, DFly, D-PACE, Soft-MTP, HybridSpec, ReplaySSM, and MoE-Spec.

## How to reproduce

```bash
# 1. Train the Zero-KV Dual-State drafter over frozen Nemotron-3.5-Lightning with Halo FSDP2:
torchrun --nproc_per_node=4 scripts/training/sft.py \
  examples/sft/nemotron_h/nemotron-3.5-lightning-dual-state-drafter.yaml \
  --report_to=none --seed=42

# 2. Standalone Halo lossless verification on 1x RTX 6000 PRO in ~4 min:
python3 scripts/inference/nemotron_dual_state_verify.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --block-size 8 --max-new-tokens 128

# 3. Production halo:vllm-0.32.0 Model Runner V2 tuned matrix sweep:
python3 scripts/inference/run_vllm_tuned_matrix_sweep.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --drafter-safetensors checkpoints/nemotron_3p5_lightning_zero_kv_dual_state_v3_multidomain.safetensors \
  --mode dual_state_dynamic --num-spec-tokens 3 --dynamic-schedule 1-1:3,2-16:2,17-48:1,49-128:0 \
  --output-json artifacts/nemotron_dual_state/vllm_eval.json
```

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

- `final_review` remains `false` pending HuggingFace Hub upload of the `259.02 MiB` checkpoint and `18,494`-row dataset and owner sign-off.
- Bimodal MoE-HBM crossover: at `P = 512, C = 64`, 128-expert routing reaches full saturation and 4-domain mean dips to `1899.0` dynamic and `1824.5` `K=2` vs `1974.7 tok/s` Plain, or `0.962x`. Once Plain AR already loads 100% of experts, `K=2` rebounds to `2694.4` at `C = 96` for `1.152x` and `3169.7` at `C = 128` for `1.223x`.
- Pretraining-scale `570M` `DSpark-BF16` is `4.2x` larger with an SWA-1024 draft KV cache and leads at `C = 1..32` at `283.0` vs `243.6` for `C = 1` and `1850.1` vs `1576.1` for `C = 32`. It collapses at `C >= 48`, where Dual-State wins `20/20` cells by `1.05x` to `2.34x`. Shipped `1.30B` MoE Release MTP is `9.6x` larger with `446` fewer KV blocks and stays `3%` to `8%` ahead on `code` and `prose` at `C = 2..32`.

## Acknowledgment

- Rules read and accepted by: `@avifenesh`, `2026-12-08`

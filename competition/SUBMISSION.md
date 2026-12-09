# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category for optimization tracks: N/A
- Reference row for optimization tracks: N/A
- Best-use tracks: `firecrawl`, `nebius`, `baseten`, `lovable`
- Team lead: `@avifenesh`
- Branch of the public fork that holds the final code: `ft-nemotron-dualstate`

## What changed and why

`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` combines `23` Mamba-2 layers, `6` literal-NoPE GQA layers, and `23` `128`-expert `top-6` MoE layers holding `93.0%` of trunk weights. Existing speculative drafters cut vLLM KV capacity from `1980` blocks to `1484` on `1.30B` Release MTP and `845` on `570M` DFlash, while `570M` DSpark collapses to `0.693x` geomean at `C >= 48`. We add `Tether` via `mtp_drafter_arch: "zero_kv_dual_state"` in `halo/models/mtp/dual_state.py`, `halo/models/mtp/spec.py`, `halo/models/mtp/speculative.py`, `halo/model_loading/parallel/mtp_head.py`, and `halo/configs/sft.py`. We also fix an upstream `transformers` FP32-to-BF16 state-truncation bug in `halo/models/families/nemotron_h.py`, submitted as PR `https://github.com/huggingface/transformers/pull/51892`, and serve `Tether` in `halo:vllm-0.32.0` and `vLLM 0.34.0` via `scripts/inference/vllm_zero_kv_dual_state_proposer.py`.

`Tether` cross-attends directly to the target's upper `4` NoPE-GQA KV caches `19, 26, 33, 42` with `0.00` bytes of extra KV or SSM cache and `0` extra vocabulary tables. Its `_TokenFeedbackCell` runs the `704` MB frozen `lm_head` once across `K = 6` slots, gathers the top-`64` rows from `embed_tokens` at `344` KB for `2048x` less HBM traffic, and refines slots left-to-right. Across `2200` 4-GPU FSDP2 steps over `18494` SHA-256-disjoint on-policy conversations, `_TokenFeedbackCell` lifts held-out `6`-slot greedy acceptance across `245,700` positions from `0.3336` to `0.5884` for `+76.4%`, and TV overlap from `0.2657` to `0.5224`. Because `h_a^(51)` already projects Markovian Mamba-2 states, the `85.16M`-parameter `162.42` MiB Target-GQA drafter matches the `106.15M` Mamba-2 + GQA Dual-State drafter within `0.0026` at `0.5884` vs `0.5910` while running faster in vLLM at `688.83` vs `682.54 tok/s`.

## Result

We measured `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` on `1x RTX 6000 PRO` with `96` GB VRAM at `temperature = 0.0`, `seed = 42`, and `3` repeats. Standalone `halo:blackwell-1.3.0` lossless decoding over `16` held-out prompts x `128` new tokens at batch `1` rises from `40.585 tok/s` Plain AR and `49.400` on `1.30B` Release MTP to `81.818 tok/s` at `2.016x` and `tau = 3.912`, and `72.266` dynamic at `1.781x`. Across `3382` `vLLM` cells spanning `2644` server `halo:vllm-0.32.0` cells and `738` edge `vLLM 0.34.0` cells, the measured points from `baseline` to `value` are:

- `30B` `vLLM` `116`-cell geomean across `C = 1..128`, `P = 64..8192`, `Turns 1..4`, and `4` domains at `max_model_len = 12288`: `531.44 -> 688.83 tok/s` `Tether` dynamic for `#1` of `12` arms at `1.296x`, `tau = 2.855`, and `1919 / 1980 = 96.9%` KV blocks, and `531.44 -> 679.80` `Tether` `K=2` at `1.279x` with `116/116` wins vs Plain and `1938` blocks or `97.9%`, vs `666.89` `DSpark` at `1632` blocks, `634.90` / `605.66` `1.30B` Release MTP `K=1` / tuned at `1484` / `1493` blocks, `598.27` / `571.26` no-feedback ablation, `556.25` `DFlash` at `845` blocks, and `443.12` Same-Corpus `DFlash2` at `0.834x` and `887` blocks.
- `30B` `P = 512` 4-domain concurrency sweep from Plain to `Tether K=2 / Tether dynamic / Release MTP K=1 / DSpark` in `tok/s`: `C=1` `187.5 -> 264.6 / 267.4 / 242.1 / 283.0` with `agentic` `187.27 -> 317.42` at `1.695x`; `C=2` `285.9 -> 383.6 / 398.1 / 352.6 / 421.7`; `C=4` `402.7 -> 543.6 / 550.0 / 504.0 / 611.9`; `C=8` `632.8 -> 779.2 / 856.1 / 749.6 / 901.2`; `C=16` `888.0 -> 1223.6 / 1235.3 / 1102.7 / 1405.5`; `C=32` `1378.3 -> 1821.2 / 1834.0 / 1671.7 / 1850.1`; `C=64` `1974.7 -> 2516.0 / 2495.4 / 2311.0 / 1298.9`; `C=96` `2338.3 -> 2956.6 / 2944.7 / 2755.2 / 1596.9`; `C=128` `2592.2 -> 3334.9 / 2644.1 / 3095.5 / 1352.0` with `agentic` `2907.74 -> 3711.76` at `2.47x` `DSpark`.
- `30B` context and multi-turn means from Plain to `Tether`: `P=64, C=1 / C=96` `190.8 / 2713.6 -> 260.4 / 3512.3`; `P=2048, C=1 / C=16 / C=48` `182.3 / 711.1 / 1105.8 -> 258.0 / 913.8 / 1358.4`; `P=8192, C=1 / C=4 / C=16` `158.2 / 277.0 / 416.0 -> 188.1 / 322.0 / 476.5`; `Turns 2..4` at `C=1` `184.8 / 181.6 / 173.7 -> 265.7 / 261.2 / 237.8` and `C=16` `859.6 / 769.2 / 621.4 -> 1115.7 / 1007.0 / 747.9`.
- Cross-scale server `vLLM 0.32.0`: Dense `Nemotron-H-8B-Reasoning-128K` with `92.7M` `Tether` across `928` cells rises `409.57 -> 477.94 tok/s` for `1.1669x`, `1.399x` at `C=1`, and `4179 / 4273 = 97.8%` KV blocks; Flagship `Nemotron-3.5-Super-VL-120B-A12B` with `92.39M` `Tether` at `31.4x` smaller than `2.9B` MTP across `324` `TP=4` cells rises `590.17 -> 813.18 tok/s` dynamic for `1.3779x` vs Plain and `+7.57%` vs `755.96` `2.9B` MTP, and `806.51 tok/s` at `K=2` winning `34/36` cells vs `2.9B` MTP while preserving `2180352` vs `1810176` KV tokens at `K=1` for `+20.5%`.
- Consumer `RTX 5090` and `DGX Spark GB10` across `738` `vLLM 0.34.0` cells with zero-shot `BF16` `Tether` on `NVFP4` and `fp8_e4m3` KV: `RTX 5090` `32` GB `30B-NVFP4` rises `864.85 -> 1045.79 tok/s` for `#1` at `1.209x` and `550 / 606 = 90.8%` KV blocks vs `1020.89` MTP at `38.6%`, `867.74` DSpark at `47.9%`, and `599.97` DFlash at `25.4%`, while at the `23.52` GiB `32`K cliff all three competitors OOM with `0` blocks and `Tether` serves `701.20 -> 738.79 tok/s` up to `2122.57` at `C=16`, and `8B-BF16` rises `359.38 -> 402.84` for `1.121x`; `DGX Spark GB10` at `273` GB/s rises `60.72 -> 71.77` on `8B-BF16` for `1.182x`, `70.95 -> 101.43` on `30B-BF16` for `#1` at `1.430x` with `34/34` wins and `+12.7%` vs `89.98` MTP, and `41.25 -> 61.60 tok/s` on single-node `120B-NVFP4` for `1.494x` with `30/30` wins, `99.1%` KV pool, and `+9.75%` vs `56.13` `2.9B` MTP.

## How to reproduce

```bash
# run.command (1x RTX 6000 PRO, ~4 minutes):
python3 scripts/inference/nemotron_dual_state_verify.py --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --head-checkpoint Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether --block-size 6 --max-new-tokens 128

# finetune.command (4x RTX 6000 PRO, Halo FSDP2):
torchrun --nproc_per_node=4 scripts/training/sft.py examples/sft/nemotron_h/nemotron-3.5-lightning-dual-state-drafter.yaml --report_to=none --seed=42

# finetune.eval_command (1x RTX 6000 PRO, halo:vllm-0.32.0 tuned matrix):
python3 scripts/inference/run_vllm_tuned_matrix_sweep.py --model-path nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --dual-state-safetensors Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether --mode dual_state_dynamic --num-spec-tokens 3 --dynamic-schedule 1-16:3,17-128:2 --output-json /tmp/nemotron_tether_vllm_eval.json
```

`run.command` uses `1` GPU on `RTX 6000 PRO` and takes `4` minutes, pulling `Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether` and `Avifenesh/nemotron-tether-onpolicy-multidomain`.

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

- Under `K_max = 3` with `1919` KV blocks on `30B`, vLLM reserves `1 + K_max` Mamba state slots and fits `~112` requests in wave `1`, so `C = 128` runs in two waves at `2644.1` vs `2592.2 tok/s` Plain, whereas static `K = 2` with `1938` blocks fits `C = 128` in one wave at `3334.9 tok/s` and reaches `806.51` on `120B`.
- Pretraining-scale `570M` `DSpark-BF16` is `6.7x` larger with an SWA-`1024` draft KV cache and `256` MiB Markov table; it leads by `6%` to `13%` at `C <= 32` on `30B` at `1.420x` vs `1.316x`, then collapses to `0.693x` at `C >= 48` where `Tether` leads by `1.74x` to `2.47x` and wins overall `116`-cell geomean at `688.83` vs `666.89`.
- At matched single-slot `K = 1` on `120B-Super-VL`, `2.9B` Release MTP scores `0.9334` vs `0.8835` acceptance and `755.96` vs `739.75 tok/s` while using `44.4%` of KV capacity at `1810176` vs `2180352` tokens; multi-slot `Tether` at `K = 2` and dynamic leads at `806.51` to `813.18 tok/s`.
- On single-node `DGX Spark GB10` `120B-NVFP4` at `C <= 16`, `1.13B` `DSpark` at `K = 8` scores `64.08` vs `61.60 tok/s` for `+4.0%`, while cutting usable KV token capacity by `89.0%` from `1774738` to `195052` tokens.

## Acknowledgment

- Rules read and accepted by: `@avifenesh`, `2026-12-09`

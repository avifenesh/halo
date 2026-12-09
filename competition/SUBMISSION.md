# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` at revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`
- Category for optimization tracks: N/A
- Reference row for optimization tracks: N/A
- Best-use tracks: `firecrawl`, `nebius`, `baseten`, `lovable`
- Team lead: `@avifenesh`
- Branch of the public fork that holds the final code: `ft-nemotron-dualstate`
- Checkpoints: `https://huggingface.co/Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether`, `https://huggingface.co/Avifenesh/Nemotron-H-8B-Reasoning-128K-Tether`, `https://huggingface.co/Avifenesh/Nemotron-3.5-Super-VL-120B-A12B-Tether`
- Dataset: `https://huggingface.co/datasets/Avifenesh/nemotron-tether-onpolicy-multidomain` with `47512` SHA-256-disjoint rows across `train_30b`, `train_8b`, and `train_120b`

## What changed and why

`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` combines `23` Mamba-2 layers with `49.08` MB of constant FP32 state and `6` literal-NoPE GQA layers at `6.0` KiB per token. Another `23` sparse `128`-expert `top-6` `relu2` MoE layers hold `93.0%` of trunk weights. Its shipped `1.30B` 1-step MoE `mtp.*` tail runs a separate `128`-expert layer and cuts vLLM KV capacity from `1980` to `1484` blocks, or `75.0%`. Full-attention `570M` `DFlash` allocates `6` draft KV layers and cuts KV capacity to `845` blocks, or `42.7%`. `570M` `DSpark` adds an SWA-`1024` draft KV cache and a `256` MiB rank-`512` Markov vocabulary table, then collapses to `0.693x` geomean at `C >= 48`.

We introduce `Tether` via `mtp_drafter_arch: "zero_kv_dual_state"` in `halo/models/mtp/dual_state.py`, `halo/models/mtp/spec.py`, `halo/models/mtp/speculative.py`, `halo/model_loading/parallel/mtp_head.py`, and `halo/configs/sft.py`, and serve it in `halo:vllm-0.32.0` and `vLLM 0.34.0` Model Runner V2 via `scripts/inference/vllm_zero_kv_dual_state_proposer.py`:
1. Zero-Vocab Top-64 Token-Feedback Reranker `_TokenFeedbackCell` with `0.00` bytes of extra KV or SSM cache and `0` extra vocabulary tables: parallel block drafters without discrete token feedback suffer sharp slot-independence decay past slot `0`. `_TokenFeedbackCell` runs the `704` MB frozen `lm_head` once across `K = 6` slots, gathers the top-`64` candidate rows at `344` KB for `2048x` less HBM traffic, and steps left-to-right from `enorm(embed_tokens(y_{j-1}))` under a `0.35` base plus `0.65` feedback D-PACE Soft-KL objective. We train for `2200` 4-GPU FSDP2 steps at `mtp_block_size: 6`, `mtp_anchors_per_row: 112`, and `max_length: 4096` across `18494` SHA-256-disjoint on-policy conversations (`11998` balanced 4-domain rows, `2400` 1-to-4 turn and `2`K-`6`K rows, and `4096` seed rows). Held-out 6-slot `eval_mtp_acceptance_greedy` across `245700` positions rises from `0.3336` to `0.5884` for `+76.4%`, and `eval_mtp_acceptance_tv` rises from `0.2657` to `0.5224` for `+96.6%`.
2. Controlled 3-Arm Hybrid State Ablation: the trunk's final hidden state `h_a^(51)` already projects the Markovian Mamba-2 recurrent states at anchor `a`, whereas non-Markovian token history lives in the upper `4` NoPE-GQA KV caches `19, 26, 33, 42`. The `85.16M`-parameter `Target-GQA + Token-Feedback` arm is `162.42` MiB across `61` tensors. It matches the `106.15M`-parameter `Depth-Matched Mamba-2` `18, 25, 32, 41` + `GQA` Dual-State arm at `202.47` MiB and `81` tensors within `0.0026` greedy acceptance at `0.5884` vs `0.5910` and `0.5224` vs `0.5257` TV, while running faster in vLLM at `688.83` vs `682.54 tok/s` geomean. At `550` steps, the three arms score `0.5416` GQA-only, `0.5447` depth-matched Mamba, and `0.5429` top-tail Mamba `44, 46, 48, 50`.
3. Lossless Speculative Verification and Upstream `transformers` Fix: `speculative_decode_dual_state` verifies blocks losslessly and fixes an FP32-to-BF16 state-truncation bug in upstream `transformers` `mamba2_selective_state_update` in `halo/models/families/nemotron_h.py`, submitted upstream as PR `https://github.com/huggingface/transformers/pull/51892`.

## Result

Measured on `1x RTX 6000 PRO` with `96` GB VRAM at `temperature = 0.0` and `seed = 42`.

### Production `halo:vllm-0.32.0` Model Runner V2 Tuned Matrix Across `1392` Cells

Measured across `12` arms x `116` cells with `VLLM_COMPILE` and `FULL_AND_PIECEWISE` CUDA graphs at `max_model_len = 12288`, `gpu_memory_utilization = 0.90`, and `max_new_tokens = 256` in `artifacts/nemotron_dual_state/vllm_tuned_matrix_summary.json`. `Tether GQA+TF` ranks `#1` in `116`-cell geomean at `688.83 tok/s`, or `1.296x` vs Plain `531.44`, with `1919` KV blocks at `96.9%` and `tau = 2.855`. `Tether SSM+GQA+TF` follows at `682.54` for `1.284x` with `1915` blocks at `96.7%` and `tau = 2.848`, and `Tether GQA+TF` static `K=2` reaches `679.80` for `1.279x` with `1938` blocks at `97.9%` and `tau = 2.489`. Next are Shipped `DSpark-BF16` at `666.89` for `1.255x` with `1632` blocks at `82.4%`, and `550`-step `Tether TopTail+TF` at `664.24` for `1.250x` with `1914` blocks. Shipped `1.30B` Release MTP `K=1` reaches `634.90` for `1.195x` with `1484` blocks at `75.0%`, and tuned reaches `605.66` for `1.140x` with `1493` blocks. Our `6`-layer `135.8M` no-feedback ablation at `259.02` MiB scores `598.27` dynamic for `1.126x` with `1907` blocks and `571.26` at `K=2` for `1.075x` with `1930` blocks. Shipped `DFlash-BF16` scores `556.25` for `1.047x` with `845` blocks at `42.7%`, and `850`-step Same-Corpus `Trained DFlash2` scores `443.12` for `0.834x` with `887` blocks at `44.8%`. `Tether` static `K=2` beats Plain vLLM on `116/116` cells from `1.084x` to `1.520x`, and beats `15.3x`-larger `1.30B` Release MTP on `29/29` regime means and `109/116` cells, while dynamic wins `106/116` at `1.085x` geomean up to `1.322x`.

#### 4-Domain Mean Throughput in `tok/s` Across Concurrency at `P = 512`

| Concurrency | Plain vLLM | `Tether` `K=2` / `tau` | `Tether` Dynamic / `tau` | Same-Corpus DFlash2 | Shipped DFlash | Shipped `1.30B` MTP `K=1` / Tuned | Shipped DSpark |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `C = 1` | `187.5` | `264.6 / 2.53` | `267.4 / 2.96` | `165.9` | `236.6` | `242.1 / 241.7` | `283.0` |
| `C = 2` | `285.9` | `383.6 / 2.50` | `398.1 / 3.03` | `243.0` | `343.4` | `352.6 / 353.0` | `421.7` |
| `C = 4` | `402.7` | `543.6 / 2.50` | `550.0 / 2.98` | `341.2` | `470.7` | `504.0 / 505.0` | `611.9` |
| `C = 8` | `632.8` | `779.2 / 2.49` | `856.1 / 3.01` | `488.9` | `693.0` | `749.6 / 751.5` | `901.2` |
| `C = 16` | `888.0` | `1223.6 / 2.50` | `1235.3 / 2.96` | `748.6` | `1060.3` | `1102.7 / 1103.8` | `1405.5` |
| `C = 32` | `1378.3` | `1821.2 / 2.50` | `1834.0 / 2.51` | `1214.5` | `1576.6` | `1671.7 / 1675.1` | `1850.1` |
| `C = 64` | `1974.7` | `2516.0 / 2.51` | `2495.4 / 2.51` | `1678.4` | `1606.6` | `2311.0 / 1797.8` | `1298.9` |
| `C = 96` | `2338.3` | `2956.6 / 2.50` | `2944.7 / 2.51` | `1955.3` | `1539.9` | `2755.2 / 2194.3` | `1596.9` |
| `C = 128` | `2592.2` | `3334.9 / 2.51` | `2644.1 / 2.55` | `1898.5` | `1500.2` | `3095.5 / 2405.8` | `1352.0` |

At `P = 512, C = 1`, `Tether` lifts `prose` from `189.23` to `267.83 tok/s` at `tau = 2.93` and `code` from `186.97` to `245.68` under `K=2`. It lifts `agentic` from `187.27` to `317.42` at `1.695x` and `tau = 3.56`, and `structured` from `186.45` to `263.34` under `K=2`. At `C = 128`, `Tether` static `K=2` reaches `3711.76 tok/s` on `agentic` at `tau = 2.76`, `3289.92` on `prose`, `3205.77` on `structured`, and `3132.13` on `code`. Static `K=2` runs `2.47x` faster than `Shipped DSpark` at `1352.0` and `2.22x` faster than `Shipped DFlash` at `1500.2`. Dynamic `Tether` beats `Shipped DFlash` on `115/116` cells up to `2.084x` and `Trained DFlash2` on `116/116` cells at `1.555x` geomean up to `2.172x`.

#### Prompt Lengths `P = 64..8192` and Multi-Turn Conversations `Turns 2..4`

| Regime | Plain vLLM | `Tether` `K=2` / Dynamic | Same-Corpus DFlash2 | Shipped DFlash | Shipped `1.30B` MTP `K=1` | Shipped DSpark |
|---|---:|---:|---:|---:|---:|---:|
| `T=1, P=64, C=1 / C=96` | `190.8 / 2713.6` | `260.4 / 3512.3` `K=2` | `176.2 / 2371.9` | `216.7 / 1704.3` | `242.6 / 3341.8` | `271.3 / 1751.2` |
| `T=1, P=2048, C=1 / C=16 / C=48` | `182.3 / 711.1 / 1105.8` | `258.0 / 913.8 / 1358.4` | `149.6 / 597.1 / 929.6` | `215.6 / 812.7 / 1205.9` | `228.7 / 823.6 / 1269.2` | `278.2 / 1020.0 / 1165.0` |
| `T=1, P=8192, C=1 / C=4 / C=16` | `158.2 / 277.0 / 416.0` | `188.1 / 322.0 / 476.5` | `114.4 / 213.6 / 338.9` | `167.9 / 282.5 / 431.8` | `175.2 / 296.1 / 430.1` | `210.8 / 344.3 / 512.4` |
| `Turn 2 @ 1024, C=1 / C=16` | `184.8 / 859.6` | `265.7 / 1115.7` | `162.1 / 693.5` | `202.6 / 929.6` | `237.6 / 1006.9` | `282.8 / 1223.8` |
| `Turn 3 @ 2048, C=1 / C=16` | `181.6 / 769.2` | `261.2 / 1007.0` | `157.6 / 633.6` | `227.2 / 856.9` | `227.0 / 902.3` | `274.5 / 1069.1` |
| `Turn 4 @ 4096, C=1 / C=16` | `173.7 / 621.4` | `237.8 / 747.9` | `140.7 / 509.4` | `200.9 / 664.6` | `207.4 / 672.5` | `254.8 / 810.3` |

At `P = 8192`, `Tether SSM+GQA+TF` edges out `Tether GQA+TF` at `188.9 / 323.1 / 477.3` vs `188.1 / 322.0 / 476.5 tok/s`. Across slices, `Tether` dynamic reaches `1.316x` geomean at `C <= 32` and `1.203x` at `C >= 48`, or `1.269x` under `K=2` vs `0.693x` for `DSpark`. It reaches `1.280x` at `P >= 2048` vs `1.158x` for `1.30B` MTP, and `1.332x` across `Turns 2..4` vs `1.199x` for `1.30B` MTP.

### Standalone `halo:blackwell-1.3.0` 3-Repeat Verification

Across `16` disjoint prompts x `128` tokens x `3` repeats in `artifacts/nemotron_dual_state/v4_standalone_3repeat_summary.json`, Plain AR reaches `40.585 ± 0.158 tok/s`. Shipped `1.30B` Release MTP reaches `49.400 ± 0.147` at `1.217x`, `tau = 1.852`, and a `1.500` max split logprob gap. `Tether GQA+TF` dynamic reaches `72.266 ± 0.160` at `1.781x` and `tau = 2.968`, and `K = 6` reaches `81.818 ± 0.529 tok/s` at `2.016x`, `tau = 3.912`, and a `1.250` max split gap. On the default `4`-prompt `verify.py` check, `Tether` reaches `61.579` vs `40.609 tok/s` at `1.516x` with a `0.750 <= 1.0` gap. `Tether SSM+GQA+TF` reaches `71.188 ± 0.486` dynamic at `1.754x`, `tau = 2.952`, and `0.750` self-prefill gap, and `79.524 ± 0.318` at `K = 6` for `1.960x` and `tau = 3.849`.

### Cross-Scale Generalization on Dense `8B` and Flagship `120B-A12B` Across `2644` Server `vLLM` Cells

We also verify `Tether` across two additional `nemotron_h` scales in `halo:vllm-0.32.0`:
1. Dense `nvidia/Nemotron-H-8B-Reasoning-128K` at revision `2dcbcfd95b103843b6ad8e79690f34480ce5a5ae` has `52` layers with `24` dense `21504`-wide FFNs, `4` GQA layers `7, 18, 29, 40`, `0` MoE layers, and no shipped `mtp.*` head. Trained from `0.01454` cold greedy acceptance for `870` FSDP2 steps over `14380` on-policy conversations, `92.7M` `Tether GQA+TF` at `176.24` MiB reaches `0.3492` greedy and `0.2381` TV acceptance across `146600` positions, while `130.2M` `Tether SSM+GQA+TF` at `248.32` MiB reaches `0.3829` greedy and `0.2696` TV. Because dense FFNs hit the BF16 Tensor-Core roofline knee near `64` to `96` tokens vs `288` on `128`-expert MoE, applying the dense roofline schedule `1-16:3,17-32:2,33-128:0` across `928` cells in `artifacts/nemotron_h_8b_v4/vllm_8b_matrix_summary.json` lifts `116`-cell geomean from `409.57` Plain to `477.94 tok/s` at `1.1669x`. It reaches `1.399x` at `C = 1`, `1.2024x` across `96` `C <= 32` cells, and `1.0107x` across `20` `C > 32` cells vs `0.8124x` under the MoE schedule, winning `100/116` cells and retaining `4179 / 4273 = 97.8%` KV blocks.
2. Flagship `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` at revision `fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe` has `120.7B` text parameters across `88` layers with `40` `512`-expert `top-22` latent MoE layers, `8` GQA layers, and a `2.9B` shipped MoE MTP tail. We warm-started from a `600`-step Pure-`ETP=4` fit that ran for `2757` seconds over `4000` local `TP=4` conversations and `5844300` tokens, climbing from `0.01512` to `0.3982` greedy and `0.3178` TV across `85220` positions. We then scaled via `scripts/training/train_dual_state_cached_ddp.py` across `17780` on-policy conversations, packed into `4096` `4`K train sequences and `24` val sequences, for `12` DDP epochs of `6144` steps and `195000000` tokens in `1240.3` seconds at `103.1` seconds per epoch. At `92.39M` parameters and `176.24` MiB, `Tether GQA+TF` is `31.4x` smaller than `2.9B` MTP and reaches `0.5982` greedy acceptance, `0.5407` TV overlap, and `3.4590` Top-`64` block `tau` across `32040` positions, with per-slot scores `0.7938, 0.7042, 0.6028, 0.5301, 0.4694, 0.4145`. Across `324` `TP=4` cells in `artifacts/nemotron_120b_v4/vllm_120b_matrix_summary.json`, `Tether` under `1-16:3,17-32:2,33-128:1` reaches `813.18` vs `590.17 tok/s` Plain for `1.3779x` overall, `1.7659x` at `C = 1`, `1.4836x` at `C <= 32`, `1.1884x` at `C > 32`, `1.3423x` across `Turns 2..4`, and `1.2663x` at `P >= 2048` with `36/36` wins vs Plain and `tau = 2.499`. That is `1.0757x` or `+7.57%` faster than `2.9B` Release MTP at `755.96 tok/s`, winning `26/36` cells. Under static `K = 2`, `Tether` reaches `806.51 tok/s` for `1.3666x` vs Plain, `1.6044x` at `C = 1`, `1.2422x` at `C > 32`, `36/36` wins vs Plain, `tau = 2.585`, and `1640740` KV tokens, beating `2.9B` Release MTP by `1.0669x` or `+6.69%` on `34/36` cells for a `94.4%` win rate. Schedule `1-32:2,33-128:1` reaches `796.80 tok/s` for `1.3501x` vs Plain and `1.0540x` vs `2.9B` MTP with `1641910` KV tokens. Under static `K = 1`, `Tether` reaches `739.75 tok/s` for `1.2535x` vs Plain with `36/36` wins, `tau = 1.883`, and `0.8835` slot-`0` acceptance vs `0.9334` on `2.9B` MTP, while preserving `2180352` KV tokens vs `1810176` on `2.9B` MTP for `+20.5%` capacity against `3258554` Plain.

### Consumer `RTX 5090` and Unified-Memory `DGX Spark GB10` Verification Across `738` `vLLM 0.34.0` Cells

To test KV-cache starvation and narrow memory-bandwidth ceilings outside datacenter GPUs, we extend `ZeroKvDualStateV2Speculator` with a fused Triton sub-paged `FP8` cross-attention kernel and quantized `lm_head` projection. Our `BF16`-trained `Tether` checkpoints run zero-shot on `NVFP4` targets at `kv_cache_dtype = fp8_e4m3` across `738` cells and `6` suites in `artifacts/nemotron_edge_kv_stress/edge_kv_bandwidth_summary.json`:
1. `32` GB Desktop `GeForce RTX 5090` with `31.36` GiB VRAM and `1792` GB/s GDDR7: on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` at `max_model_len = 16384` across `34` cells from `C = 1` to `32`, `Tether` dynamic ranks `#1` at `1045.79 tok/s` geomean, or `1.209x` vs `864.85` Plain and `1.51x` peak with `31/34` wins and `tau = 2.802`, retaining `550 / 606 = 90.8%` KV blocks. Static `K = 2` reaches `999.21 tok/s` at `1.155x` with `575` blocks at `94.9%` and peaks at `3653.68 tok/s` at `C = 32`. Because `NVFP4` leaves `mtp.*` in `BF16`, Shipped `1.30B` Release MTP drops KV blocks to `234` at `38.6%` and `1020.89 tok/s` for `1.180x`. `570M` `DSpark` drops KV blocks to `290` at `47.9%` and `867.74 tok/s` for `1.003x`, while `570M` `DFlash` drops KV blocks to `154` at `25.4%` and falls to `599.97 tok/s` for `0.694x`. Under a `24` GB consumer VRAM cliff at `gpu_memory_utilization = 0.75` or `23.52` GiB and `max_model_len = 32768` across `22` cells, `Release MTP`, `DSpark`, and `DFlash` all fail engine initialization with `0` KV blocks. `Tether` retains `201 / 224 = 89.7%` KV blocks and reaches `738.79` vs `701.20 tok/s` Plain at `1.054x` geomean, `1.31x` peak, and `2122.57 tok/s` at `C = 16`. On Dense `8B` `BF16` at `max_model_len = 32768`, `Tether` lifts `34`-cell geomean from `359.38` to `402.84 tok/s` for `1.121x`, `1.27x` at `C = 1`, `1.68x` peak, and `612 / 650 = 94.2%` KV blocks.
2. `121.69` GiB Unified-Memory `NVIDIA DGX Spark GB10` at `273` GB/s LPDDR5x: on Dense `8B` `BF16` across `34` cells, `Tether` lifts geomean from `60.72` to `71.77 tok/s` for `1.182x`, `1.35x` at `C = 1`, `1.79x` peak, and `4853 / 5435 = 89.3%` KV blocks. On `30B-A3B` `BF16` across `34` cells and `6` arms, `Tether` dynamic ranks `#1` at `101.43 tok/s`, or `1.430x` vs `70.95` Plain, `1.69x` at `C = 1`, and `1.94x` peak with `34/34` wins, `3194 / 3389 = 94.2%` KV blocks, and `tau = 2.946`. Static `K = 2` follows at `97.28 tok/s` for `1.371x` with `3254` blocks at `96.0%` and `341.62 tok/s` at `C = 32`. `Tether` dynamic beats `1.30B` Release MTP at `89.98 tok/s`, `1.268x`, and `2736` blocks by `+12.7%`, beats `570M` `DSpark` at `76.96 tok/s`, `1.085x`, and `2752` blocks by `+31.8%`, and beats `570M` `DFlash` at `57.79 tok/s`, `0.815x`, `1450` blocks, and `0/34` wins. On single-node `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` across `30` cells from `C = 1` to `16`, `92.39M` `Tether` dynamic reaches `61.60 tok/s` for `1.494x` vs `41.25` Plain, `1.70x` at `C = 1`, `2.04x` peak, `30/30` wins, and `tau = 2.937` while keeping `31.81 / 32.09` GiB or `99.1%` KV pool memory and `551284` KV tokens. Static `K = 2` reaches `60.42 tok/s` for `1.465x` with `31.97` GiB or `99.6%` KV pool and `717040` KV tokens, so both surpass `2.9B` Release MTP at `56.13 tok/s`, `1.361x`, `27.32` GiB, and `777216` tokens by `+9.75%` and `+7.64%`.

## Platforms used

- Firecrawl: Halo partner credits used for the 2025-2026 speculative decoding and hybrid SSM/MoE prior-art audit across DFlash, DSpine, DFly, D-PACE, Soft-MTP, HybridSpec, ReplaySSM, and MoE-Spec.
- Nebius Token Factory: Halo partner credits used for `96`-stream parallel `temperature = 0.0` on-policy trace generation on `nvidia/Nemotron-3.5-Super-VL` across `14169` API requests with `5596779` prompt tokens and `7668921` completion tokens for `13265700` total tokens, yielding `12000` SHA-256-disjoint `120B` conversations.
- Baseten: Halo partner credits used for `18`-stream parallel `temperature = 0.0` on-policy trace generation on `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` across `2077` API requests with `760480` prompt tokens and `1135656` completion tokens for `1896136` total tokens, yielding `1780` SHA-256-disjoint `120B` conversations at `6967.8` aggregate completion `tok/s` across `114` combined streams in `1263.6` seconds.
- Lovable: used to build the interactive `3382`-cell `Tether` research monograph and live `3`-tier Blackwell `vLLM` roofline telemetry explorer across `8B` Dense, `30B-A3B` Sparse MoE, and `120B-A12B` Latent-MoE.

## How to reproduce

```bash
# 1. Train the 4-layer Tether drafter over frozen Nemotron-3.5-Lightning with Halo FSDP2:
torchrun --nproc_per_node=4 scripts/training/sft.py \
  examples/sft/nemotron_h/nemotron-3.5-lightning-dual-state-drafter.yaml \
  --report_to=none --seed=42

# 2. Standalone Halo verification on 1x RTX 6000 PRO in ~4 min (auto-downloads from HuggingFace):
python3 scripts/inference/nemotron_dual_state_verify.py \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --head-checkpoint Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether \
  --block-size 6 --max-new-tokens 128

# 3. Production halo:vllm-0.32.0 Model Runner V2 tuned matrix sweep (or OpenAI HTTP server via serve_vllm_zero_kv):
python3 scripts/inference/run_vllm_tuned_matrix_sweep.py \
  --model-path nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --dual-state-safetensors Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether \
  --mode dual_state_dynamic --num-spec-tokens 3 --dynamic-schedule 1-16:3,17-128:2 \
  --output-json /tmp/nemotron_tether_vllm_eval.json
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

- `final_review` remains `false` pending owner sign-off before pushing to the public fork.
- vLLM hybrid Mamba `align` slot reservation at `K_max = 3`: with `1919` KV blocks on `30B` and `1320960` KV tokens on `120B` `TP=4`, reserving `1 + K_max` Mamba state slots fits `~112` sequences in wave `1` on `30B`, so `C = 128` runs in two waves at `2644.1` vs `2592.2 tok/s` Plain, or `1.020x`. Static `K = 2` has `1938` blocks on `30B` and `1640740` KV tokens on `120B`, reaching `3334.9 tok/s` on `30B` for `1.287x` and `806.51 tok/s` geomean on `120B` with `34/36` wins vs `2.9B` MTP.
- Pretraining-scale `570M` `DSpark-BF16` is `6.7x` larger with an SWA-`1024` draft KV cache and `256` MiB Markov table, and leads by `6%` to `13%` at `C <= 32` on `30B` at `1.420x` vs `1.316x` geomean. At `C >= 48` it collapses to `0.693x`, whereas `Tether` leads by `1.74x` to `2.47x` and wins overall `116`-cell geomean at `688.83` vs `666.89 tok/s` with `287` to `306` more KV blocks.
- At matched single-token drafting `K = 1` on `120B-Super-VL`, pretraining-scale `2.9B` Release MTP has slightly higher single-slot acceptance at `0.9334` vs `0.8835` and `755.96` vs `739.75 tok/s` while consuming `44.4%` of KV capacity at `1810176` vs `2180352` KV tokens on `92.39M` `Tether`. Multi-slot `Tether` at `K = 2` and `1-16:3,17-32:2,33-128:1` beats `2.9B` Release MTP on overall throughput at `806.51` to `813.18` vs `755.96 tok/s`.
- On single-node `DGX Spark GB10` `120B-NVFP4` at `C <= 16`, `12.2x`-larger `1.13B` `RedHatAI` `DSpark` at `K = 8` and `25.84` GiB KV pool edges `K = 3` `Tether` by `4.0%` geomean at `64.08` vs `61.60 tok/s` or `1.554x` vs `1.494x`, while cutting usable KV token capacity by `89.0%` from `1774738` to `195052` tokens and hitting `95.8%` KV usage at `C = 16, P = 512` vs `25.8%` to `34.1%` on `Tether`.

## Acknowledgment

- Rules read and accepted by: `@avifenesh`, `2026-12-09`

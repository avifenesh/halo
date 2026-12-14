# SpliceMem for Muse-Glimmer-30B

- Team lead: @avifenesh
- Track: `ft-meta` · Partner tracks: `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`
- Model: `meta-models/Muse-Glimmer-30B`
- Public fork branch: [ft-meta-splicemem](https://github.com/avifenesh/halo/tree/ft-meta-splicemem)

[Interactive results, degradation audit, and reproduction guide](https://huggingface.co/spaces/Avifenesh/muse-splicemem) · [Weights](https://huggingface.co/Avifenesh/Muse-Glimmer-30B-SpliceMem) · [Data](https://huggingface.co/datasets/Avifenesh/splicemem-muse-glimmer-data) · [X post](https://x.com/avi_fenesh/status/2132341923494895736)

## What changed and why

`Muse-Glimmer-30B` has 52 language layers. Thirty-nine use sliding-window RoPE with a `2048`-token window, and 13 global layers (`3, 7, ..., 51`) use no rotary embeddings (`NoPE`). When documents are prefilled independently and only those 13 global NoPE KV caches are stored, block KV memory drops by `4.0x` from `53.2` to `13.3 KB/token`. Blocks can then concatenate in any order without RoPE re-indexing. On stock weights, dropping the 39 local block caches lowers 3-seed held-out accuracy on `ho250` from `85.87%` to `25.07%` and `LongBench 2wikimqa` from `71.75%` to `3.92%`.

I extended Halo `1.3.0` self-distillation with a compiled block-diagonal FlexAttention mask (`splicemem_flex`) and dynamic block permutation. I trained one rank-`64`, alpha-`128` PEFT LoRA that adapts `self_attn.gate_proj` alongside standard projections, uses zero-VRAM `disable_adapter()` reference-KL, and aligns hidden states at global layers `15, 27, 39, 51`.

## Result

I ran `ho250` (`250` held-out items) across `3` stochastic repeats with seeds `17, 42, 137` in BF16 against [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7). Sampling used temperature `0.6`, `top_p` `0.95`, `top_k` `64`, and up to `384` new tokens.

| Model and KV mode | Block KV / tok | Mean accuracy +- SD (`3` seeds) | Reversed order | Order agreement | Warm TTFT |
|---|---:|---:|---:|---:|---:|
| Base · Full `52`L | `53.2` KB | `85.87 +- 0.46%` | n/a | n/a | `1626.5` ms |
| Base · `13`L-NoPE Splice | `13.3` KB | `25.07 +- 1.01%` | `26.27 +- 1.40%` | `77.07%` | `54.5` ms |
| SpliceMem-v12-Gold · Full `52`L | `53.2` KB | `86.53 +- 1.22%` | n/a | n/a | `1173.4` ms |
| SpliceMem-v12-Gold · `13`L-NoPE Splice | `13.3` KB | `80.93 +- 2.05%` | `81.20 +- 1.74%` | `96.40%` | `54.8` ms (`21.41x`) |

In single greedy runs on external `THUDM/LongBench`, `SpliceMem-v12-Gold` `13`L-NoPE Splice beats Base Full `52`L on `2wikimqa` at `73.36%` vs `71.75%` across `200` items with `27.4x` faster TTFT, and on `hotpotqa` at `66.04%` vs `55.2%` across `200` items with `48.5x` faster TTFT. It also leads on `multifieldqa_en` at `49.9%` vs `46.06%` across `150` items (`25.3x` TTFT) and `LongBench-v2` Multi-Doc `32`K-`128`K at `51.79%` vs `44.64%` across `56` items (`143.6x` TTFT, `36.4x` warm E2E). On `HO9` in `vLLM` `0.32.0`, accuracy rises from `65.63%` to `69.52%` across `899` items (`p=0.00082`), and reaches `70.25%` vs `68.88%` across `800` items without `world_physics`.

## How to reproduce

From the submission root inside `halo:blackwell-1.3.0`, run this command once per seed (`17`, `42`, `137`):

```bash
bash artifacts/splicemem/eval_submission.sh
```

The [evaluation script](../artifacts/splicemem/eval_submission.sh) disables implicit tokens, checks SHA-256 digests on `heldout_250.jsonl` and `Avifenesh/Muse-Glimmer-30B-SpliceMem`, scores both models, and writes under `/tmp`. To replay both Halo `1.3.0` FSDP2 training stages on four GPUs (`350` steps on `5,104` rows at seed `202610`, then `250` steps on `4,800` rows at seed `202612`), run `python3 competition/splicemem/train.py`.

## Limits and multi-document degradation

On `3`-to-`4` hop chains, `v12-Gold` `13`L-NoPE Splice trails its own Full `52`L score on `2wikimqa` by `9.57` points at `73.36%` vs `82.93%`, and scores `45.0%` and `55.0%` on the two multi-hop collision probes in `AdvKV-120` (`82.5%` overall). On `95`K multi-filing `AA-LCR` across `100` sets, naive `13`L-NoPE drops from Meta's `80.0%` to `23.0%`. Two-Tier `Splice-Zoom` recovers `54.0%` at `k=14` and `55.0%` at `k=20` with `7.3x` faster TTFT, whereas the same Wave `15` control trained for `300` steps on `5,008` rows reaches `76.0%` in Full `52`L and `Company_Documents` drops from `77.78%` to `46.03%`.

On `116`K `BEAM-128K`, implicit `event_ordering` without timestamps falls to `6.25%` (`1/16` on `160` items) and `0.0%` (`0/40` on `400` items), which lowers overall accuracy to `60.0%` and `53.5%` against Meta's `65.1%`. Across the other nine abilities, Two-Tier averages `66.67%` on `144` items and `59.44%` on `360` items. In `SWE-Bench Pro V2` across `10` live tasks, `0`-turn SWA scores `0.0%`, while keeping recent turns in L1 SWA recovers `50.0%` (`5/10` vs `51.2%`).

## Sources

[Prior work, datasets, and partner usage](submission.yaml) · [Training notes](splicemem/README.md) · [Session excerpts](splicemem/trajectories.tar.gz) · [Raw run logs](../artifacts/splicemem/)

## Acknowledgment

- Rules read and accepted by: `@avifenesh`, `2026-12-09`

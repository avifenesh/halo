# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: `nebius`, `firecrawl`, `lovable`, `openrouter`, `modal`
- Team lead: `@avifenesh`
- Branch of the public fork that holds the final code: `work`

## What changed and why

`SpliceMem` exploits `Muse-Glimmer-30B`'s 3:1 hybrid architecture—39 `sliding_attention` RoPE layers (`sliding_window=2048`) interleaved with 13 literal `NoPE` global layers (`layer_rope_theta=0`, indices `{3,7,...,51}`, `13.3 KB/tok`) and post-SDPA sigmoid attention gating (`self_attn.gate_proj`). At inference, each memory/document block is prefilled independently once, **all 39 local SWA-RoPE block KV caches are discarded** (75% / 4.0× KV storage & transfer reduction), and only the 13 global NoPE layers are spliced in any arbitrary order with **zero RoPE re-indexing** and **zero token recomputation** (`23.33×` lower TTFT: `1,191.6 ms → 51.1 ms`). In `scripts/training/splicemem_distill.py`, we post-train a LoRA adapter (`r=64`, explicitly unlocking `self_attn.gate_proj`) using dynamic block-order permutation augmentation, an exact Gate-A dual attention mask (`max |Δlogit| = 0.375` vs. true KV splice), Full-Attention-to-SpliceMem on-policy Reverse-KL self-distillation (`OPD`), and a 30% cleaned on-policy Replay KL anchor.

## Result

Pilot merged checkpoint (`100` steps, `1× RTX 6000 PRO`, `halo:blackwell-1.3.0`, `seed=17`, `temp=0.6`, `top_p=0.95`, `top_k=64`):
- **Headline — Locked 250-Item 5-Pillar Real Held-Out (`heldout_real.jsonl`, `n=250`):** `24.0%` (base) → **`80.0%`** (SpliceMem LoRA, **`+56.0 pp`**, 95% CI `[+49.6, +62.4] pp`, Paired McNemar `143 wins / 3 losses`, **`p = 1.16e-38`**) at **`30.03×` faster TTFT** (`1,629.1 ms → 54.3 ms`).
  - `code_and_abstention` (`n=50`): `38.0% → 100.0%` (`+62.0 pp`, `p=9.31e-10`)
  - `multi_hop_ledger_agg` (`n=50`): `4.0% → 90.0%` (`+86.0 pp`, `p=2.27e-13`)
  - `order_free_temporal_conflict` (`n=50`): `14.0% → 84.0%` (`+70.0 pp`, `p=5.53e-10`)
  - `real_hotpot_multihop` (`n=50`): `44.0% → 72.0%` (`+28.0 pp`, `p=5.19e-4`, within 4 pp of `76%` Full)
  - `real_musique_multihop` (`n=50`): `20.0% → 54.0%` (`+34.0 pp`, `p=7.63e-5`; Full `54.0% → 64.0%`)
  - **OOD 8-Block Generalization (`n=75`, unseen in training):** `18.67% → 76.00%` (`+57.33 pp`, `44/1`, `p=2.61e-12`, `96.0%` perm agree)
  - **Order-Free Perm Agreement (`n=250`):** `74.8% → 95.2%` | **Full-Attention Retained (`n=250`):** `85.6% → 88.0%` (`+2.4 pp`)
- **General Capability & VLM Retention (180-item 9-subject `dev9_seed17`):** `62.78%` (base) → **`62.22%`** (`pilot_100`, `Δ = -0.56 pp`, McNemar `9/10`, **`p = 1.0`**; VLM `visual_reasoning` `85.0%`, `doc_extraction` `100.0%`).
- **48-Task Multi-Block Pilot (`~4,100` tok, 5 blocks):** `35.42%` → **`100.0%`** (`+64.58 pp`, `0.0 pp` gap vs. Full, `100%` perm agree, `23.33×` TTFT).

*(WIP: 4-GPU FSDP2 ZeRO-3 multi-epoch 8K–16K scaling, 3-seed repeats, 4-way causal ablations, 13L vs 52L PCIe Pareto, DFlash `τ`, and locked 899-item held-out retention are next.)*

## How to reproduce

```bash
python3 scripts/eval/eval_splicemem_benchmark.py --data /mnt/Data/splicemem_data/heldout_real.jsonl --model-path /mnt/Data/models/muse-glimmer-30b-splicemem-pilot100 --max-new-tokens 384 --temperature 0.6 --seed 17
```

Requires `1× RTX 6000 PRO` (`halo:blackwell-1.3.0`), ~15 minutes per 125-item shard.

## What it builds on

`SpliceMem` builds on three converging lines of research. First, from position-independent KV caching (PIC)—**Block-Attention** (Ma et al., 2024), **TurboRAG** (Lu et al., 2024), **KV-Fusion** (Oh et al., 2025), and **KVLink** (Yang et al., NeurIPS 2025)—we adopt offline independent block KV precomputation and block-isolated training masks, while uniquely exploiting `Muse-Glimmer-30B`'s **RNoPE-SWA** hybrid topology (Yang et al., 2025) to discard all 39 local SWA-RoPE block KVs and splice only the 13 global NoPE layers with zero RoPE re-indexing, zero recomputation, and exact order invariance. Second, we build on **On-Policy Context Distillation (OPCD)** (Ye et al., 2026) and **SemPIC** (Xie et al., 2026) via Full-Attention-to-SpliceMem Reverse-KL distillation anchored by 30% on-policy Replay KL. Third, we build on **Gated Attention** (Qiu et al., NeurIPS 2025) by targeting `self_attn.gate_proj` with LoRA, and follow **Cestola et al. (2026)** (`arXiv:2609.31415`) for leak-free KV-reuse evaluation.

## Limits

Current numbers are from a 100-step 1-GPU pilot checkpoint (`final_review: false`); an `8.0 pp` Full-vs-Splice gap remains on the 250-item held-out (`88.0%` vs `80.0%`), concentrated in OOD 8-block items (`76.0%`), `real_musique_multihop` (`54.0%`), and `order_free_temporal_conflict` (`84.0%`). Tasks requiring strict implicit chronological order without content timestamps/dates cannot rely on order-free splicing (standard Full-Attention mode remains 100% intact on the same weights as a zero-cost toggle). Multi-epoch 4-GPU FSDP2 8K–16K scaling, 3-seed repeats, 4-way causal ablations, DFlash `τ` acceptance, and locked 899-item general held-out checks are next.

## Acknowledgment

- Rules read and accepted by: @avifenesh, 2026-12-03

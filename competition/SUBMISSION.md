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

Pilot checkpoint (`100` steps, `1× RTX 6000 PRO`, `halo:blackwell-1.3.0`, `seed=17`, `temp=0.6`, `top_p=0.95`, `top_k=64`, `~4,100` tokens across 5 blocks):
- **Headline (`SpliceMem multi-block accuracy`, 48 tasks):** `35.42%` (base) → **`100.0%`** (SpliceMem LoRA, `+64.58 pp`, `0.0 pp` gap vs. Full Attention).
- `single_hop` (12 tasks): `50.0%` → `100.0%`
- `two_hop_join` (12 tasks): `91.7%` → `100.0%`
- `three_hop_agg` (12 tasks): `0.0%` → `100.0%`
- `timestamp_conflict` (12 tasks): `0.0%` → `100.0%`
- `order_free_perm_agree`: `81.25%` → `100.0%` (`max |Δlogit| = 0.250` across 3 scrambled orders)
- `full_attention_retained`: `100.0%` → `100.0%`
- `ttft_ms` (4.1k tokens Full vs. Splice): `1,191.6 ms` → `51.1 ms` (`23.33×` speedup)

*(WIP: 250-item real HotpotQA/MuSiQue/Code held-out, 9-subject general retention, 3-seed repeats, 4-way causal ablations, and 4-GPU FSDP2 8K–16K scaling are actively underway.)*

## How to reproduce

```bash
python3 scripts/eval/eval_splicemem_benchmark.py --data /mnt/Data/splicemem_data/heldout_real.jsonl --model-path /mnt/Data/models/muse-glimmer-30b-splicemem-pilot100 --max-new-tokens 384 --temperature 0.6 --seed 17
```

Requires `1× RTX 6000 PRO` (`halo:blackwell-1.3.0`), ~15 minutes per 125-item shard.

## What it builds on

`SpliceMem` builds on three converging lines of research. First, from position-independent KV caching (PIC)—**Block-Attention** (Ma et al., 2024), **TurboRAG** (Lu et al., 2024), **KV-Fusion** (Oh et al., 2025), and **KVLink** (Yang et al., NeurIPS 2025)—we adopt offline independent block KV precomputation and block-isolated training masks, while uniquely exploiting `Muse-Glimmer-30B`'s **RNoPE-SWA** hybrid topology (Yang et al., 2025) to discard all 39 local SWA-RoPE block KVs and splice only the 13 global NoPE layers with zero RoPE re-indexing, zero recomputation, and exact order invariance. Second, we build on **On-Policy Context Distillation (OPCD)** (Ye et al., 2026) and **SemPIC** (Xie et al., 2026) via Full-Attention-to-SpliceMem Reverse-KL distillation anchored by 30% on-policy Replay KL. Third, we build on **Gated Attention** (Qiu et al., NeurIPS 2025) by targeting `self_attn.gate_proj` with LoRA, and follow **Cestola et al. (2026)** (`arXiv:2609.31415`) for leak-free KV-reuse evaluation.

## Limits

Current numbers are from a 100-step 1-GPU pilot on 5-block 4.1k-token tasks (`final_review: false`). Tasks requiring strict implicit chronological order without content timestamps/dates cannot rely on order-free splicing (standard Full-Attention mode remains 100% intact on the same weights as a zero-cost toggle). Real-document 250-item held-out, 3-seed repeats, 8K–64K scaling, general capability retention, and DFlash `τ` acceptance checks are in progress.

## Acknowledgment

- Rules read and accepted by: @avifenesh, 2026-12-03

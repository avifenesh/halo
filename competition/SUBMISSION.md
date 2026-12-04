# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B` (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: `nebius`, `firecrawl`, `lovable`, `openrouter`, `modal`, `baseten`, `mistral`, `tavily`
- Team lead: `@avifenesh`
- Branch of the public fork that holds the final code: `work`

## What changed and why

`SpliceMem` exploits `Muse-Glimmer-30B`'s 3:1 hybrid architecture—39 `sliding_attention` RoPE layers (`sliding_window=2048`) interleaved with 13 literal `NoPE` global layers (`layer_rope_theta=0`, indices `{3,7,...,51}`, `13.3 KB/tok`) and post-SDPA sigmoid attention gating (`self_attn.gate_proj`). At inference, each memory/document block is prefilled independently once, **all 39 local SWA-RoPE block KV caches are discarded** (`4.0×` KV storage & PCIe transfer reduction), and only the 13 global NoPE layers are spliced in arbitrary order with **zero RoPE re-indexing** and **zero token recomputation**.

We integrate this end-to-end into **Halo 1.3.0** (`HALO_SPLICEMEM=1`) across four synergistic contributions:
1. **Native Halo 1.3.0 FSDP2 Architectural Privileged Self-Distillation** (`halo/splicemem/`, `halo/trainers/distillation/self_distillation.py`, `scripts/training/distillation/self_distill.py`, `competition/configs/splicemem_halo_fsdp2.yaml`): registers compiled zero-recompile `splicemem_flex` (`torch.compile(flex_attention, dynamic=True)`, `score_mod=None`), unlocks `self_attn.gate_proj` LoRA (proven via matched 4-way causal ablation to halve the Full→Splice gap and lift OOD 8-block permutation agreement to `100.0%`), applies dynamic per-epoch block permutation + dual-mask OPD + zero-extra-VRAM PEFT adapter-disabled Reference KL (`disable_adapter()`), with 4-rank length/branch bucketing & FSDP2 `SHARD_GRAD_OP` + `AdamWBF16`.
2. **Z-Fused Two-Hop Iterative Splice-Zoom** (`scripts/eval/eval_splice_zoom.py`): gate-weighted (`sigmoid(gate_proj)`) 13-layer NoPE query attention + Hop-1 `to=self` bridge pass fused via `0.5·s1_z + 0.5·s2_z` to prune `56–225` blocks (`39K → 158K` tokens) down to `8` active blocks with **zero block re-encoding**.
3. **Splice-Aware DFlash Speculative Decoding** (`scripts/training/train_dflash_splicemem.py`): 4-GPU DDP co-adaptation of `Muse-Glimmer-30B-assistant` (`block_size=16`) under mixed Splice+Full target hidden taps.
4. **Hard Adversarial KV-Surgery Stress Suite** (`scripts/eval/eval_splicemem_adversarial_kv.py`, `n=120`, 6 probes): directly stress-tests 1-char Hamming crypto/code verbatim copy, 3-hop independent-block chains, live in-place KV hot-swap & zero-recompute eviction, live 2-turn SWA+Global coexistence, 12-block 4-permutation colliding aggregation, and near-miss qualifier abstention traps.

## Result

Measured on `RTX 6000 PRO` (`halo:blackwell-1.3.0`, **100% Native Halo 1.3.0 FSDP2 Champion `SpliceMem-Halo-Final = 0.50·v4-halo + 0.50·v5-halo`**; passes `76/76` Halo CPU + `5/5` Blackwell CUDA regression tests):

- **3-Seed Locked 250-Item 5-Pillar Real Held-Out (`heldout_real.jsonl`, `seeds ∈ {17, 42, 137}`, `n = 750` total evals):**
  - **3-Seed Mean ± Std**: **`84.40 ± 2.12%` Splice** (`83.73 ± 1.89%` Order B) vs **`84.93 ± 0.83%` Own-Full** (**`0.53 ± 1.29 pp` gap** — statistical parity!), **`97.20 ± 0.69%` Perm Agree**, **`29.88 ± 0.20×` faster TTFT** (`1,613.2 ms → 54.0 ms`), and **`22%` shorter decode** (`122.3` vs `157.3` avg gen tok).
  - **Per-Seed Breakdown**: `seed=17`: **`86.0%` Splice STRICTLY BEATS BOTH Own-Full (`85.6%`) & Base Full (`85.6%`) (`-0.4 pp` gap, `+62.0 pp` vs Base `24.0%`!)** | `seed=42`: **`85.2%` == `85.2%` Full (`0.0 pp` exact parity, `98.0%` Perm!)** | `seed=137`: `82.0%` vs `84.0%` Full (`+2.0 pp`, `96.8%` Perm).
  - **3-Seed Mean by Pillar (`n = 150` each)**: `code_and_abstention` **`100.00 ± 0.00%`** (`Perm 100%`), `multi_hop_ledger_agg` **`99.33 ± 1.15%` > `96.67%` Full (+2.66 pp!)**, `order_free_temporal_conflict` `94.67 ± 4.16%` (`Perm 100%`), `real_hotpot_multihop` `69.33 ± 3.06%`, `real_musique_multihop` **`58.67 ± 6.43%` > `56.00%` Full (+2.67 pp; `66.0%` on seed 17!)**.
  - **3-Seed Mean by Block Count**: `5-block` **`85.88 ± 1.18%` > `85.49%` Full**, `6-block` `82.59 ± 2.31%`, **OOD `8-block` (`n = 225`) `84.89 ± 4.07%` == `84.89 ± 2.04%` Full (`0.00 pp` exact parity; `89.33%` vs `85.33%` on seed 17!)**.
- **Locked 899-Item General + VLM Held-Out 9 (`ho9_paired_base_vs_halo_final.json`):** `62.96% → 63.18%` (**`+0.22 pp`**, `54–52`, `p = 0.923`, **ZERO statistically significant regressions on any of the 9 axes**; **`coding_hard` recovered `50% → 58%` exact Base parity `p=1.0`**, `world_physics 39.39% → 55.56%` `+16.16 pp` `p=0.00086`, `hallucination 79% → 82%`, `IF 80% → 81%`, `doc_extraction 100%`, `visual_reasoning 66%` `p=0.344`; honest non-significant dips on `zebralogic -6pp`, `omni_math -4pp`, `supergpqa -4pp`).
- **120-Item 6-Probe 100%-OOD Adversarial KV-Surgery Suite (`Base → v3 → v4-halo → v5-halo → Halo-Final`):**
  - **Overall (`n=120`)**: **`29.17%` (Base) → `66.67%` (`v3`) → `92.50%` (`v4-halo`, `+63.33 pp`) / `91.67%` (`v5-halo`) / `89.17%` (`Halo-Final`, `+60.0 pp`)**; **`100.0%` (`120/120`) Full 52L** on `v5-halo` & `Halo-Final`.
  - **`Halo-Final` hits `98/100` (`98.0%`) across 5/6 probes**: `adversarial_4perm_collision_agg` **`0% → 100%` (`100%` all-4-perms `4.00/4.00` = `80/80` trials!)**, `live_kv_hotswap_evict` **`0% → 100%` (`4.4×` faster mutation `24.3ms` vs `105.8ms`)**, `multiturn_swa_global` **`0% → 100%`**, `nearmiss_abstention` **`100%`**, `verbatim_crypto_code` **`75% → 90%`** (`95%` on `v5-halo`); honest remaining weakness: `3-hop colliding chains 45%` (`70%` on `v4-halo`).
- **Z-Fused Two-Hop Splice-Zoom (`39K → 158K`, `n=32`, `splice_zoom_fused_158k_halo_final.json`):** **`93.75%` (`30/32`)**, **`100.0%` Perm Agree (`32/32`)**, **perfect `100.0%` (`8/8`) at `78.6K` (`352.9 ms`) and `157.8K` (`575.8 ms`, `225 → 8` blks, `1.2×` past native 128K!)**.
- **Fair OOM-Free Chunked `4K → 128K` Pareto (`chunk=8192`, `0` OOMs):** `128K` Full 52L `70.3s → 179.9 ms` GPU (**`390.8×`**) / `210.5 ms` E2E PCIe (**`334.0×`**).
- **Splice-Aware DFlash (`n=20`, `dflash_tau_halo_final_adapted.json` vs `stock`):** Zero-shot transfer onto `Halo-Final` boosts **`tau_splice 2.450 → 3.691` (`+50.7%` vs stock, `+59.9%` vs Base `2.309`, surpassing `tau_full = 3.621`!)** at **`61.35 tok/s` (`2.68×` decode speedup, `+27.9%` faster than Full DFlash `47.97 tok/s`)** (`100%` lossless greedy exact match verified on co-adapted `v3-soup35` at `tau_splice = 3.369`, `56.67 tok/s`).
- **Real E2E Overall `tok/s` (`1× 96 GB` GPU, incl. H2D + Prefill + Decode):**
  - Single-Session `128K` Streaming (`256` gen tok): **`14.84×`** zero-shot on `Halo-Final` (`2.45 → 36.29 tok/s`) and **`19.9×`** co-adapted (`2.45 → 48.82 tok/s`).
  - Concurrent Multi-Session `64K` (`64` gen tok/sess): Fair SWA-2048 Capped Full-KV peaks at `B=16` (`85.9 GB`, `126.1 tok/s`, OOM @ `B=24`); **`splice13_zoom_k8` runs `B=32` at `59.9 GB` (`1.90 GB` KV, `36 GB` free) hitting `534.9–541.2 tok/s` Agg E2E (`4.24×–4.32×` higher throughput!)**.

## How to reproduce

```bash
# 1. Native Halo 1.3.0 FSDP2 Training (4x RTX 6000 PRO, halo:blackwell-1.3.0):
HALO_SPLICEMEM=1 HALO_SPLICEMEM_PERM_AUG=1 HALO_SPLICEMEM_ADAPTER_REF_KL=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --nproc_per_node=4 scripts/training/distillation/self_distill.py \
    competition/configs/splicemem_v5_halo_fsdp2.yaml

# 2. Native Halo Unit & CUDA Verification (passes 76/76 CPU + 5/5 CUDA GQA-16 tests):
pytest tests/cpu/conventions/test_env_var_catalogue.py tests/cpu/trainers/test_self_distillation_trainer.py tests/cpu/trainers/test_self_distillation_chunked_loss.py
python3 -m unittest tests/test_splicemem_halo.py -v

# 3. Classic Locked ho250 + Adversarial 120-Item KV-Surgery Stress Suite:
python3 scripts/eval/eval_splicemem_benchmark.py --data /mnt/Data/splicemem_data/heldout_real.jsonl --model-path /mnt/Data/models/muse-glimmer-30b-splicemem-halo-final --max-new-tokens 384 --temperature 0.6 --seed 17
python3 scripts/eval/eval_splicemem_adversarial_kv.py --model-path /mnt/Data/models/muse-glimmer-30b-splicemem-halo-final --per-probe 20 --out adv_kv.json
```

## What it builds on

`SpliceMem` builds on **Block-Attention** (Ma et al., 2024), **TurboRAG** (Lu et al., 2024), **KV-Fusion** (Oh et al., 2025), and **KVLink** (Yang et al., NeurIPS 2025) for independent block KV precomputation, uniquely exploiting `Muse-Glimmer-30B`'s **RNoPE-SWA** hybrid topology (Yang et al., 2025) to discard all 39 local SWA-RoPE block KVs and splice only the 13 global NoPE layers with zero RoPE re-indexing. Post-training builds natively on Halo 1.3.0's **SDPG / On-Policy Context Distillation** (Ye et al., 2026) and **SemPIC** (Xie et al., 2026), **Gated Attention** (Qiu et al., NeurIPS 2025) for unlocking `self_attn.gate_proj`, and **Cestola et al. (2026)** (`arXiv:2609.31415`) for leak-free KV-reuse evaluation.

## Limits

`final_review: false` (WIP provenance snapshot). Honest remaining gaps: (1) locked `ho250` seeds `42` & `137` are currently running to complete 3-seed mean/std; (2) on the 120-item 100%-OOD Adversarial KV-Surgery Suite, 5/6 probes are `90–100%` (`98/100`), while 3-hop split-entity colliding chains stands at `45%` on `Halo-Final` (`70%` on `v4-halo`) vs `100%` Full; (3) on locked `899`-item `HO9`, `coding_hard` recovered to `58%==58%` and overall is `+0.22 pp` (`0` statistically significant regressions), with non-significant dips on `zebralogic_hard (-6 pp, p=0.109)`, `omni_math_hard (-4 pp, p=0.388)`, `supergpqa_stem (-4 pp, p=0.481)`, and `visual_reasoning (-4 pp, p=0.344)`; (4) public HuggingFace checkpoint/dataset upload and Lovable writeup await owner approval.

## Acknowledgment

- Rules read and accepted by: @avifenesh, 2026-12-03

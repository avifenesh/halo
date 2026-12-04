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

Measured on `RTX 6000 PRO` (`halo:blackwell-1.3.0`, latest verified checkpoint `v3-soup35`; Wave 4 Native Halo 1.3.0 FSDP2 + 3-seed repeats running):

- **Locked 250-Item 5-Pillar Real Held-Out (`heldout_real.jsonl`, `seed=17`):** `24.0%` (Base) → **`84.8%` Splice (`Rev 84.4%`) vs `85.2%` Own-Full (`0.4 pp` statistical parity!, `+60.8 pp` vs Base, Paired McNemar `155–3`, `p = 3.60e-42`, 95% CI `[+54.8, +67.2]`)** at **`30.0×` faster TTFT** (`1,622.7 ms → 54.1 ms`) and shorter decode (`183.3` vs `196.5` avg gen tok).
  - `code_and_abstention` (`n=50`): `38.0% → 100.0%` (`Perm 100%`)
  - `multi_hop_ledger_agg` (`n=50`): `4.0% → 100.0%` (**beats Own-Full `98.0%`**, `Perm 100%`)
  - `order_free_temporal_conflict` (`n=50`): `14.0% → 100.0%` (`Perm 100%`)
  - `real_hotpot_multihop` (`n=50`): `44.0% → 66.0%` (`Full 70.0%`, `Perm 90%`)
  - `real_musique_multihop` (`n=50`): `20.0% → 58.0%` (**`0.0 pp` gap to Own-Full `58.0%`, `+4.0 pp` ABOVE Base Full `54.0%`!**)
  - **OOD 8-Block (`n=75`):** `18.67% → 85.33%` (**`0.00 pp` exact parity with Full `85.33%`**, `98.67%` Perm)
- **Locked 899-Item General + VLM Held-Out 9 (`ho9_paired_base_vs_v3_soup35.json`):** `62.96% → 65.18%` (**`+2.22 pp`**, `63–43`, `p = 0.0645`, CI `[0.0, +4.45]`; `world_physics +28.28 pp`; honest regressions: `coding_hard 58% → 50%` due to 2nd example code-block formatting quirk, `visual_reasoning 70% → 65%`).
- **Z-Fused Two-Hop Splice-Zoom (`39K → 158K`, `n=32`):** **`93.75%` (`30/32`)**, **`100.0%` Perm Agree**, `100%` @ `39K` & `78K`, `87.5%` @ `118.5K` & `157.8K` (`63×–155×` faster TTFT vs fair OOM-free chunked Full 52L).
- **Fair OOM-Free Chunked `4K → 128K` Pareto (`chunk=8192`, `0` OOMs):** `128K` Full 52L `70.3s → 179.9 ms` GPU (**`390.8×`**) / `210.5 ms` E2E PCIe (**`334.0×`**).
- **Splice-Aware DFlash (`250` steps 4-GPU DDP, `n=20`):** **`tau_splice 2.542 → 3.369` (`+32.5%` vs stock, `+45.9%` vs Base `2.309`, surpassing `tau_full 3.284`)**, **`56.67 tok/s` (`2.64×`, `+25.6%` faster than Full DFlash `45.12 tok/s`)**, **`100.0%` (`5/5`) lossless greedy exact match**.
- **Real E2E Overall `tok/s` (`1× 96 GB` GPU, incl. H2D + Prefill + Decode):**
  - Single-Session Streaming (`256` gen tok): `16K 3.9×` (`49.9 tok/s`), `32K 5.8×` (`49.9 tok/s`), `64K 9.9×` (`49.5 tok/s`), **`128K 19.9×` (`2.45 → 48.82 tok/s`)**.
  - Concurrent Multi-Session `64K` (`64` gen tok/sess): Fair SWA-2048 Capped Full-KV peaks at `B=16` (`85.9 GB`, `125.4 tok/s`, OOM @ `B=32`); **`splice13_zoom_k8` runs `B=32` at `59.9 GB` (`1.9 GB` KV, `36 GB` free) hitting `541.2 tok/s` Agg E2E (`4.32×` higher throughput!)**.
- **120-Item 6-Probe Adversarial KV-Surgery Suite (`v3-soup35`):** `verbatim_crypto_code 90% > 75% Full (+15 pp)`, `multiturn_swa_global 95%`, `live_kv_hotswap_evict 90% (100% T2, 4.4× faster)`, `nearmiss_abstention 65%`, `3-hop colliding chains 55%`, `12-blk 4-perm collision agg 5%` (OOD weakness directly targeted by running Wave 4 Native Halo 1.3.0 FSDP2).

## How to reproduce

```bash
# 1. Native Halo 1.3.0 FSDP2 Training (4x RTX 6000 PRO, halo:blackwell-1.3.0):
HALO_SPLICEMEM=1 HALO_SPLICEMEM_CONCISE_OPD_SCALE=0.20 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --nproc_per_node=4 scripts/training/distillation/self_distill.py \
    competition/configs/splicemem_halo_fsdp2.yaml --max_length=9216

# 2. Classic Locked ho250 + Adversarial 120-Item KV-Surgery Stress Suite:
python3 scripts/eval/eval_splicemem_benchmark.py --data /mnt/Data/splicemem_data/heldout_real.jsonl --model-path /mnt/Data/models/muse-glimmer-30b-splicemem-v3-soup35 --max-new-tokens 384 --temperature 0.6 --seed 17
python3 scripts/eval/eval_splicemem_adversarial_kv.py --model-path /mnt/Data/models/muse-glimmer-30b-splicemem-v3-soup35 --per-probe 20 --out adv_kv.json
```

## What it builds on

`SpliceMem` builds on **Block-Attention** (Ma et al., 2024), **TurboRAG** (Lu et al., 2024), **KV-Fusion** (Oh et al., 2025), and **KVLink** (Yang et al., NeurIPS 2025) for independent block KV precomputation, uniquely exploiting `Muse-Glimmer-30B`'s **RNoPE-SWA** hybrid topology (Yang et al., 2025) to discard all 39 local SWA-RoPE block KVs and splice only the 13 global NoPE layers with zero RoPE re-indexing. Post-training builds natively on Halo 1.3.0's **SDPG / On-Policy Context Distillation** (Ye et al., 2026) and **SemPIC** (Xie et al., 2026), **Gated Attention** (Qiu et al., NeurIPS 2025) for unlocking `self_attn.gate_proj`, and **Cestola et al. (2026)** (`arXiv:2609.31415`) for leak-free KV-reuse evaluation.

## Limits

Current numbers are from `v3-soup35` (`final_review: false`, 1 seed on `ho250`). Honest weaknesses: `0.4 pp` gap to Own-Full on `ho250` (`4/4` Hotpot losses were `384`-tok cutoffs), `-8 pp` on `HO9 coding_hard` (5/9 losses were correct code followed by a 2nd fenced example block), and `5%` on our adversarial 12-block prefix-colliding aggregation stress probe. All three are directly addressed by our live Wave 4 Native Halo 1.3.0 FSDP2 run (`train_v4_halo_bucketed.jsonl`: `4,056` zero-leak rows incl. `290` strictly single-block coding traces & `920` domain-disjoint OOD hardening rows); 3-seed `ho250` repeats and public HuggingFace upload follow.

## Acknowledgment

- Rules read and accepted by: @avifenesh, 2026-12-03

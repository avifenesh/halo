# Halo Competition Experiment Journal — `#3 SpliceMem` (`ft-meta`)

**Track:** `ft-meta` | **Model:** `meta-models/Muse-Glimmer-30B` (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) | **Lead:** `@avifenesh` | **Hard Cutoff:** Dec 10, 2026 22:59 UTC

> Every experiment records exact commit SHA, seed, dataset hash/count, primary metric, regression checks, and go/no-go decision.

---

## Entry 01 — Locked 9-Subject General + VLM Baselines (2026-12-02 / 12-03)
- **Setup:** `meta-models/Muse-Glimmer-30B` (`effort=medium`, `temp=0.6`, `seed=17`, `halo:vllm-0.32.0`).
- **Results:**
  - `base_dev9_seed17` (`n=180`, 20/subject): **`62.78%`** (`113/180`, avg `1227.8` tok).
  - `base_heldout9_seed17` (`n=899`, locked general held-out): **`62.96%`** (`566/899` — matches Dev9 within `0.18 pp`!).
  - Non-saturated headroom confirmed: `omni_math_hard 14%`, `world_physics 39.4%`, `coding_hard 58%`, `supergpqa_stem 63%`, `zebralogic_hard 63%`, `visual_reasoning 70%`, `hallucination_abstention 79%`, `instruction_following 80%`, `doc_extraction 100%`.
- **Decision:** **LOCKED** as mandatory zero-regression baseline (`Dev9` for fast iteration, `HeldOut9` for final release).

---

## Entry 02 — Kill Test #2: `Glimmer-Fovea-Shield` (2026-12-03)
- **Setup:** 32 real 4K/QHD `ScreenSpot-Pro` items + 16 absent-target refusal probes on `wrx` GPU 1 (`halo-hq` commit `03165b5`, `kill_tests/fovea_kill_test_results.json`).
- **Results:**
  - `arm1_direct_acc = 34.38%` (Blender `87.5%`), `arm2_active_crop = 6.25%`, `arm2b_oracle_crop = 9.38%` (`-25.0 pp` degradation on 2-image crop prompts).
  - **`arm3_refusal_acc = 100.0%` (`16/16`)** — directly refutes the "5.6% refusal collapse" premise.
- **Decision:** **REFUTED & PARKED.** Saved days by failing fast.

---

## Entry 03 — Kill Test #3: `SpliceMem` Clean 48-Task Baseline & Gates A–D (2026-12-03)
- **Setup:** 48 5-block (`~4,130` tok) tasks across 4 families (`single_hop`, `two_hop_join`, `three_hop_agg`, `timestamp_conflict`), `temp=0.6, top_p=0.95, top_k=64, seed=17`, `halo:blackwell-1.3.0` (`artifacts/splicemem/baseline_48.json`).
- **Engineering Fixes Caught:**
  1. Added `<|eot|>` (`200008`) stop token (excluding `<|eom|>` so `to=self` → `to=user` transitions stay intact).
  2. Fixed PyTorch `DynamicSlidingWindowLayer` `Full` position-ID cap (`cache.layers[0]` caps at `2047`; reading global layer `3` restored `Full` from `40% → 100.0%`).
- **Results:**
  - **Gate A (Mask == True KV Splice):** `max |Δlogit| = 0.375` across 202,048 vocab (~2 BF16 ULPs).
  - **Gate B (3-Order Permutation Invariance):** `max |Δlogit| = 0.250` (~1–2 BF16 ULPs).
  - **Gate C (Base Full vs Splice Gap):** `Full = 100.0% (48/48)` vs **`Splice = 35.42% (17/48)`** (`single_hop 50%`, `two_hop_join 91.7%`, `three_hop_agg 0.0%`, `timestamp_conflict 0.0%`), `perm_agree = 81.25%`.
  - **Gate D (TTFT Speedup):** `1,267.4 ms → 53.1 ms` (**`23.87×` faster**), **75% KV reduction** (`13/52` NoPE layers = `13.3 KB/tok`).
- **Decision:** **STRONG GO — LOCKED AS PRIMARY `ft-meta` DIRECTION.**

---

## Entry 04 — 5-Pillar Non-Toy Dataset & Cleaned Replay Pipeline (2026-12-03)
- **Datasets Built & Validated (`validate_datasets.py`: 0 failures):**
  - `train_raw.jsonl` (`1,597`), `dev_fast.jsonl` (`80`, 16/pillar), `heldout_real.jsonl` (`250`, 50/pillar incl. `75` OOD 8-block items) across `real_hotpot_multihop`, `real_musique_multihop`, `multi_hop_ledger_agg`, `order_free_temporal_conflict`, `code_and_abstention`.
  - **Full-Attention Teachers (`train_verified_teachers.jsonl`):** `1,433 / 1,597` (`89.7%` verified yield, `bad = 0`).
  - **Cleaned On-Policy Replay (`replay_onpolicy.jsonl`):** Replaced dirty raw `ultrachat_200k` (`13.6%` spam/mojibake caught by audit) with Apache-2.0 `HuggingFaceTB/smol-smoltalk` + strict `tulu3_sft` + paragraph-safe `long_causal_reading` + unique `structured_safety_anchor` → **`1,135` pristine on-policy traces** (`0` overlap vs 1,695 eval hashes).
  - **Balanced Mix (`train_balanced_mix.jsonl`):** `2,047` rows (`70%` SpliceMem / `15%` general replay / `15%` 9-subject Sparks traces).

---

## Entry 05 — `pilot_100` (100-Step 1-GPU LoRA) Breakthrough & Locked 250-Item Held-Out (2026-12-03)
- **Commits:** Trainer `bb3ef814`, Merger+Eval `d4f1291f`, Provenance `1cc1a6f4`, Held-Out Artifacts `5c4fcd04`, Docs `158e580d` (`origin/work`).
- **Config:** `r=64, alpha=128` (`419.17M` params = `1.39%`, **`self_attn.gate_proj = 35.78M`**, `vision_trainable = 0`), `max_steps=100`, `grad_accum=4` (400 samples ≈ 20% of 1 epoch), `lr=5e-5`, `opd_beta=1.0`, `ref_kl_coef=0.2`, `seed=2026`, peak VRAM `68.3–80.7 GiB` on 1× RTX PRO 6000.
- **Training Telemetry:** `opd` Reverse-KL dropped **`19.9×` (`1.2789 → 0.0644`)**, `token_acc = 93.4–95.4%`, `gate_proj` LoRA-B norm `0.0184 → 1.1868`.
- **48-Task Pilot Eval (`artifacts/splicemem/pilot_100_eval48.json`):**
  - Splice: **`35.42% → 100.0%` (`+64.58 pp`)**, Full: **`100.0%`**, Perm Agree: **`100.0%`**, TTFT: **`23.33×`** (`1,191.6ms → 51.1ms`).
- **Locked 250-Item 5-Pillar Real Held-Out (`artifacts/splicemem/splicemem_ho250_compare.json`):**
  - Overall Splice: **`24.0% → 80.0%` (`+56.0 pp`, 95% CI `[+49.6, +62.4]`, McNemar `143/3`, `p = 1.16e-38`)**
  - Overall Full Retained: **`85.6% → 88.0%` (`+2.4 pp`, zero regression!)**
  - Perm Agree: **`74.8% → 95.2%`** | TTFT: **`1,629.1ms → 54.3ms` (`30.03×`)**
  - Pillars: `code_and_abstention 38%→100%`, `ledger_agg 4%→90%`, `temporal_conflict 14%→84%`, `real_hotpot 44%→72%`, `real_musique 20%→54%` (Full `54%→64%`).
  - **OOD 8-Block (`n=75`, unseen in training):** **`18.67% → 76.00%` (`+57.33 pp`, `44/1`, `p = 2.61e-12`, `96.0%` Perm Agree)**.
- **General & VLM Retention (`artifacts/splicemem/pilot100_dev9_seed17_scorecard.json`, `n=180`):**
  - **`62.22%` (`112/180`) vs Base `62.78%` (`113/180`)** (`Δ = -0.56 pp`, McNemar `9/10`, **`p = 1.0`**, VLM `visual_reasoning 85.0%`, `doc_extraction 100.0%`).
- **Diagnosis of Remaining `8.0 pp` Gap:** Concentrated in `temporal_conflict` (`84%`), `ledger_agg` (`90%`), `real_musique` (`54%`), and unseen `8_blocks` (`76%`).

---

## Entry 06 — Prior-Art Validation Audit (2026-12-03)
- **File:** `docs/SPLICEMEM_PRIOR_ART.md` (citations through Dec 2026: Block-Attention, TurboRAG, KV-Fusion, KVLink, RNoPE-SWA, Gated Attention, OPCD, HYPIC, SemPIC, Cestola et al., Enouen & Galhotra).
- **Verdict:** **UNMATCHED NOVELTY** — zero-RoPE, zero-recompute, SWA-dropped 13-NoPE-layer splicing (`75%` KV reduction) + Gate-A dual-mask OPD + `self_attn.gate_proj` LoRA + Replay KL is unrepresented in published literature through Dec 2026.

---

## Entry 07 — Wave 1: 4-Way Matched Causal Ablation & Expanded 6–10 Block Curriculum (2026-12-03, ACTIVE)
- **Commit:** `9d0bcf8c` (`origin/work`).
- **4-Way Matched Causal Ablation (`wrx` GPUs 0–3 in parallel, `max_steps=120`, `grad_accum=4`, `lr=5e-5`, `seed=2026`, `train_balanced_mix.jsonl`):**
  - GPU 0 (`abl_block_sft`): `--opd-beta 0.0 --ref-kl-coef 0.0 --no-gate-proj --no-perm-aug` (Baseline Block-Attention SFT).
  - GPU 1 (`abl_no_opd`): `--opd-beta 0.0 --ref-kl-coef 0.2` (isolates Full→Splice OPD).
  - GPU 2 (`abl_no_gate`): `--opd-beta 1.0 --ref-kl-coef 0.2 --no-gate-proj` (isolates `self_attn.gate_proj` LoRA vs Halo default regex).
  - GPU 3 (`abl_full`): `--opd-beta 1.0 --ref-kl-coef 0.2` (Full SpliceMem recipe).
- **Expanded v2 Hard Curriculum (`train_v2_extra_raw.jsonl`, BUILT):** `900` strictly disjoint items (`300` MuSiQue, `200` HotpotQA, `200` temporal conflict, `200` ledger agg; `423` 8-block + `385` 10-block + `92` 6-block; avg `5,328` tok; `0` overlaps vs 3,495 v1 hashes, `0` short, `0` missing gold).
- **Next Gate:** Evaluate all 4 adapters on `dev_fast.jsonl` (`n=80`) + run `bench_splicemem_pareto.py` (13L vs 52L across `4K–32K`). Advance to Wave 2 (`SpliceMem-v2` 4-GPU DDP scale-up) ONLY if `abl_full` passes strict zero-regression gate!

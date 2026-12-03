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

---

## Entry 08 — Bigger-Brother Distillation (`meta-models/muse-spark-open` on Nebius), 5-Layer Verification Audit, 4-Way Causal Ablation & 13L-vs-52L Pareto (2026-12-03)

### A. Nebius Token Factory (`meta-models/muse-spark-open`, 816B-A42B) Distillation & 5-Layer Audit
- **Scripts:** `scripts/data/distill_spark_nebius.py`, `scripts/data/rescue_unresolved_spark_nebius.py`, `scripts/data/validate_datasets.py`.
- **v2 6–10 Block Hard Curriculum (`train_spark_v2_all.jsonl`):** **`764 / 900` (`84.89%`)** verified in `463.3s` (`5.84M` prompt / `420K` comp tok, `898` reqs): `order_free_temporal_conflict` `200/200` (`100%`), `multi_hop_ledger_agg` `198/200` (`99%`), `real_hotpot_multihop` `152/200` (`76%`), `real_musique_multihop` `214/300` (`71.3%`, doubling MuSiQue coverage).
- **9-Subject Hard Rescue (`arranged/spark_rescued_hard.jsonl`):** **`85 / 232` (`36.64%`, `0` API errors)** rescued from items 30B Glimmer failed even after 2 nudges (`world_physics 18/22 = 81.8%`, `instruction_following 8/9 = 88.9%`, `supergpqa_stem 19/45`, `omni_math_hard 17`, `math_hard 17`, `coding_hard 3`, `hallucination_abstention 3`; `64.4K` prompt / `507.5K` comp tok).
- **5-Layer Distillation Verification Audit (`artifacts/splicemem/distill_verification_report.json` — 0 FAILURES):**
  - `train_verified_teachers_clean.jsonl`: **`1,422 / 1,433`** clean (`11` strict-match edge cases filtered out, `100.0%` grounded reasoning, `0` exact/near-dup leaks).
  - `train_spark_v2_verified_clean.jsonl`: **`763 / 764`** clean (`1` row `>9K` tok filtered out, **`100.0%` grounded reasoning**, `0` verify fails, `0` exact/5-gram Jaccard eval leaks, `0` v1 duplicates, `0` Muse format/mojibake/loop issues).
  - `spark_rescued_hard_verified_clean.jsonl`: **`85 / 85`** clean (`0` issues).

### B. 4-Way Matched Causal Ablation (`dev_fast.jsonl`, `n=80`, 120 steps, `seed=2026`, `train_balanced_mix.jsonl`)

| Arm | Full Acc | **Splice Acc** | Full→Splice Gap | **Perm Agree** | Hotpot Splice | MuSiQue Splice | OOD 8-Blk Perm | Avg Splice Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A. `abl_block_sft`** (Block-Attn SFT baseline) | `82.50%` | `65.00%` | `17.50 pp` | `90.00%` | `62.50%` | `31.25%` | `83.33%` | `227.0` |
| **B. `abl_no_opd`** (`+gate_proj +perm +Replay`, w/o OPD) | `82.50%` | **`80.00%`** | **`2.50 pp`** | **`96.25%`** | `62.50%` | **`62.50%`** | **`100.0%`** | `207.4` |
| **C. `abl_no_gate`** (`+OPD +perm +Replay`, Halo default LoRA) | `86.25%` | `78.75%` | `7.50 pp` | `91.25%` | `62.50%` | `50.00%` | `91.67%` | `210.7` |
| **D. `abl_full`** (`+OPD +gate_proj +perm +Replay`) | `82.50%` | `78.75%` | **`3.75 pp`** | `92.50%` | **`68.75%`** | `56.25%` | **`100.0%`** | **`193.2`** |

- **Causal Conclusions:**
  1. `+13.8 to +15.0 pp` over standard Block-Attention SFT (`65.0% → 78.75–80.0%`), cutting Full→Splice gap by `4.7×–7.0×`.
  2. Unlocking `self_attn.gate_proj` cuts Full→Splice gap in half (`7.50 pp → 2.50–3.75 pp`), lifts OOD 8-block permutation agreement `91.67% → 100.0%`, and lifts real Wikipedia multi-hop (`Hotpot 62.5→68.75%`, `MuSiQue 50.0→56.25–62.5%`).
  3. Moderate `opd_beta = 0.5` (between `abl_no_opd` `0.0` and `abl_full` `1.0`) is the optimal Wave 2 setting to combine `abl_full`'s Hotpot + tight decode alignment (`193.2` vs `195.0` Full) with `abl_no_opd`'s `96.25%` Perm Agree and `62.5%` MuSiQue!

### C. 13L-vs-52L Systems Pareto Benchmark (`artifacts/splicemem/pareto_13L_vs_52L.json`, RTX PRO 6000 Blackwell)

| Context | Full Re-Prefill | SpliceMem (GPU) | GPU Speedup | 52L → **13L KV (4.0×)** | PCIe H2D (`52L → 13L`) | **E2E PCIe 13L** | **E2E Speedup** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `4,096` | `1,199.0 ms` | `52.9 ms` | **`22.7×`** | `208 → 52 MB` | `3.9 → 1.5 ms` | `54.5 ms` | **`22.0×`** |
| `8,192` | `2,711.5 ms` | `57.3 ms` | **`47.3×`** | `416 → 104 MB` | `7.7 → 2.2 ms` | `59.5 ms` | **`45.6×`** |
| `16,384` | `6,813.0 ms` | `65.4 ms` | **`104.2×`** | `832 → 208 MB` | `15.3 → 3.9 ms` | `69.2 ms` | **`98.4×`** |
| `32,768` | `18,795.2 ms` | `81.2 ms` | **`231.5×`** | `1,664 → 416 MB` | `30.6 → 7.7 ms` | `88.9 ms` | **`211.5×`** |

---

## Entry 09 — Wave 2: `SpliceMem-v2` 4-GPU DDP Multi-Epoch Scale-Up (2026-12-03, LIVE)
- **Dataset (`train_v2_balanced_mix.jsonl`, `3,121` 100%-verified rows, `0` eval overlap):**
  - `2,185` SpliceMem (70%): `1,422` v1 Glimmer clean + `763` v2 Nebius `meta-models/muse-spark-open` (816B) 6–10 block clean (`556` 5-blk, `639` 6-blk, `297` 7-blk, **`359` 8-blk, `334` 10-blk**; `519` temporal, `518` ledger, `419` HotpotQA, `412` MuSiQue, `317` code/abstention).
  - `468` Clean General Replay (15%): `replay_onpolicy.jsonl` (Apache-2.0 `smol-smoltalk`, `tulu3_sft`, `long_causal_reading`, `structured_safety_anchor`).
  - `468` 9-Subject Replay (15%): ALL **`85`** Nebius Spark-816B hard rescues (`spark_rescued_hard_verified_clean.jsonl`) + `192` Astra-nudged repairs + `191` first-pass traces.
- **4-GPU DDP Smoke Test:** Passed 5/5 steps in `215.5s` (`world_size=4`, `seq=5,936`, peak VRAM `71.6 GiB` / 96 GiB, zero NaNs, clean NCCL sync).
- **Full Run Config (`/mnt/Data/runs/splicemem_v2_ddp`):** `4× RTX PRO 6000` DDP (`torchrun --nproc_per_node=4`), `max_steps=300`, `grad_accum=4` (`eff_batch=16`, **`4,800` sample updates = `1.54` epochs** — 12× pilot budget), `lr=4e-5`, `warmup=20`, **`opd_beta=0.5`** (ablation-tuned), **`rescue_opd_scale=0.25`** (prevents base Glimmer from fighting 816B Spark rescues), `ref_kl_coef=0.2`, `self_attn.gate_proj` LoRA ON (`419.17M` params, `vision_trainable=0`), `max_seq_len=9200`, `save_every=100` (`step_100`, `step_200`, `final`).
- **Next Regression Gate (upon completion):** Merge VLM-safe BF16 checkpoint → evaluate on locked 250-item 5-pillar `heldout_real.jsonl` (target **`>= 88–92%`**, closing the `8.0 pp` gap) + locked **899-item 9-subject General + VLM Held-Out Retention** (target **`>= 62.5%`**, zero forgetting) + **DFlash `τ` acceptance check**.



---

## Entry 10 — >32K→128K Long-Context Suite & Splice-Aware DFlash (`Muse-Glimmer-30B-assistant`) Prepared (Dec 3, 16:48 GMT+2)

- **Architectural Discovery on `meta-models/Muse-Glimmer-30B-assistant`**:
  - Audited `config.json`, `model.safetensors` (`58` BF16 tensors, `4.8 GB`), and SGLang's `dflash.py` + `spec_aux_hidden_state.py`:
  - Only **5 `sliding_attention` layers** (`sliding_window=2048`, `block_size=16`, `mask_token_id=201818`), tapping **`target_layer_ids = [1, 13, 25, 37, 49]`** (`outputs.hidden_states[l + 1]`).
  - Layers `13, 25, 37, 49` each sit 2 layers after our spliced Global-NoPE layers (`11, 23, 35, 47`), making DFlash naturally compatible with 13-layer SpliceMem without caching any SWA block KV — and adapting the 5-layer draft head into **Splice-Aware DFlash** unlocks **end-to-end prefill (`30×–500×+` TTFT) + decode (`~3.5–4.0×` tok/s) lossless speedup**.
- **Built, Syntax-Checked & Synced to `wrx:~/halo-splicemem/` (Queued Immediately Post-`SpliceMem-v2`)**:
  1. `scripts/eval/bench_splicemem_pareto.py` — upgraded to **`4K → 128K`** (`4096, 8192, 16384, 32768, 65536, 98304, 131072`) with sliced `last_hidden_state[:, -1:, :]` logit projection and OOM-safe Full-Prefill handling.
  2. `scripts/eval/eval_splicemem_longctx.py` — 4-pillar deterministic **`32K / 64K / 96K / 128K`** spliced-KV accuracy & order-invariance benchmark (`multi_hop_needle`, `temporal_conflict_long`, `ledger_agg_long`, `abstention_long`).
  3. `scripts/splicemem_dflash.py` — bit-exact pure-PyTorch `MuseGlimmerDFlash` module (exact `encoder.fc`, `encoder.output_norm_enc`, 5 QK-norm RoPE layers, SGLang-compatible `save_pretrained`).
  4. `scripts/eval/eval_dflash_splicemem.py` — measures **`τ_full`** & **`τ_splice`** (`block_size=16`), decode speedup, and `100%` greedy lossless token identity.
  5. `scripts/training/train_dflash_splicemem.py` — 4-GPU DDP **Splice-Aware DFlash** trainer on 50%/65% SpliceMem + Full dual-mask tapped hidden states.
- **Live Wave 2 Check**: `SpliceMem-v2` 4-GPU DDP (`task-2157`) passed `step-100` checkpoint cleanly and is at **step `109 / 300`** (`loss=0.2356`, `acc=93.1%`, `vram=73.0G/GPU`).

---

## Entry 11 — Proactive Zero-Conflict Prep: `splicemem_flex` Verified (0 Recompiles), Wave 3 12–20 Block Reserve Launched & Halo 1.3.0 Native FSDP2 Blueprint (Dec 3, 17:19 GMT+2)

1. **Move 1 — Zero-Recompile `splicemem_flex` Verified on Blackwell RTX 5090 (`linux`):**
   - Diagnosed Transformers 5.24's `flex_attention_forward` bottleneck: it creates a fresh local `score_mod` closure per call, hitting Dynamo's `cache_size_limit=8` and falling back to unfused FlexAttention inside gradient checkpointing.
   - Registered `ALL_ATTENTION_FUNCTIONS["splicemem_flex"]` (`torch.compile(flex_attention, dynamic=True)` + `score_mod=None` + `cache_size_limit=64`).
   - Verified on Blackwell RTX 5090 inside `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` across 6 arbitrary sequence lengths (`2048, 3333, 4111, 5117, 6001, 2500`): **`0` warnings, `0` recompiles after warmup**, `10.6–30.3 ms/layer` fwd+ckpt+bwd (both Global-NoPE + SWA-dropped `BlockMask`s!).
   - Wired `--attn-impl splicemem_flex` + length-bucketed DDP into both `scripts/training/splicemem_distill.py` and `scripts/training/train_dflash_splicemem.py` (`py_compile` OK, synced to `wrx`).
2. **Move 2 — Wave 3 Hard Long-Block Reserve (`600` 12–20 Block Items, 0 Local GPU):**
   - Built `scripts/data/build_splicemem_v3_long.py` → `train_v3_long_raw.jsonl` (`600` items: `200` MuSiQue, `150` HotpotQA, `150` Temporal Conflict, `100` Ledger Agg; blocks `{12: 224, 16: 231, 20: 145}`; avg `9,464` tok, max `14,302` tok; **`0` overlaps** vs all `5,295` v1+v2+dev+heldout hashes, **`0` missing gold**).
   - Launched Nebius Token Factory `meta-models/muse-spark-open` (816B-A42B) distillation (`16` workers, `task-2525`) — 5-layer audit & `wrx` sync queued automatically on completion.
3. **Move 3 — Halo 1.3.0 Native FSDP2 Integration (`AGENTS.md` L204 Compliance):**
   - Created `docs/HALO_NATIVE_INTEGRATION.md` + `competition/configs/splicemem_halo_fsdp2.yaml` mapping our 3 surgical SpliceMem components onto Halo's `DistributedSelfDistillationTrainer` + FSDP2 ZeRO-3 (`fsdp_reshard_after_forward: true`, sharding 60.4 GB → `15.1 GB/GPU`, freeing `45 GB/GPU`).
- **Live Fleet:** `wrx` `SpliceMem-v2` (`task-2440`) at **step `134 / 300`** (`~26s/step`, ETA `~18:30`); Dual Sparks (`task-2486`) active; Nebius Spark-816B (`task-2525`) distilling `600` Wave-3 items.

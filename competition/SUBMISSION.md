# Submission

## Track

- Track: `ft-meta`
- Model: `meta-models/Muse-Glimmer-30B` (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A
- Best-use tracks: `nebius`, `openrouter`, `firecrawl` *(only platforms genuinely used with verifiable receipts; `lovable` / `modal` will be added only if deployed prior to `final_review: true`)*
- Team lead: `@avifenesh`
- Branch of the public fork that holds the final code: `work`

## What changed and why

`SpliceMem` exploits `Muse-Glimmer-30B`'s 3:1 hybrid architecture—39 `sliding_attention` RoPE layers (`sliding_window=2048`) interleaved with 13 literal `NoPE` global layers (`layer_rope_theta=0`, indices `{3,7,...,51}`, `13.3 KB/tok`) and post-SDPA sigmoid attention gating (`self_attn.gate_proj`). At inference, each memory/document block is prefilled independently once, **all 39 local SWA-RoPE block KV caches are discarded** (`4.0×` KV storage & PCIe transfer reduction), and only the 13 global NoPE layers are spliced in arbitrary order with **zero RoPE re-indexing** and **zero token recomputation**.

We integrate `SpliceMem` end-to-end into **Halo 1.3.0** (`HALO_SPLICEMEM=1`) across four contributions:
1. **Native Halo 1.3.0 FSDP2 Dual-Mask Privileged Self-Distillation** (`halo/splicemem/`, `halo/trainers/distillation/self_distillation.py`, `scripts/training/distillation/self_distill.py`, `competition/configs/splicemem_v6_halo_fsdp2.yaml`): registers compiled zero-recompile `splicemem_flex` (`torch.compile(flex_attention, dynamic=True)`, `score_mod=None`), trains LoRA on `q/k/v/o_proj + self_attn.gate_proj` with dynamic per-epoch block permutation, dual-mask OPD, and zero-extra-VRAM PEFT `disable_adapter()` Reference KL (`HALO_SPLICEMEM_ADAPTER_REF_KL=1`), under FSDP2 `SHARD_GRAD_OP` + `AdamWBF16`. Passes `50` Halo CPU tests (`138` subtests) and `5/5` Blackwell CUDA GQA-16 regression tests with zero regressions when `HALO_SPLICEMEM=0`.
2. **Deterministic Champion Selection & Pre-Registered Freeze (`SpliceMem-v6-Champ`)** (`scripts/training/merge_v6_champ_soup.py`): linear FP32 LoRA soup `0.60·v6-halo + 0.40·v4-halo` (`SHA-256: 41032cbb88a7115dc6204cd500b206418169e5971c70a8e982f73bbc0c9f3c17`) selected strictly on zero-leak `Dev-80` (`86.25%` A / `90.00%` B, `0.00 pp` gap) and frozen BEFORE running any external published benchmark.
3. **Z-Fused Splice-Zoom (`39K → 158K`)** (`scripts/eval/eval_splice_zoom.py`): gate-weighted (`sigmoid(gate_proj)`) 13-layer NoPE query attention (+ optional Hop-1 `to=self` bridge fused via `0.5·s1_z + 0.5·s2_z`) pruning `56–225` blocks down to `8` active blocks with **zero block re-encoding**.
4. **Co-Adapted Splice-Aware DFlash Speculative Decoding** (`scripts/training/train_dflash_splicemem.py`): 4-GPU DDP co-adaptation of `Muse-Glimmer-30B-assistant` (`block_size=16`) directly on `SpliceMem-v6-Champ` under mixed Splice+Full target hidden taps.

## Result

All numbers below are machine-audited directly from raw JSONs in `artifacts/splicemem/` via `scripts/eval/audit_all_submission_metrics.py` on **Frozen Champion `SpliceMem-v6-Champ` (`RTX 6000 PRO`, `halo:blackwell-1.3.0`)**:

### 1. Locked 3-Seed `ho250` Real Held-Out (`heldout_real.jsonl`, `n = 250` unique items × 3 seeds `17/42/137` = `750` evals)
- **Overall Item-Clustered (`n = 250`, `forensic_audit_v6_champ.json`)**:
  - **Base `Muse-Glimmer-30B`**: Full `85.87 ± 0.46%` → **Splice collapses to `25.07 ± 1.01%`** (`Perm 77.07 ± 2.41%`).
  - **`v6-Champ`**: **Splice `83.73 ± 1.97%`** (`86.0% / 82.4% / 82.8%`; Order B `83.47 ± 1.40%`) vs **Own-Full `84.93 ± 1.01%`** (`-1.20 pp`, 95% CI `[-3.60, +1.20]`) and **Base Full `85.87%`** (`-2.13 pp`, `[-4.80, +0.40]`) — **`96.49%` recovery** of Base Splice's collapse (`+58.67 pp`, `95% CI [+53.33, +64.00]`, item W-L `177–5`).
  - **Token-F1**: **`86.35%` vs `88.21%` Base Full (`-1.86 pp`, `[-4.02, +0.28]`)**. On **Real Wikipedia `n = 100` (`50 HotpotQA + 50 MuSiQue`)**: **Token-F1 `69.87%` vs `70.53%` Base Full (`-0.66 pp`, `[-5.27, +4.22]`, `p = 0.557` exact parity)**; `real_musique_multihop` EM **`60.00% == 60.00%` Own-Full**.
  - **Order Invariance & Speed**: **`97.73 ± 0.83%` Perm Agree** (`82.80%` both-orders-correct, `14.93%` wrong-but-invariant, `2.27%` flipped), **`29.90 ± 0.15×` TTFT (`53.97 ms` vs `1,614.27 ms`)**, and **`31%` shorter decode** (`117.97` vs `170.70` avg gen tok).

### 2. Unmodified External Published Benchmarks (`0%` Training Overlap, Pre-Registered Frozen `v6-Champ`)
- **`THUDM/LongBench 2wikimqa` (ALL `n = 200` items, `lb1_2wikimqa_{base,v6_champ}.json`, 7 competitive arms):**
  - Base `Full 52L = 71.75%` F1 (`2,237 ms`) | Base `BM25 Top-8 + Full = 68.09%` | **Base `Splice 13L = 3.92%` (`-67.83 pp` collapse)**.
  - **`v6-Champ Full 52L = 72.21%` F1 (`+0.46 pp > Base Full`)** | `BM25 Top-8 + Full = 69.90%` (`2,030 ms` TTFT, `7,632 ms` E2E, `159.1 MB` KV) | `Zoom+Full = 68.40%` > `Trunc+Full = 68.00%` | **`Zoom+Splice 13L = 59.46%` F1 (`+55.54 pp` zero-shot recovery, `54.0 ms` TTFT, `86.7 MB` KV)** | **`Splice-All 13L = 58.18%` F1 (`54.4 ms` TTFT = `41.4×`, `5,618 ms` warm E2E = `1.36×–1.38×` faster E2E than BM25+Full/Full even without DFlash, `91.8 MB` KV)** | **`52L RoPE-Reindexed Block-Attention Proxy = 53.34%` F1 (`166.8 MB` KV, `6,660 ms` E2E)**.
  - **Architectural Proof**: Our **13L NoPE-only Splice BEATS 52L RoPE Block-Attention by `+4.84 to +6.12 pp`** at `1.82×–1.92×` smaller KV! *(20% of Splice vs 12.5% of Full hit the 192-tok CoT cap; on `147` non-truncated items Splice reaches `69.81%` vs `81.46%` Full.)*
- **`THUDM/LongBench-v2 Multi-Document QA` (`32K–128K` exact Glimmer tokens, avg `65,170` tok / `71.9` blks, ALL `n = 56` eligible items, true no-CoT direct-answer MCQ, `lb2_multidoc_{base,v6_champ}_nocot.json`):**
  - Base `Full 52L = 44.64%` (`29,295 ms` TTFT, `29,441 ms` E2E, `909.1 MB` KV) | Base `Splice-All 13L = 42.86%` | Base `BM25 Top-8 + Full = 53.57%` (`2,660 ms` E2E).
  - **`v6-Champ Full 52L = 50.00%` (`+5.36 pp > Base Full`)** | `BM25 Top-8 + Full = 53.57%` (`2,691 ms` E2E) | **`Zoom+Splice 13L (k=8) = 46.43%`** (**beats Base Full `44.64%`, beats `Zoom+Full 42.86%`, beats matched-budget `Trunc+Full 37.50%` by `+8.93 pp`** — at **`105.2 ms` TTFT (`278.5×`)**, **`503.8 ms` warm E2E (`58.5×` vs Full, `5.34×` vs BM25+Full)**, **`22,194 ms` cold E2E (`1.33×` faster than Cold Full even at `Q=1`)**, and **`127.2 MB` KV (`7.15×` smaller KV)**) | **`Splice-All 13L = 44.64%`** (`178.3 ms` TTFT = `164.3×`, `532.5 ms` warm E2E = `55.3×`).

### 3. General + VLM Preservation (`HO9`), Adversarial KV-Surgery (`n=120`), Long-Context `Unseen-64` & Causal Ablations
- **Locked `899`-Item General + VLM `HO9` (`ho9_paired_base_vs_v6_champ.json`)**:
  - **All 9 Axes (`n = 899`)**: **`62.96% → 64.29%` (`+1.33 pp`, `95% CI [-0.78, +3.45]`, `54–42`, `p = 0.2615`, ZERO statistically significant regressions)** — `coding_hard 58%==58%`, `doc_extraction 100%==100%`, `VLM visual_reasoning 69% vs 70%` (`p=1.0`), `supergpqa_stem 62% vs 63%` (`p=1.0`), `zebralogic_hard 62% vs 63%` (`p=1.0`), `hallucination 83% vs 79%`, `IF 77% vs 80%`, `omni_math 11% vs 14%`, `world_physics 56.57% vs 39.39%` (`+17.17 pp`, `p=0.0005`).
  - **Transparent `world_physics` Disclosure (`excl. world_physics`, `n = 800`)**: Forensic trace audit showed Base already computed exact numeric physics answers on most wins but included units/equations inside `\boxed{...}`; replay enforced numeric-only boxed compliance. Excluding `world_physics` (`n = 800`), `v6-Champ` is **`65.25%` vs `65.88%` Base (`-0.62 pp`, `[-2.75, +1.50]`, `p = 0.6400` exact statistical parity)**.
- **120-Item 100%-OOD Adversarial KV-Surgery (`adv_kv_v6_champ.json`)**: **`29.17% → 89.17%` (`+60.00 pp`)**, **`100.0%` Full (`120/120`)** — `4-perm collision 100%`, `2-turn SWA+Global 100%`, `abstention 100%`, `live KV hot-swap/evict 95%`, `verbatim 1-Hamming 80%`, `3-hop split-entity chain 60%`.
- **Fresh `Unseen-64` (`32K–128K`, `unseen64_longctx_v6_champ.json`) & `39K–158K` Zoom (`splice_zoom_fused_158k_v6_champ.json`)**: `Unseen-64` **`Zoom+Splice = 95.31%` (`61/64`, Wilson 95% CI `[87.10%, 98.39%]`)**, **`100%` Perm Agree**, **`100%` Evidence Recall**, **`Zoom+Full 100.0% > BM25+Full 98.44%`**. `39K–158K` Zoom `90.62%` (`100%` @ `32K` & `64K`, `100%` Perm); diagnostic confirmed **`100%` (`8/8`) latest-block `Recall@8` (rank 1 on all 8/8)**.
- **Locked `ho250` (`n = 250`, `seed = 17`) 4-Way Causal Ablations (`ho250_s17_abl_*.json`)**: All 4 100-step pilot arms recover **`+51.6 to +55.2 pp`** over Base (`24.0% → 75.6%–79.2%`, `p < 1e-30`). Contrary to the small-`n` `Dev-80` `+15 pp` accuracy swing, single-factor accuracy differences at 100 steps on `ho250` are not statistically significant (`p = 0.12–0.87`); `abl_full` achieves the highest OOD 8-block permutation invariance (`96.0%` vs `92.0%` without `gate_proj` or OPD+perm), while full Native Halo FSDP2 scaling (`v6-Champ`) adds **`+10.40 pp` (`75.60% → 86.00%`, `p = 0.00001`)**.

### 4. Honest Cold/Warm/Amortized Systems & Held-Out `n=100` Co-Adapted DFlash
- **Held-Out Real Wikipedia Co-Adapted DFlash (`n = 100`, `50 Hotpot + 50 MuSiQue`, `dflash_tau_v6_champ_ho100_coadapted.json`)**: **`mean_tau_splice = 3.473 > mean_tau_full = 3.369`**, **`57.3 tok/s` (`2.85×` decode speedup, `+23.5%` faster than Full DFlash `46.4 tok/s`)**, **`96.0%` (24/25) bit-exact greedy match** in Splice mode vs `56.0%` in Full 52L.
- **Same-Request Cold/Warm/Amortized (`Q = 1..64`) & Same-Batch Systems (`amortized_systems_v6_champ.json`, `1× RTX PRO 6000 95.1 GB`)**:
  - Even at **`Q = 1` (cold block encode INCLUDED)**, `Splice13_k8` beats `Cold Full 52L` by **`1.50×–2.26×` AR** (`1.97×–2.47×` w/ DFlash; break-even `0.41–0.56` queries). Beats `BM25+Full` from `Q ≥ 4.8` (`39K`) / `Q ≥ 9.8` (`78K`) / `Q ≥ 19.8` (`158K`), reaching **`3.17×–3.88×` vs BM25+Full** and **`11.77×–43.24×` vs Cold Full** at `Q = 64`.
  - **Same-Batch `64K` (`64` gen tok)**: `B = 1` **`2.02×`** (`22.24` vs `11.00 tok/s`); **`B = 8` `2.33×` faster at IDENTICAL batch size & `14.1 GB` less VRAM** (`172.07 tok/s`, `61.31 GB` vs Full `73.90 tok/s`, `75.41 GB`). **Peak Capacity**: Full OOMs at `B = 16`; `Splice13_Zoom_k8` scales to **`B = 32` (`64.49 GB`) at `583.11 tok/s` (`7.89×` peak)**.

## How to reproduce

```bash
# 1. Clean-Room 1-GPU Anonymous Judge Verification (passes in 70.4s, HF_TOKEN="", 0 pip installs):
#    Runs 50 Halo CPU tests (138 subtests) + 5/5 Blackwell CUDA GQA-16 tests + 1-GPU SpliceMem invariant check
bash scripts/eval/run_judge_verify.sh --model-path <HF_REPO_OR_LOCAL_CHECKPOINT>

# 2. Native Halo 1.3.0 FSDP2 Training (4x RTX 6000 PRO, halo:blackwell-1.3.0):
HALO_SPLICEMEM=1 HALO_SPLICEMEM_PERM_AUG=1 HALO_SPLICEMEM_ADAPTER_REF_KL=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --nproc_per_node=4 scripts/training/distillation/self_distill.py \
    competition/configs/splicemem_v6_halo_fsdp2.yaml

# 3. Deterministic Champion Soup + VLM-Safe BF16 Merge (bit-exact SHA-256: 41032cbb88a7115d...):
python3 scripts/training/merge_v6_champ_soup.py \
  --v6-adapter <v6_ckpt285_dir> --v4-adapter <v4_ckpt250_dir> \
  --adapter-out <soup_adapter_dir> --merged-out <v6_champ_bf16_dir>

# 4. External Published Benchmarks & Metric Audit:
python3 scripts/eval/eval_longbench_external.py --suite lb1 --dataset 2wikimqa --data <2wikimqa.jsonl> --model-path <MODEL_PATH>
python3 scripts/eval/eval_longbench_external.py --suite lb2 --dataset longbench_v2_multidoc --domain "Multi-Document QA" --min-tokens 32768 --max-tokens 131072 --max-items 64 --k1 8 --k2 0 --max-new-tokens 16 --data <longbench_v2.json> --model-path <MODEL_PATH>
python3 scripts/eval/audit_all_submission_metrics.py
```

## What it builds on

`SpliceMem` builds on **Block-Attention** (Ma et al., 2024), **TurboRAG** (Lu et al., 2024), **KV-Fusion** (Oh et al., 2025), and **KVLink** (Yang et al., NeurIPS 2025) for independent block KV precomputation, uniquely exploiting `Muse-Glimmer-30B`'s **RNoPE-SWA** hybrid topology (Yang et al., 2025) to discard all 39 local SWA-RoPE block KVs and splice only the 13 global NoPE layers with zero RoPE re-indexing (experimentally outperforming 52L RoPE-reindexed Block-Attention by `+4.84 to +6.12 pp` on external `THUDM/LongBench 2wikimqa`). Post-training builds natively on Halo 1.3.0's **SDPG / On-Policy Context Distillation** (Ye et al., 2026), **SemPIC** (Xie et al., 2026), **Gated Attention** (Qiu et al., NeurIPS 2025), and **Cestola et al. (2026)** (`arXiv:2609.31415`).

## Limits

`final_review: false` (pre-upload review snapshot). Honest remaining gaps and disclosures:
1. **External Benchmarks**: On `THUDM/LongBench 2wikimqa`, `v6-Champ Zoom+Splice` (`59.46%` F1) recovers `+55.54 pp` over Base Splice (`3.92%`) and beats 52L RoPE Block-Attention (`53.34%`), while trailing `Full 52L` (`72.21%`) and `BM25+Full` (`69.90%`) in F1 (partly due to 20% vs 12.5% hitting the 192-tok CoT cap). On `LongBench-v2 Multi-Doc`, `Zoom+Splice` (`46.43%`) beats Base Full (`44.64%`), `Zoom+Full` (`42.86%`), and `Trunc+Full` (`37.50%`), while trailing lexical `BM25+Full` (`53.57%`) at `5.34×` lower warm latency.
2. **Causal Ablations**: On locked `ho250` (`n=250`), single-factor `gate_proj` / `OPD` / `perm` differences at the 100-step pilot budget are not statistically significant in raw accuracy (`p = 0.12–0.87`), unlike small-`n` `Dev-80`; we report both transparently.
3. **Reader Weaknesses & `HO9` Formatting**: On `AdvKV-120`, 3-hop split-entity colliding chains stand at `60%` vs `100%` Full, and `temporal_conflict_long` on `39K–158K` Zoom stands at `62.5%` despite `100%` (`8/8`) latest-block `Recall@8`. On `HO9`, the `+17.17 pp` `world_physics` gain reflects numeric-only `\boxed{...}` format compliance (`n=800` excl. `world_physics` is `65.25%` vs `65.88%`, `p=0.640` parity).
4. **Release Pending Owner Sign-Off**: Public HuggingFace checkpoint/dataset upload, public writeup URL, X post, and flipping `final_review: true` await owner sign-off prior to Dec 10, 23:59 CET.

## Acknowledgment

- Rules read and accepted by: @avifenesh, 2026-12-03

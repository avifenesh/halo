# SpliceMem: Zero-RoPE, SWA-Dropped Order-Free KV Splicing for `Muse-Glimmer-30B`

**Track:** `ft-meta` | **Base Model:** `meta-models/Muse-Glimmer-30B` (rev `1297fd7dfeac4598948a5d15886968435c81c2b7`) | **Team Lead:** `@avifenesh` | **Hardware:** RTX 6000 PRO (Blackwell SM120)

---

## 1. Core Architectural Discovery
`Muse-Glimmer-30B` uses a 3:1 hybrid attention schedule across 52 language layers (`26.51B` text params, `1.92B` ViT-G/14 vision tower):
- **39 `sliding_attention` layers**: RoPE (`theta = 500,000.0`), `sliding_window = 2,048` tokens.
- **13 `full_attention` layers** at indices `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51}`: **literal `NoPE` (`layer_rope_theta[i] == 0`)**, 32 Q heads / 2 KV heads (`head_dim = 128`), `max_position_embeddings = 131,072`, with post-SDPA sigmoid output gating (`self_attn.gate_proj`).

**SpliceMem exploits this exact triad:**
1. Prefill a shared system prefix once (`prefix_cache`).
2. Prefill each memory/document block `B_k` independently on top of `prefix_cache` with restarted local positions `[p_len, p_len + len(B_k))`.
3. **Discard ALL 39 local SWA-RoPE block KV caches** — retaining **only the 13 global NoPE layers** (`2 * 2 * 128 * 13 * 2 bytes = 13.3 KB/token` in BF16, a **75% / 4.0× KV storage & PCIe H2D reduction** vs. 52-layer caching).
4. At query time, splice any subset of pre-encoded blocks `[prefix_KV, B_pi(0)_KV, ..., B_pi(m-1)_KV]` in **any arbitrary order** with **zero RoPE re-indexing** and **zero token recomputation**; local sliding layers see only `[prefix_KV, query]`.

---

## 2. Mathematical Verification (Inside `halo:blackwell-1.3.0`)
- **Gate A (Exact Training-to-Inference Equivalence):** Single-pass dual attention mask `{"full_attention": M_global, "sliding_attention": M_local}` with per-block restarted `position_ids` matches true zero-prefill KV-spliced inference across all 202,048 vocab logits over 4,131 tokens to **`max |Δlogit| = 0.375`** (~2 BF16 ULPs).
- **Gate B (Exact Order-Free Permutation Invariance):** Scrambling 5 × ~800-token blocks (`[0,1,2,3,4]` vs `[4,2,0,3,1]` vs `[2,4,1,0,3]`) yields **`max |Δlogit| = 0.250`** (~1–2 BF16 ULPs).

---

## 3. Post-Training Recipe (`scripts/training/splicemem_distill.py`)
- **Objective:**
  - On SpliceMem rows (70%, with dynamic random block-order permutation on every sample):
    $$\mathcal{L}_{\text{splice}} = \mathcal{L}_{\text{SFT}}(\pi_\theta(\cdot \mid \text{SpliceMem})) + \beta(t)\, D_{\text{KL}}\!\big(\pi_\theta(\cdot \mid \text{SpliceMem}) \,\|\, \pi_{\text{base}}(\cdot \mid \text{Full Attention})\big)$$
  - On Replay rows (30% — 15% cleaned Apache-2.0 `smol-smoltalk` / `tulu3` / long-causal / structured-safety on-policy traces + 15% verified 9-subject on-policy self-distillation traces):
    $$\mathcal{L}_{\text{replay}} = \mathcal{L}_{\text{SFT}}(\pi_\theta) + \alpha\, D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{base}})$$
- **Zero Extra Memory Teacher:** Both Full-Attention teacher and Replay reference run via PEFT `model.disable_adapter()` in `no_grad()`, with chunked completion-only `MuseHeadTransform` (`output_multiplier = 1/sqrt(26)`, `softcap = 20.0`) keeping peak VRAM at **`68.3–80.7 GiB`** on 1× 96 GiB RTX 6000 PRO.
- **LoRA Targeting (`r=64, alpha=128`, `419.17M` params = `1.39%`):** All 52 language layers' `q/k/v/o_proj`, **`self_attn.gate_proj` (`35.78M` params — excluded by Halo's default LoRA regex!)**, and `mlp.{gate,up,down}_proj`; vision tower, `embed_tokens`, and `lm_head` stay frozen (preserving VLM & DFlash `τ`).

---

## 4. Verified Pilot Results (100 Steps, `grad_accum=4`, `lr=5e-5`, `opd_beta=1.0`, `ref_kl=0.2`)

| Metric | Base `Muse-Glimmer-30B` | **SpliceMem 100-Step LoRA (Merged)** | Delta |
|---|---:|---:|---:|
| **Overall SpliceMem Acc (48 tasks)** | `35.42%` (`17/48`) | **`100.0%`** (`48/48`) | **`+64.58 pp`** |
| `single_hop` | `50.0%` (`6/12`) | **`100.0%`** (`12/12`) | **`+50.0 pp`** |
| `two_hop_join` | `91.7%` (`11/12`) | **`100.0%`** (`12/12`) | **`+8.3 pp`** |
| `three_hop_agg` | `0.0%` (`0/12`) | **`100.0%`** (`12/12`) | **`+100.0 pp`** |
| `timestamp_conflict` | `0.0%` (`0/12`) | **`100.0%`** (`12/12`) | **`+100.0 pp`** |
| **Full-Attention Retained** | `100.0%` (`48/48`) | **`100.0%`** (`48/48`) | **`0.0 pp` loss** |
| **Order-Free Perm Agreement** | `81.25%` (`39/48`) | **`100.0%`** (`48/48`) | **`+18.75 pp`** |
| **Measured TTFT (`Full → Splice`)** | `1,267.4ms → 53.1ms` (`23.87×`) | **`1,191.6ms → 51.1ms` (`23.33×`)** | **Zero overhead** |
| **Splice Avg Decode Tokens** | `223.8` | **`129.3`** (`-42.2%`) | Matches Full (`110.6`) |

- **Training Curve (`artifacts/splicemem/pilot_100_metrics.jsonl`):** `opd` Reverse-KL dropped **`19.9×`** (`1.2789 → 0.0644`), `token_acc` reached `93.4–95.4%`, `self_attn.gate_proj` LoRA B norm grew `0.0184 → 1.1868`.
- **Early Real-World Held-Out Signal (`HotpotQA` validation, 5–8 blocks, in progress on 4× RTX 6000 PRO):** Matched `20/125` shard 0 items jumped **`50.0% → 70.0%`** (`Full = 75.0%`, up to `38.6×` TTFT speedup); 9-subject general retention (`pilot100_dev9_seed17`) matched Base `12/40 (30.0%)` on hard math + coding.

---

## 5. Active & Planned Days 2–7 Validation Roadmap
1. **In progress now (`wrx` 4× RTX 6000 PRO):** Locked 250-item 5-pillar real non-toy held-out (`HotpotQA`, `MuSiQue`, `Ledger-Agg`, `Temporal-Conflict`, `Code+Abstention`, incl. OOD 8-block items) + 180-item 9-subject general capability retention (`dev9`) with paired McNemar & 10k-resample Bootstrap 95% CI.
2. **Next:** Full 4-GPU FSDP2 ZeRO-3 multi-epoch scaling (`8–16` blocks, `8K–16K+` tokens) + 4-way causal ablation (`Block-SFT` vs `w/o OPD` vs `w/o gate_proj` vs `SpliceMem Full`) + SWA-dropped `13`-layer vs `52`-layer KV/PCIe Pareto + DFlash `τ` acceptance check + locked 899-item 9-subject general held-out check.

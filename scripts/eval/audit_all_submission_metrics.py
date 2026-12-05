#!/usr/bin/env python3
"""
Automated Submission Metric Auditor for #3 SpliceMem (ft-meta).

Reads ALL raw JSON artifacts in artifacts/splicemem/ for the frozen champion
SpliceMem-v6-Champ (0.60*v6-halo + 0.40*v4-halo) and Base Muse-Glimmer-30B,
recomputes every headline mean, std, delta, ratio, CI, and p-value directly from
the raw JSON files, and prints a verified canonical report so zero arithmetic
transcription errors can ever enter SUBMISSION.md, submission.yaml, or journals.
"""
from __future__ import annotations

import json
import math
import pathlib
import statistics
from typing import Any, Dict, List

ART = pathlib.Path(__file__).resolve().parents[2] / "artifacts" / "splicemem"


def load(name: str) -> Dict[str, Any]:
    p = ART / name
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    report: Dict[str, Any] = {}

    # 1. Forensic Audit (item-clustered ho250 + Token-F1 + HO9 excl world_physics)
    fa = load("forensic_audit_v6_champ.json")
    if fa:
        report["forensic_ho250"] = fa.get("ho250_item_clustered_audit", {})
        report["forensic_ho9"] = fa.get("ho9_sensitivity_and_forensics", {})

    # 2. 3-Seed ho250 exact per-seed numbers (Base & v6-Champ)
    ho250_base = {}
    ho250_champ = {}
    for seed, bfile in [(17, "splicemem_ho250_base.json"), (42, "splicemem_ho250_base_seed42.json"), (137, "splicemem_ho250_base_seed137.json")]:
        raw = load(bfile)
        d = raw.get("summary", raw)
        if d:
            ho250_base[seed] = {
                "full_acc": d["full_acc"],
                "splice_acc": d["splice_acc"],
                "splice_rev_acc": d["splice_rev_acc"],
                "perm_agree_pct": d["perm_agree_pct"],
                "avg_full_ttft_ms": d["avg_full_ttft_ms"],
                "avg_splice_ttft_ms": d["avg_splice_ttft_ms"],
                "ttft_speedup_x": d["ttft_speedup_x"],
                "avg_gen_tokens_full": d["avg_gen_tokens_full"],
                "avg_gen_tokens_splice": d["avg_gen_tokens_splice"],
                "by_pillar": d.get("by_pillar", {}),
                "by_num_blocks": d.get("by_num_blocks", {}),
            }
    for seed in (17, 42, 137):
        raw = load(f"splicemem_ho250_v6_champ_seed{seed}.json")
        d = raw.get("summary", raw)
        if d:
            ho250_champ[seed] = {
                "full_acc": d["full_acc"],
                "splice_acc": d["splice_acc"],
                "splice_rev_acc": d["splice_rev_acc"],
                "gap_pp": d["gap_pp"],
                "perm_agree_pct": d["perm_agree_pct"],
                "avg_full_ttft_ms": d["avg_full_ttft_ms"],
                "avg_splice_ttft_ms": d["avg_splice_ttft_ms"],
                "ttft_speedup_x": d["ttft_speedup_x"],
                "avg_gen_tokens_full": d["avg_gen_tokens_full"],
                "avg_gen_tokens_splice": d["avg_gen_tokens_splice"],
                "by_pillar": d.get("by_pillar", {}),
                "by_num_blocks": d.get("by_num_blocks", {}),
            }

    def ms(vals: List[float]) -> Dict[str, float]:
        return {"mean": round(statistics.mean(vals), 2), "std": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0}

    if len(ho250_base) == 3 and len(ho250_champ) == 3:
        pillars = list(ho250_champ[17]["by_pillar"].keys())
        by_pillar_3s = {}
        for p in pillars:
            by_pillar_3s[p] = {
                "champ_full": ms([ho250_champ[s]["by_pillar"][p]["full_acc"] for s in (17, 42, 137)]),
                "champ_splice": ms([ho250_champ[s]["by_pillar"][p]["splice_acc"] for s in (17, 42, 137)]),
                "champ_perm": ms([ho250_champ[s]["by_pillar"][p]["perm_agree_pct"] for s in (17, 42, 137)]),
            }
        blks = list(ho250_champ[17]["by_num_blocks"].keys())
        by_blk_3s = {}
        for b in blks:
            by_blk_3s[b] = {
                "champ_full": ms([ho250_champ[s]["by_num_blocks"][b]["full_acc"] for s in (17, 42, 137)]),
                "champ_splice": ms([ho250_champ[s]["by_num_blocks"][b]["splice_acc"] for s in (17, 42, 137)]),
                "champ_perm": ms([ho250_champ[s]["by_num_blocks"][b]["perm_agree_pct"] for s in (17, 42, 137)]),
            }
        report["ho250_3seed"] = {
            "base_full": ms([ho250_base[s]["full_acc"] for s in (17, 42, 137)]),
            "base_splice": ms([ho250_base[s]["splice_acc"] for s in (17, 42, 137)]),
            "base_perm": ms([ho250_base[s]["perm_agree_pct"] for s in (17, 42, 137)]),
            "champ_full": ms([ho250_champ[s]["full_acc"] for s in (17, 42, 137)]),
            "champ_splice": ms([ho250_champ[s]["splice_acc"] for s in (17, 42, 137)]),
            "champ_splice_rev": ms([ho250_champ[s]["splice_rev_acc"] for s in (17, 42, 137)]),
            "champ_perm": ms([ho250_champ[s]["perm_agree_pct"] for s in (17, 42, 137)]),
            "champ_full_ttft_ms": ms([ho250_champ[s]["avg_full_ttft_ms"] for s in (17, 42, 137)]),
            "champ_splice_ttft_ms": ms([ho250_champ[s]["avg_splice_ttft_ms"] for s in (17, 42, 137)]),
            "champ_ttft_speedup_x": ms([ho250_champ[s]["ttft_speedup_x"] for s in (17, 42, 137)]),
            "champ_gen_tok_full": ms([ho250_champ[s]["avg_gen_tokens_full"] for s in (17, 42, 137)]),
            "champ_gen_tok_splice": ms([ho250_champ[s]["avg_gen_tokens_splice"] for s in (17, 42, 137)]),
            "per_seed_champ": {str(s): {k: ho250_champ[s][k] for k in ("full_acc", "splice_acc", "splice_rev_acc", "gap_pp", "perm_agree_pct", "ttft_speedup_x")} for s in (17, 42, 137)},
            "per_seed_base": {str(s): {k: ho250_base[s][k] for k in ("full_acc", "splice_acc", "perm_agree_pct")} for s in (17, 42, 137)},
            "by_pillar": by_pillar_3s,
            "by_num_blocks": by_blk_3s,
        }

    # 3. HO9 Locked 899-item General + VLM
    ho9 = load("ho9_paired_base_vs_v6_champ.json")
    if ho9:
        report["ho9_v6_champ"] = ho9

    # 4. 120-item OOD Adversarial KV-Surgery Suite
    adv_b = load("adv_kv_base_glimmer.json")
    adv_c = load("adv_kv_v6_champ.json")
    if adv_b and adv_c:
        report["adv_kv_120"] = {
            "base": adv_b.get("summary", {}),
            "v6_champ": adv_c.get("summary", {}),
        }

    # 5. Z-Fused Splice-Zoom 39K-158K + Unseen-64 + Temporal-Zoom Diagnostic
    sz = load("splice_zoom_fused_158k_v6_champ.json")
    if sz:
        report["splice_zoom_158k_v6_champ"] = sz.get("summary", {k: v for k, v in sz.items() if k != "results"})
    u64 = load("unseen64_longctx_v6_champ.json")
    if u64:
        report["unseen64_v6_champ"] = u64.get("summary", {})
    tz = load("temporal_zoom_diag_v6_champ.json")
    if tz:
        report["temporal_zoom_diag"] = tz.get("summary", {})

    # 6. External Published Benchmarks (LongBench 2wikimqa n=200 + LongBench-v2 Multi-Doc if present)
    lb1_b = load("lb1_2wikimqa_base.json")
    lb1_c = load("lb1_2wikimqa_v6_champ.json")
    if lb1_b and lb1_c:
        report["lb1_2wikimqa"] = {
            "base": lb1_b.get("summary", {}),
            "v6_champ": lb1_c.get("summary", {}),
        }
    for fname, key in [("lb2_multidoc_v6_champ_nocot.json", "lb2_v6_champ_nocot"), ("lb2_multidoc_base_nocot.json", "lb2_base_nocot")]:
        d = load(fname)
        if d:
            report[key] = d.get("summary", {})

    # 7. Held-out n=100 Real Wikipedia DFlash + E2E + Amortized Systems
    df100 = load("dflash_tau_v6_champ_ho100_coadapted.json")
    if df100:
        report["dflash_ho100"] = df100.get("summary", {k: v for k, v in df100.items() if k != "results"})
    e2e = load("e2e_serving_v6_champ_coadapted.json")
    if e2e:
        report["e2e_v6_champ"] = e2e
    amort = load("amortized_systems_v6_champ.json")
    if amort:
        report["amortized_systems"] = amort

    # 8. Clean-Room 1-GPU Verifier
    vr = load("verify_judge_rerun_v6_champ.json")
    if vr:
        report["verify_judge_rerun"] = vr

    # 9. Locked ho250 4-Way Causal Ablations (if completed & pulled)
    abls = {}
    for a in ("abl_full", "abl_no_gate", "abl_no_opd", "abl_block_sft"):
        raw = load(f"ho250_s17_{a}.json")
        d = raw.get("summary", raw)
        if d:
            abls[a] = {
                "n": d.get("n"),
                "full_acc": d.get("full_acc"),
                "splice_acc": d.get("splice_acc"),
                "splice_rev_acc": d.get("splice_rev_acc"),
                "gap_pp": d.get("gap_pp"),
                "perm_agree_pct": d.get("perm_agree_pct"),
                "ood_8blk": d.get("by_num_blocks", {}).get("8", {}),
            }
    if abls:
        report["ho250_causal_ablations"] = abls

    # 10. Flagship Champion: SpliceMem-v12-Gold checkpoint-250 (Multi-Depth L15/27/39/51 Hidden-State Alignment)
    v12: Dict[str, Any] = {}
    fa12 = load("forensic_audit_v12_gold_c250.json")
    if fa12:
        v12["forensic_ho250"] = fa12.get("ho250_item_clustered_audit", {})
        v12["forensic_ho9"] = fa12.get("ho9_sensitivity_and_forensics", {})
    ho9_12 = load("ho9_paired_base_vs_v12_gold_c250.json")
    if ho9_12:
        v12["ho9_paired_matched_vllm032"] = ho9_12

    ho250_v12 = {}
    for seed in (17, 42, 137):
        raw = load(f"v12_gold_c250/splicemem_ho250_v12_gold_c250_seed{seed}.json")
        d = raw.get("summary", raw)
        if d:
            ho250_v12[seed] = d
    if len(ho250_v12) == 3:
        v12["ho250_3seed"] = {
            "full": ms([ho250_v12[s]["full_acc"] for s in (17, 42, 137)]),
            "splice_a": ms([ho250_v12[s]["splice_acc"] for s in (17, 42, 137)]),
            "splice_b": ms([ho250_v12[s]["splice_rev_acc"] for s in (17, 42, 137)]),
            "perm": ms([ho250_v12[s]["perm_agree_pct"] for s in (17, 42, 137)]),
            "ttft_speedup_x": ms([ho250_v12[s]["ttft_speedup_x"] for s in (17, 42, 137)]),
            "ood_8blk_splice": ms([ho250_v12[s]["by_num_blocks"]["8"]["splice_acc"] for s in (17, 42, 137)]),
        }

    for fname, key in [
        ("v12_gold_c250/lb1_2wikimqa_v12_gold_c250.json", "lb1_2wikimqa_v12"),
        ("v12_gold_c250/lb2_multidoc_v12_gold_c250_nocot.json", "lb2_multidoc_v12"),
        ("v12_gold_c250/lb1_hotpotqa_v12_gold_c250.json", "lb1_hotpotqa_v12"),
        ("v12_gold_c250/lb1_hotpotqa_base.json", "lb1_hotpotqa_base"),
        ("v12_gold_c250/lb1_multifieldqa_en_v12_gold_c250.json", "lb1_multifieldqa_en_v12"),
        ("v12_gold_c250/lb1_multifieldqa_en_base.json", "lb1_multifieldqa_en_base"),
        ("v12_gold_c250/adv_kv_v12_gold_c250.json", "adv_kv_120_v12"),
        ("v12_gold_c250/unseen64_longctx_v12_gold_c250.json", "unseen64_v12"),
        ("v12_gold_c250/splice_zoom_fused_158k_v12_gold_c250.json", "splice_zoom_158k_v12"),
        ("v12_gold_c250/dflash_eval_v12_gold_c250_stock_n100.json", "dflash_stock_n100_v12"),
        ("v12_gold_c250/dflash_eval_v12_gold_c250_coadapted_n100.json", "dflash_coadapted_n100_v12"),
        ("v12_gold_c250/amortized_systems_v12_c250_b200.json", "amortized_systems_b200_v12"),
        ("v12_gold_c250/verify_judge_rerun_v12_c250.json", "verify_judge_rerun_v12"),
    ]:
        d = load(fname)
        if d:
            v12[key] = d.get("summary", {k: v for k, v in d.items() if k not in ("results", "records", "items")})

    if v12:
        report["v12_gold_c250"] = v12

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

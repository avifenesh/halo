#!/usr/bin/env python3
"""
Rigorous Statistical & Forensic Audit for Locked ho250 (3-seed item-clustered) & HO9 (899-item).
Addresses every statistical critique from our 4-Family Frontier Adversarial Judge Council:
  1. Item-level (n=250) paired cluster bootstrap across seeds {17, 42, 137} (NO pseudoreplication!).
  2. Both Locked EM AND official SQuAD/Hotpot normalized Token-F1 on real Wikipedia multi-hop pillars.
  3. Order-invariance breakdown: correct-under-both-orders vs wrong-but-invariant vs flipped.
  4. HO9 overall (n=899) AND excluding world_physics (n=800), plus exact forensic inspection of
     world_physics wins (Base fail -> Candidate win) to prove genuine reasoning vs format artifact.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import string
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple


def normalize_qa(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt = normalize_qa(pred).split()
    gt = normalize_qa(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p = same / len(pt)
    r = same / len(gt)
    return 2.0 * p * r / (p + r)


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * p)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def cluster_bootstrap_ci(item_diffs: List[float], n_boot: int = 10000, seed: int = 42) -> Tuple[float, float, float]:
    """Paired bootstrap resampling ITEMS (n=250 clusters), keeping all seeds of each sampled item intact."""
    rng = random.Random(seed)
    n = len(item_diffs)
    mean_d = sum(item_diffs) / n
    boots = sorted(sum(item_diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(100.0 * mean_d, 2), round(100.0 * boots[int(0.025 * n_boot)], 2), round(100.0 * boots[int(0.975 * n_boot)], 2)


def load_ho250_seeds(paths: List[pathlib.Path]) -> Dict[str, List[Dict[str, Any]]]:
    by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d["results"]:
            by_id[r["id"]].append(r)
    return by_id


def audit_ho250(base_paths: List[pathlib.Path], cand_paths: List[pathlib.Path], cand_name: str) -> Dict[str, Any]:
    b_map = load_ho250_seeds(base_paths)
    c_map = load_ho250_seeds(cand_paths)
    ids = sorted(set(b_map) & set(c_map))
    n_items = len(ids)
    n_seeds = len(cand_paths)

    def summarize_subset(sub_ids: List[str]) -> Dict[str, Any]:
        # Item-clustered means across seeds
        bf_means = [sum(r["ok_full"] for r in b_map[i]) / len(b_map[i]) for i in sub_ids]
        bs_means = [sum(r["ok_splice_a"] for r in b_map[i]) / len(b_map[i]) for i in sub_ids]
        cf_means = [sum(r["ok_full"] for r in c_map[i]) / len(c_map[i]) for i in sub_ids]
        cs_means = [sum(r["ok_splice_a"] for r in c_map[i]) / len(c_map[i]) for i in sub_ids]
        csb_means = [sum(r["ok_splice_b"] for r in c_map[i]) / len(c_map[i]) for i in sub_ids]

        # Token-F1 per item (mean over seeds)
        bf_f1 = [sum(token_f1(str(r["pred_full"]), str(r["gold"])) for r in b_map[i]) / len(b_map[i]) for i in sub_ids]
        cs_f1 = [sum(token_f1(str(r["pred_splice_a"]), str(r["gold"])) for r in c_map[i]) / len(c_map[i]) for i in sub_ids]
        cf_f1 = [sum(token_f1(str(r["pred_full"]), str(r["gold"])) for r in c_map[i]) / len(c_map[i]) for i in sub_ids]

        # Item-clustered paired bootstrap CIs
        d_vs_bs, lo_bs, hi_bs = cluster_bootstrap_ci([c - b for c, b in zip(cs_means, bs_means)])
        d_vs_bf, lo_bf, hi_bf = cluster_bootstrap_ci([c - b for c, b in zip(cs_means, bf_means)])
        d_vs_cf, lo_cf, hi_cf = cluster_bootstrap_ci([c - b for c, b in zip(cs_means, cf_means)])
        d_f1_bf, lo_f1, hi_f1 = cluster_bootstrap_ci([c - b for c, b in zip(cs_f1, bf_f1)])

        # Item-majority McNemar (cand_splice vs base_full)
        wins_bf = sum(1 for c, b in zip(cs_means, bf_means) if c > b + 1e-9)
        losses_bf = sum(1 for c, b in zip(cs_means, bf_means) if b > c + 1e-9)
        wins_bs = sum(1 for c, b in zip(cs_means, bs_means) if c > b + 1e-9)
        losses_bs = sum(1 for c, b in zip(cs_means, bs_means) if b > c + 1e-9)

        # Order invariance decomposition across all item-seed evaluations
        both_ok = wrong_inv = flipped = total_evals = 0
        for i in sub_ids:
            for r in c_map[i]:
                total_evals += 1
                a_ok, b_ok, ps = bool(r["ok_splice_a"]), bool(r["ok_splice_b"]), bool(r["perm_same"])
                if a_ok and b_ok:
                    both_ok += 1
                elif (not a_ok) and (not b_ok) and ps:
                    wrong_inv += 1
                elif not ps:
                    flipped += 1
        # Note: a_ok != b_ok implies !ps; a_ok==b_ok==True could have different surface string if !ps
        return {
            "n_unique_items": len(sub_ids),
            "n_seeds": n_seeds,
            "base_full_em": round(100.0 * sum(bf_means) / len(sub_ids), 2),
            "base_splice_em": round(100.0 * sum(bs_means) / len(sub_ids), 2),
            "cand_full_em": round(100.0 * sum(cf_means) / len(sub_ids), 2),
            "cand_splice_em": round(100.0 * sum(cs_means) / len(sub_ids), 2),
            "cand_splice_rev_em": round(100.0 * sum(csb_means) / len(sub_ids), 2),
            "recovery_pct_of_lost": round(100.0 * (sum(cs_means) - sum(bs_means)) / max(1e-9, sum(bf_means) - sum(bs_means)), 2),
            "delta_vs_base_splice_pp": d_vs_bs,
            "ci95_vs_base_splice_pp": [lo_bs, hi_bs],
            "item_wins_losses_vs_base_splice": [wins_bs, losses_bs],
            "delta_vs_base_full_pp": d_vs_bf,
            "ci95_vs_base_full_pp": [lo_bf, hi_bf],
            "item_wins_losses_vs_base_full": [wins_bf, losses_bf],
            "mcnemar_p_vs_base_full": round(exact_mcnemar_p(wins_bf, losses_bf), 5),
            "delta_vs_own_full_pp": d_vs_cf,
            "ci95_vs_own_full_pp": [lo_cf, hi_cf],
            "base_full_token_f1": round(100.0 * sum(bf_f1) / len(sub_ids), 2),
            "cand_full_token_f1": round(100.0 * sum(cf_f1) / len(sub_ids), 2),
            "cand_splice_token_f1": round(100.0 * sum(cs_f1) / len(sub_ids), 2),
            "delta_token_f1_vs_base_full_pp": d_f1_bf,
            "ci95_token_f1_vs_base_full_pp": [lo_f1, hi_f1],
            "perm_both_orders_correct_pct": round(100.0 * both_ok / max(1, total_evals), 2),
            "perm_wrong_but_invariant_pct": round(100.0 * wrong_inv / max(1, total_evals), 2),
            "perm_flipped_pct": round(100.0 * flipped / max(1, total_evals), 2),
        }

    out: Dict[str, Any] = {"model": cand_name, "overall": summarize_subset(ids), "by_pillar": {}, "by_num_blocks": {}}
    pillars = sorted({b_map[i][0]["pillar"] for i in ids})
    for pl in pillars:
        out["by_pillar"][pl] = summarize_subset([i for i in ids if b_map[i][0]["pillar"] == pl])
    out["real_wikipedia_100"] = summarize_subset(
        [i for i in ids if b_map[i][0]["pillar"] in ("real_hotpot_multihop", "real_musique_multihop")]
    )
    blks = sorted({b_map[i][0]["num_blocks"] for i in ids})
    for bk in blks:
        out["by_num_blocks"][str(bk)] = summarize_subset([i for i in ids if b_map[i][0]["num_blocks"] == bk])
    return out


def audit_ho9(base_trace: pathlib.Path, cand_trace: pathlib.Path, cand_name: str) -> Dict[str, Any]:
    b_rows = {r["id"]: r for r in (json.loads(l) for l in base_trace.open(encoding="utf-8") if l.strip())}
    c_rows = {r["id"]: r for r in (json.loads(l) for l in cand_trace.open(encoding="utf-8") if l.strip())}
    ids = sorted(set(b_rows) & set(c_rows))

    def eval_ids(sub: List[str]) -> Dict[str, Any]:
        b_ok = [1.0 if b_rows[i].get("passed") else 0.0 for i in sub]
        c_ok = [1.0 if c_rows[i].get("passed") else 0.0 for i in sub]
        w = sum(1 for x, y in zip(b_ok, c_ok) if y > x)
        l = sum(1 for x, y in zip(b_ok, c_ok) if x > y)
        d, lo, hi = cluster_bootstrap_ci([y - x for x, y in zip(b_ok, c_ok)])
        return {
            "n": len(sub),
            "base_acc": round(100.0 * sum(b_ok) / len(sub), 2),
            "cand_acc": round(100.0 * sum(c_ok) / len(sub), 2),
            "delta_pp": d,
            "ci95_pp": [lo, hi],
            "wins_losses": [w, l],
            "mcnemar_p": round(exact_mcnemar_p(w, l), 5),
        }

    no_wp = [i for i in ids if b_rows[i].get("axis") != "world_physics"]
    no_wp_hal = [i for i in ids if b_rows[i].get("axis") not in ("world_physics", "hallucination_abstention")]
    wp_ids = [i for i in ids if b_rows[i].get("axis") == "world_physics"]

    # Forensic inspection of world_physics Base-fail -> Cand-win items!
    wp_wins = [i for i in wp_ids if (not b_rows[i].get("passed")) and c_rows[i].get("passed")]
    wp_losses = [i for i in wp_ids if b_rows[i].get("passed") and (not c_rows[i].get("passed"))]
    base_cutoffs = sum(1 for i in wp_wins if b_rows[i].get("finish_reason") == "length" or (b_rows[i].get("completion_tokens", 0) >= 3000))
    base_empty_or_parse = sum(1 for i in wp_wins if not str(b_rows[i].get("extracted") or b_rows[i].get("pred") or "").strip())
    wp_samples = []
    for i in wp_wins[:5]:
        br, cr = b_rows[i], c_rows[i]
        wp_samples.append({
            "id": i,
            "base_tokens": br.get("completion_tokens"),
            "cand_tokens": cr.get("completion_tokens"),
            "base_finish": br.get("finish_reason"),
            "cand_finish": cr.get("finish_reason"),
            "base_pred": str(br.get("pred") or br.get("extracted") or br.get("content", "")[-80:])[:80],
            "cand_pred": str(cr.get("pred") or cr.get("extracted") or cr.get("content", "")[-80:])[:80],
            "gold": str(br.get("gold") or br.get("answer") or "")[:80],
        })

    return {
        "model": cand_name,
        "all_9_axes_n899": eval_ids(ids),
        "excl_world_physics_n800": eval_ids(no_wp),
        "excl_world_physics_and_halluc_n700": eval_ids(no_wp_hal),
        "world_physics_forensics": {
            "wins": len(wp_wins),
            "losses": len(wp_losses),
            "base_max_token_cutoffs_among_wins": base_cutoffs,
            "base_empty_pred_among_wins": base_empty_or_parse,
            "sample_wins": wp_samples,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ho250", nargs="+", required=True)
    ap.add_argument("--cand-ho250", nargs="+", required=True)
    ap.add_argument("--base-ho9", type=str, default="")
    ap.add_argument("--cand-ho9", type=str, default="")
    ap.add_argument("--name", type=str, required=True)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    report: Dict[str, Any] = {
        "ho250_item_clustered_audit": audit_ho250(
            [pathlib.Path(p) for p in args.base_ho250],
            [pathlib.Path(p) for p in args.cand_ho250],
            args.name,
        )
    }
    if args.base_ho9 and args.cand_ho9:
        report["ho9_sensitivity_and_forensics"] = audit_ho9(
            pathlib.Path(args.base_ho9), pathlib.Path(args.cand_ho9), args.name
        )
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out:
        pathlib.Path(args.out).write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

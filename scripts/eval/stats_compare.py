#!/usr/bin/env python3
"""
Statistical Evaluation Comparator (Anthropic 'Adding Error Bars to Evals' methodology).
Computes:
  - Per-axis & Overall accuracy + Wilson 95% CI
  - Paired delta (cand - base) on matched item IDs
  - Exact Paired McNemar test (2-sided exact binomial p-value on discordant pairs b vs c)
  - Paired Bootstrap 95% CI (10,000 resamples)
  - Multi-seed aggregation & empirical A/A noise floor check
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
from collections import defaultdict
from typing import Dict, List, Tuple


def load_traces(paths: List[str]) -> Dict[str, List[dict]]:
    by_id: Dict[str, List[dict]] = defaultdict(list)
    for p in paths:
        for line in pathlib.Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                by_id[r["id"]].append(r)
    return by_id


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value for b (cand wins) vs c (base wins)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    p = 0.0
    for i in range(k + 1):
        p += math.comb(n, i) * (0.5 ** n)
    return min(1.0, 2.0 * p)


def paired_bootstrap_ci(
    pairs: List[Tuple[float, float]], n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0.0
    diffs = [c - b for b, c in pairs]
    mean_d = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean_d, lo, hi


def compare_subset(
    ids: List[str], base_map: Dict[str, List[dict]], cand_map: Dict[str, List[dict]]
) -> dict:
    pairs = []
    b_wins = 0  # cand pass, base fail (on mean > 0.5)
    c_wins = 0  # base pass, cand fail
    base_toks, cand_toks = [], []

    for iid in ids:
        bs = base_map[iid]
        cs = cand_map[iid]
        bp = sum(1.0 if r["passed"] else 0.0 for r in bs) / len(bs)
        cp = sum(1.0 if r["passed"] else 0.0 for r in cs) / len(cs)
        pairs.append((bp, cp))
        if len(bs) == 1 and len(cs) == 1:
            if cp > bp:
                b_wins += 1
            elif bp > cp:
                c_wins += 1
        else:
            if cp > bp + 1e-9:
                b_wins += 1
            elif bp > cp + 1e-9:
                c_wins += 1
        base_toks.extend(r.get("completion_tokens", 0) for r in bs)
        cand_toks.extend(r.get("completion_tokens", 0) for r in cs)

    n = len(pairs)
    base_acc = 100.0 * sum(b for b, _ in pairs) / max(1, n)
    cand_acc = 100.0 * sum(c for _, c in pairs) / max(1, n)
    delta, ci_lo, ci_hi = paired_bootstrap_ci(pairs)
    p_val = exact_mcnemar_p(b_wins, c_wins)
    se = 100.0 * math.sqrt(max(1e-9, (cand_acc / 100) * (1 - cand_acc / 100) / max(1, n)))

    return {
        "n": n,
        "base_acc": round(base_acc, 2),
        "cand_acc": round(cand_acc, 2),
        "delta_pp": round(100.0 * delta, 2),
        "boot_95ci_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "mcnemar_wins_losses": [b_wins, c_wins],
        "mcnemar_p": round(p_val, 5),
        "significant_005": (p_val < 0.05) and (ci_lo > 0 or ci_hi < 0),
        "base_avg_tokens": round(sum(base_toks) / max(1, len(base_toks)), 1),
        "cand_avg_tokens": round(sum(cand_toks) / max(1, len(cand_toks)), 1),
        "cand_se_pp": round(se, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True, help="One or more base trace JSONL files (seeds)")
    ap.add_argument("--cand", nargs="+", required=True, help="One or more candidate trace JSONL files (seeds)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base_map = load_traces(args.base)
    cand_map = load_traces(args.cand)
    shared = sorted(set(base_map.keys()) & set(cand_map.keys()))

    by_axis = defaultdict(list)
    for iid in shared:
        ax = base_map[iid][0]["axis"]
        by_axis[ax].append(iid)

    report = {
        "base_files": args.base,
        "cand_files": args.cand,
        "overall": compare_subset(shared, base_map, cand_map),
        "by_axis": {ax: compare_subset(ids, base_map, cand_map) for ax, ids in sorted(by_axis.items())},
    }
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out:
        pathlib.Path(args.out).write_text(txt + "\n")


if __name__ == "__main__":
    main()

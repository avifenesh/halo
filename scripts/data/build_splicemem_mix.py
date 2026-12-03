#!/usr/bin/env python3
"""
Merge verified #3 SpliceMem teachers + on-policy general replay + verified 9-subject self-distill traces
into a single balanced training mix JSONL (default: 70% SpliceMem / 15% General Replay / 15% 9-Subject Verified).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from collections import Counter
from typing import Any, Dict, List

ROOT = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill")


def read_jsonl(p: pathlib.Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splicemem", default=str(ROOT / "data/splicemem/train_verified_teachers.jsonl"), help="Comma-separated verified SpliceMem JSONL files")
    parser.add_argument("--replay", default=str(ROOT / "data/replay/replay_onpolicy.jsonl"))
    parser.add_argument("--arranged-dir", default=str(ROOT / "data/arranged"))
    parser.add_argument("--spark-hard", default="", help="Optional Spark-816B verified hard rescue JSONL to prioritize in 9-subject bucket")
    parser.add_argument("--out", default=str(ROOT / "data/splicemem/train_balanced_mix.jsonl"))
    parser.add_argument("--replay-ratio", type=float, default=0.30, help="Total non-splice replay share (split 50/50 general + 9-subj)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    sm: List[Dict[str, Any]] = []
    seen_sm_ids = set()
    for sp_path in [x.strip() for x in args.splicemem.split(",") if x.strip()]:
        for r in read_jsonl(pathlib.Path(sp_path)):
            rid = r.get("id")
            if rid and rid in seen_sm_ids:
                continue
            if rid:
                seen_sm_ids.add(rid)
            r["train_branch"] = "splicemem"
            sm.append(r)

    rep = read_jsonl(pathlib.Path(args.replay))
    for r in rep:
        r["train_branch"] = "replay_general"

    arr_dir = pathlib.Path(args.arranged_dir)
    spark_hard = read_jsonl(pathlib.Path(args.spark_hard)) if args.spark_hard else []
    for r in spark_hard:
        r["train_branch"] = "replay_9subject"
    arr_sd = read_jsonl(arr_dir / "halo_self_distill.jsonl")
    arr_fp = read_jsonl(arr_dir / "first_pass_correct.jsonl")
    for r in arr_sd + arr_fp:
        r["train_branch"] = "replay_9subject"

    n_sm = len(sm)
    target_replay_total = int(round(n_sm * args.replay_ratio / max(1e-6, 1.0 - args.replay_ratio))) if n_sm > 0 else 0
    n_rep = min(len(rep), target_replay_total // 2)
    n_arr_target = target_replay_total - n_rep

    rng.shuffle(rep)
    rng.shuffle(arr_sd)
    rng.shuffle(arr_fp)
    # Prioritize all verified Spark-816B hard rescues, then half nudged repairs, then first-pass correct
    arr_sel: List[Dict[str, Any]] = list(spark_hard[:n_arr_target])
    rem = max(0, n_arr_target - len(arr_sel))
    n_sd_take = min(len(arr_sd), (rem + 1) // 2)
    arr_sel.extend(arr_sd[:n_sd_take])
    rem2 = max(0, n_arr_target - len(arr_sel))
    arr_sel.extend(arr_fp[:rem2])

    mix = sm + rep[:n_rep] + arr_sel
    rng.shuffle(mix)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Built balanced mix -> {out_path} ({len(mix)} total)")
    print("Branch counts:", dict(Counter(r["train_branch"] for r in mix)))
    print("SpliceMem pillars:", dict(Counter(r.get("pillar") for r in sm)))
    print("SpliceMem blocks:", dict(Counter(len(r.get("blocks", [])) for r in sm)))
    print(f"9-subject mix: spark_hard={len(spark_hard[:n_arr_target])}, nudged={n_sd_take}, first_pass={min(len(arr_fp), rem2)}")


if __name__ == "__main__":
    main()

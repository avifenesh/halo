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
    parser.add_argument("--splicemem", default=str(ROOT / "data/splicemem/train_verified_teachers.jsonl"))
    parser.add_argument("--replay", default=str(ROOT / "data/replay/replay_onpolicy.jsonl"))
    parser.add_argument("--arranged-dir", default=str(ROOT / "data/arranged"))
    parser.add_argument("--out", default=str(ROOT / "data/splicemem/train_balanced_mix.jsonl"))
    parser.add_argument("--replay-ratio", type=float, default=0.30, help="Total non-splice replay share (split 50/50 general + 9-subj)")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    sm = read_jsonl(pathlib.Path(args.splicemem))
    for r in sm:
        r["train_branch"] = "splicemem"

    rep = read_jsonl(pathlib.Path(args.replay))
    for r in rep:
        r["train_branch"] = "replay_general"

    arr_dir = pathlib.Path(args.arranged_dir)
    arr_sd = read_jsonl(arr_dir / "halo_self_distill.jsonl")
    arr_fp = read_jsonl(arr_dir / "first_pass_correct.jsonl")
    arr = arr_sd + arr_fp
    for r in arr:
        r["train_branch"] = "replay_9subject"

    n_sm = len(sm)
    target_replay_total = int(round(n_sm * args.replay_ratio / max(1e-6, 1.0 - args.replay_ratio))) if n_sm > 0 else 0
    n_rep = min(len(rep), target_replay_total // 2)
    n_arr = min(len(arr), target_replay_total - n_rep)

    rng.shuffle(rep)
    rng.shuffle(arr)
    mix = sm + rep[:n_rep] + arr[:n_arr]
    rng.shuffle(mix)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in mix:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Built balanced mix -> {out_path} ({len(mix)} total)")
    print("Branch counts:", dict(Counter(r["train_branch"] for r in mix)))


if __name__ == "__main__":
    main()

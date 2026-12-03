#!/usr/bin/env python3
"""
Build 600 strictly disjoint 12-to-20-block hard long-context training items (Wave 3 Reserve)
for #3 SpliceMem, targeting long-block attention dilution & hardest multi-hop synthesis:
  - 200 NEW real_musique_multihop         (12, 16 blocks; bdsaglam/musique train split)
  - 150 NEW real_hotpot_multihop          (12, 16, 20 blocks; hotpotqa/hotpot_qa distractor train)
  - 150 NEW order_free_temporal_conflict  (12, 16, 20 blocks; 5-6 scattered conflicting timestamps)
  - 100 NEW multi_hop_ledger_agg          (12, 16, 20 blocks; 4-hop distributed ledger sums)

Enforces STRICT zero SHA-256 q_hash overlap against ALL existing splits:
  train_raw.jsonl, train_v2_extra_raw.jsonl, dev_fast.jsonl, AND heldout_real.jsonl!

Run via: uv run --no-project --with datasets python3 scripts/data/build_splicemem_v3_long.py
"""
from __future__ import annotations

import json
import os
import pathlib
import random
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Set

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_splicemem_datasets import (  # noqa: E402
    OUT_DIR,
    approx_tok_count,
    build_ledger_agg,
    question_hash,
    write_jsonl,
)
from build_splicemem_v2_extra import (  # noqa: E402
    build_hotpot_disjoint,
    build_musique_disjoint,
    build_temporal_hard,
)


def load_all_forbidden_hashes() -> Set[str]:
    forbidden: Set[str] = set()
    for fn in ("train_raw.jsonl", "train_v2_extra_raw.jsonl", "dev_fast.jsonl", "heldout_real.jsonl"):
        p = OUT_DIR / fn
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("q_hash"):
                    forbidden.add(r["q_hash"])
                if r.get("question"):
                    forbidden.add(question_hash(r["question"]))
    return forbidden


def main() -> None:
    forbidden = load_all_forbidden_hashes()
    print(f"Loaded {len(forbidden)} forbidden hashes from v1+v2+dev+heldout.", flush=True)

    musique = build_musique_disjoint(200, seed=9903, num_blocks_choices=[12, 16], forbidden=forbidden)
    for idx, r in enumerate(musique):
        r["id"] = f"musique_v3_{idx:04d}"

    hotpot = build_hotpot_disjoint(150, seed=9904, num_blocks_choices=[12, 16, 20], forbidden=forbidden)
    for idx, r in enumerate(hotpot):
        r["id"] = f"hotpot_v3_{idx:04d}"

    temp = build_temporal_hard("v3", 150, seed=9901, num_blocks_choices=[12, 16, 20], forbidden=forbidden)

    ledger_raw = build_ledger_agg("v3", 120, seed=9902, num_blocks_choices=[12, 16, 20])
    ledger = [r for r in ledger_raw if r["q_hash"] not in forbidden][:100]

    all_items = musique + hotpot + temp + ledger
    random.Random(9909).shuffle(all_items)

    # Strict zero-overlap verification against ALL existing splits
    check_forbidden = load_all_forbidden_hashes()
    overlaps = sum(1 for r in all_items if r["q_hash"] in check_forbidden)
    missing_gold = 0
    for r in all_items:
        if r["pillar"] in ("real_hotpot_multihop", "real_musique_multihop"):
            joined = " ".join(r["blocks"]).lower()
            cands = [r["gold"]] + list(r.get("aliases") or [])
            if not any(re.sub(r"\s+", " ", c.strip().lower()) in re.sub(r"\s+", " ", joined) for c in cands if c.strip()):
                missing_gold += 1

    out_path = OUT_DIR / "train_v3_long_raw.jsonl"
    write_jsonl(out_path, all_items)

    print(f"\n=== BUILT {out_path} ({len(all_items)} items) ===", flush=True)
    print("  Pillars:", dict(Counter(r["pillar"] for r in all_items)), flush=True)
    print("  Blocks: ", dict(Counter(r["num_blocks"] for r in all_items)), flush=True)
    print(f"  Avg approx tokens: {sum(r['approx_tokens'] for r in all_items)/max(1, len(all_items)):.1f}", flush=True)
    print(f"  Max approx tokens: {max(r['approx_tokens'] for r in all_items)}", flush=True)
    print(f"  Overlaps={overlaps} | GoldMissing(QA)={missing_gold}", flush=True)
    assert len(all_items) == 600, f"Expected 600 items, got {len(all_items)}"
    assert overlaps == 0, f"Found {overlaps} overlapping hashes!"
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid HF datasets streaming background thread hang on interpreter teardown
    os._exit(0)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Build 900 strictly disjoint 6-to-10-block hard training items for #3 SpliceMem v2 scale-up
targeting every remaining gap from the 250-item held-out diagnosis:
  - 300 NEW real_musique_multihop         (6, 8, 10 blocks; bdsaglam/musique train split)
  - 200 NEW real_hotpot_multihop          (8, 10 blocks; hotpotqa/hotpot_qa distractor train split)
  - 200 NEW order_free_temporal_conflict  (8, 10 blocks; 4-5 scattered timestamp versions!)
  - 200 NEW multi_hop_ledger_agg          (8, 10 blocks; 3-4 hop distributed sums/maxes)

Enforces STRICT zero SHA-256 q_hash overlap against train_raw.jsonl, dev_fast.jsonl, AND heldout_real.jsonl!

Run via: uv run --no-project --with datasets python3 scripts/data/build_splicemem_v2_extra.py
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Set

from datasets import load_dataset

# Import shared helpers cleanly from sibling build_splicemem_datasets.py
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from build_splicemem_datasets import (  # noqa: E402
    ENTITIES,
    OUT_DIR,
    approx_tok_count,
    build_ledger_agg,
    filler,
    question_hash,
    write_jsonl,
)


def load_forbidden_hashes() -> Set[str]:
    forbidden: Set[str] = set()
    for fn in ("train_raw.jsonl", "dev_fast.jsonl", "heldout_real.jsonl"):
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


def build_hotpot_disjoint(
    count: int, seed: int, num_blocks_choices: List[int], forbidden: Set[str]
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train", streaming=True)
    items: List[Dict[str, Any]] = []
    seen_q: Set[str] = set(forbidden)
    extra_paras: List[str] = []

    for row in ds:
        if len(items) >= count:
            break
        q = (row.get("question") or "").strip()
        ans = (row.get("answer") or "").strip()
        if not q or not ans or len(ans) > 60 or ans.lower() in {"yes", "no"}:
            continue
        qh = question_hash(q)
        if qh in seen_q:
            # Still harvest distractor paragraphs for realistic padding
            ctx = row.get("context") or {}
            titles = ctx.get("title") or []
            sents_list = ctx.get("sentences") or []
            supp_titles = set((row.get("supporting_facts") or {}).get("title") or [])
            for t, sents in zip(titles, sents_list):
                if t not in supp_titles and len(extra_paras) < 600:
                    extra_paras.append(f"[{t}]\n" + " ".join(sents))
            continue

        ctx = row.get("context") or {}
        titles = ctx.get("title") or []
        sents_list = ctx.get("sentences") or []
        supp_titles = set((row.get("supporting_facts") or {}).get("title") or [])
        if len(titles) < 6 or len(supp_titles) < 2:
            continue

        supp_docs, dist_docs = [], []
        for t, sents in zip(titles, sents_list):
            doc_txt = f"[{t}]\n" + " ".join(sents)
            if t in supp_titles:
                supp_docs.append(doc_txt)
            else:
                dist_docs.append(doc_txt)
                if len(extra_paras) < 600:
                    extra_paras.append(doc_txt)
        if len(supp_docs) < 2 or len(extra_paras) < 30:
            continue

        nb = rng.choice(num_blocks_choices)
        block_buckets: List[List[str]] = [[] for _ in range(nb)]
        supp_slots = rng.sample(range(nb), min(nb, len(supp_docs)))
        for idx_s, doc in enumerate(supp_docs):
            block_buckets[supp_slots[idx_s % len(supp_slots)]].append(doc)
        rng.shuffle(dist_docs)
        for idx_d, doc in enumerate(dist_docs):
            block_buckets[idx_d % nb].append(doc)

        blocks = []
        for b_i, docs in enumerate(block_buckets):
            rng.shuffle(docs)
            txt = "\n\n".join(docs)
            guard = 0
            while len(txt.split()) < 430 and guard < 8:
                cand = rng.choice(extra_paras)
                if cand[:30] not in txt:
                    txt += "\n\n" + cand
                guard += 1
            blocks.append(f"=== MEMORY BLOCK {b_i} ===\n{txt}\n")

        seen_q.add(qh)
        q_full = f"{q} Reply with ONLY the concise exact answer inside \\boxed{{...}}."
        items.append({
            "id": f"hotpot_v2_{len(items):04d}",
            "pillar": "real_hotpot_multihop",
            "blocks": blocks,
            "question": q_full,
            "gold": ans,
            "verifier_type": "qa_norm",
            "num_blocks": nb,
            "approx_tokens": approx_tok_count(blocks, q_full),
            "q_hash": qh,
        })
    return items


def build_musique_disjoint(
    count: int, seed: int, num_blocks_choices: List[int], forbidden: Set[str]
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    ds = load_dataset("bdsaglam/musique", split="train", streaming=True)
    items: List[Dict[str, Any]] = []
    seen_q: Set[str] = set(forbidden)
    extra_paras: List[str] = []

    for row in ds:
        if len(items) >= count:
            break
        if not row.get("answerable", True):
            continue
        q = (row.get("question") or "").strip()
        ans = (row.get("answer") or "").strip()
        if not q or not ans or len(ans) > 60:
            continue
        qh = question_hash(q)
        paras = row.get("paragraphs") or []
        if qh in seen_q:
            for p in paras:
                if not p.get("is_supporting") and len(extra_paras) < 600:
                    t = (p.get("title") or "Article").strip()
                    tx = (p.get("paragraph_text") or "").strip()
                    if tx:
                        extra_paras.append(f"[{t}]\n{tx}")
            continue

        supp_docs, dist_docs = [], []
        for p in paras:
            title = (p.get("title") or "Article").strip()
            text = (p.get("paragraph_text") or "").strip()
            if not text:
                continue
            doc_txt = f"[{title}]\n{text}"
            if p.get("is_supporting"):
                supp_docs.append(doc_txt)
            else:
                dist_docs.append(doc_txt)
                if len(extra_paras) < 600:
                    extra_paras.append(doc_txt)
        if len(supp_docs) < 2 or len(dist_docs) < 4:
            continue

        nb = rng.choice(num_blocks_choices)
        block_buckets: List[List[str]] = [[] for _ in range(nb)]
        supp_slots = rng.sample(range(nb), min(nb, len(supp_docs)))
        for idx_s, doc in enumerate(supp_docs):
            block_buckets[supp_slots[idx_s % len(supp_slots)]].append(doc)
        rng.shuffle(dist_docs)
        for idx_d, doc in enumerate(dist_docs):
            block_buckets[idx_d % nb].append(doc)

        blocks = []
        for b_i, docs in enumerate(block_buckets):
            rng.shuffle(docs)
            txt = "\n\n".join(docs)
            guard = 0
            while len(txt.split()) < 430 and guard < 6 and extra_paras:
                cand = rng.choice(extra_paras)
                if cand[:30] not in txt:
                    txt += "\n\n" + cand
                guard += 1
            blocks.append(f"=== MEMORY BLOCK {b_i} ===\n{txt}\n")

        seen_q.add(qh)
        q_full = f"{q} Reply with ONLY the concise exact answer inside \\boxed{{...}}."
        items.append({
            "id": f"musique_v2_{len(items):04d}",
            "pillar": "real_musique_multihop",
            "blocks": blocks,
            "question": q_full,
            "gold": ans,
            "aliases": row.get("answer_aliases") or [],
            "verifier_type": "qa_norm",
            "num_blocks": nb,
            "approx_tokens": approx_tok_count(blocks, q_full),
            "q_hash": qh,
        })
    return items


def build_temporal_hard(
    prefix_tag: str, count: int, seed: int, num_blocks_choices: List[int], forbidden: Set[str]
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    metrics = [
        ("rate limit", "req/s"),
        ("retry timeout", "ms"),
        ("max batch size", "items"),
        ("checkpoint TTL", "hours"),
    ]
    i = 0
    while len(items) < count:
        i += 1
        nb = rng.choice(num_blocks_choices)
        ents = rng.sample(ENTITIES, 10)
        target = f"Svc-{ents[0]}-{rng.randint(100, 999)}"
        distractors = [f"Svc-{e}-{rng.randint(100, 999)}" for e in ents[1:]]
        metric, unit = rng.choice(metrics)

        n_versions = rng.choice([4, 5])
        slots = rng.sample(range(nb), n_versions)
        dates = sorted({
            f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
            for _ in range(n_versions + 10)
        })
        chosen_dates = dates[:n_versions]
        while len(chosen_dates) < n_versions:
            chosen_dates.append(f"2026-12-{10 + len(chosen_dates):02d}")
        vals = rng.sample(range(120, 980), n_versions)
        gold = str(vals[-1])

        blocks = []
        for b in range(nb):
            head = filler(rng, b, rng.randint(135, 210))
            tail = filler(rng, b + 80, rng.randint(135, 210))
            if b in slots:
                k = slots.index(b)
                fact = f"\n[POLICY {chosen_dates[k]}] {metric.title()} for {target} set to {vals[k]} {unit}.\n"
            else:
                d_ent = distractors[b % len(distractors)]
                d_date = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
                fact = f"\n[POLICY {d_date}] {metric.title()} for {d_ent} set to {rng.randint(120, 980)} {unit}.\n"
            blocks.append(f"=== MEMORY BLOCK {b} ===\n{head}{fact}{tail}\n")

        q_full = f"What is the MOST RECENT (latest date) {metric} for {target}? Reply with ONLY the exact integer inside \\boxed{{...}}."
        qh = question_hash(q_full + gold)
        if qh in forbidden:
            continue
        forbidden.add(qh)
        items.append({
            "id": f"temp_{prefix_tag}_{len(items):04d}",
            "pillar": "order_free_temporal_conflict",
            "blocks": blocks,
            "question": q_full,
            "gold": gold,
            "verifier_type": "exact_int",
            "num_blocks": nb,
            "approx_tokens": approx_tok_count(blocks, q_full),
            "q_hash": qh,
        })
    return items


def main() -> None:
    forbidden = load_forbidden_hashes()
    print(f"Loaded {len(forbidden)} forbidden hashes from v1 train/dev/heldout.", flush=True)

    musique = build_musique_disjoint(300, seed=7703, num_blocks_choices=[6, 8, 10], forbidden=forbidden)
    hotpot = build_hotpot_disjoint(200, seed=7704, num_blocks_choices=[8, 10], forbidden=forbidden)
    temp = build_temporal_hard("v2", 200, seed=7701, num_blocks_choices=[8, 10], forbidden=forbidden)
    ledger_raw = build_ledger_agg("v2", 210, seed=7702, num_blocks_choices=[8, 10])
    ledger = [r for r in ledger_raw if r["q_hash"] not in forbidden][:200]

    all_items = musique + hotpot + temp + ledger
    random.Random(7709).shuffle(all_items)

    # Strict verification: zero overlap vs dev_fast & heldout_real & train_raw, token floor, gold-in-blocks
    check_forbidden = load_forbidden_hashes()
    overlaps = sum(1 for r in all_items if r["q_hash"] in check_forbidden)
    short_items = sum(1 for r in all_items if r["approx_tokens"] < 2200)
    missing_gold = 0
    for r in all_items:
        if r["pillar"] in ("real_hotpot_multihop", "real_musique_multihop"):
            joined = " ".join(r["blocks"]).lower()
            cands = [r["gold"]] + list(r.get("aliases") or [])
            if not any(re.sub(r"\s+", " ", c.strip().lower()) in re.sub(r"\s+", " ", joined) for c in cands if c.strip()):
                missing_gold += 1

    out_path = OUT_DIR / "train_v2_extra_raw.jsonl"
    write_jsonl(out_path, all_items)

    print(f"\n=== BUILT {out_path} ({len(all_items)} items) ===")
    print("  Pillars:", dict(Counter(r["pillar"] for r in all_items)))
    print("  Blocks: ", dict(Counter(r["num_blocks"] for r in all_items)))
    print(f"  Avg approx tokens: {sum(r['approx_tokens'] for r in all_items)/max(1, len(all_items)):.1f}")
    print(f"  Overlaps={overlaps} | Short(<2200)={short_items} | GoldMissing(QA)={missing_gold}")
    assert len(all_items) >= 850, f"Too few items: {len(all_items)}"
    assert overlaps == 0, f"Found {overlaps} overlapping hashes!"
    assert short_items == 0, f"Found {short_items} items <2200 tokens!"


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Build 3 strictly disjoint, SHA-256 deduplicated datasets for #3 SpliceMem post-training & evaluation:
  - data/splicemem/train_raw.jsonl    (1,600 items across 5 non-toy pillars)
  - data/splicemem/dev_fast.jsonl     (80 items, 16/pillar)
  - data/splicemem/heldout_real.jsonl (250 items, 50/pillar, incl. OOD 8-block items)

5 Verifiable Pillars (ALL spanning 5-8 independent memory blocks, ~3,000-5,500 tokens > 2,048 sliding window!):
  1. real_hotpot_multihop          (ungated hotpotqa/hotpot_qa distractor split; train vs validation strictly split)
  2. real_musique_multihop         (ungated bdsaglam/musique answerable 2-4 hop chains; train vs validation split)
  3. multi_hop_ledger_agg          (hard 3-hop & 4-hop distributed sum/max/diff across 5-8 ledger blocks)
  4. order_free_temporal_conflict  (timestamped & semver policy updates across 5-8 blocks; order-free!)
  5. code_and_abstention           (70% multi-file Python constant/config resolution + 30% NOT_FOUND abstention)

Run via: uv run --no-project --with datasets python3 build_splicemem_datasets.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import re
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

from datasets import load_dataset

OUT_DIR = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data/splicemem")

# ---------------------------------------------------------------------------
# Dense realistic filler & code modules
# ---------------------------------------------------------------------------
ENTITIES = [
    "Cobalt", "Beryl", "Garnet", "Helix", "Iridium", "Jasper", "Kestrel", "Obsidian",
    "Quartz", "Zircon", "Amber", "Basalt", "Cinder", "Draco", "Flint", "Gneiss",
    "Halite", "Indigo", "Krypton", "Lapis", "Mica", "Nickel", "Onyx", "Pyrite",
    "Rhodium", "Slate", "Topaz", "Umber", "Vortex", "Wolfram", "Xenon", "Yttrium",
]

FILLER_TEMPLATES = [
    "Telemetry audit {id}: sensor bank {s} reported nominal rail {v:.2f}V across chassis bay {b}, thermal margin +{t}C, zero ECC faults over the 60m window.",
    "Dispatch note {id}: firmware checksum on controller {s} completed in {ms}ms; standby mirror {b} remained synchronized at epoch {ep}.",
    "Inventory log {id}: batch lot {lot} cleared optical inspection at depot {b}; ambient humidity {hum}%, barometer steady at {bar} hPa.",
    "Network trace {id}: fiber trunk {s} held {bw:.1f} Gbps across {hops} hops; retransmission ratio stayed under 0.00{r}%.",
    "Scheduler summary {id}: worker pool {b} processed {ms} queued jobs on node {s} with p99 latency {t}ms and zero dropped checkpoints.",
]


def filler(rng: random.Random, block_idx: int, approx_words: int = 210) -> str:
    sents = []
    words = 0
    while words < approx_words:
        s = rng.choice(FILLER_TEMPLATES).format(
            id=f"LOG-{block_idx}-{rng.randint(1000,9999)}",
            s=f"SYS-{rng.randint(10,99)}",
            v=rng.uniform(11.7, 12.3),
            b=rng.choice(["North-1", "East-4", "West-2", "South-7", "Core-3"]),
            t=rng.randint(7, 26),
            ms=rng.randint(110, 940),
            ep=rng.randint(400, 999),
            lot=f"L{rng.randint(100,999)}",
            hum=rng.randint(32, 58),
            bar=rng.randint(1005, 1024),
            bw=rng.uniform(38.0, 98.0),
            hops=rng.randint(2, 7),
            r=rng.randint(1, 9),
        )
        sents.append(s)
        words += len(s.split())
    return " ".join(sents)


def approx_tok_count(blocks: List[str], question: str) -> int:
    return int(round((sum(len(b.split()) for b in blocks) + len(question.split())) * 1.35))


def question_hash(q: str) -> str:
    norm = re.sub(r"\s+", " ", q.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Pillar 1: Real HotpotQA Multi-Hop (supporting paragraphs in SEPARATE blocks)
# ---------------------------------------------------------------------------
def build_hotpot(split_name: str, count: int, seed: int, num_blocks_choices: List[int]) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split_name, streaming=True)
    items: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()
    # Keep a rolling buffer of real distractor Wikipedia paragraphs so every block is ~550-800 tokens
    extra_paras: List[str] = []

    for row in ds:
        if len(items) >= count:
            break
        q = (row.get("question") or "").strip()
        ans = (row.get("answer") or "").strip()
        if not q or not ans or len(ans) > 60 or ans.lower() in {"yes", "no"}:
            # Skip binary yes/no for sharper non-chance signal
            continue
        qh = question_hash(q)
        if qh in seen_q:
            continue

        ctx = row.get("context") or {}
        titles = ctx.get("title") or []
        sents_list = ctx.get("sentences") or []
        supp_titles = set((row.get("supporting_facts") or {}).get("title") or [])
        if len(titles) < 6 or len(supp_titles) < 2:
            continue

        supp_docs = []
        dist_docs = []
        for t, sents in zip(titles, sents_list):
            doc_txt = f"[{t}]\n" + " ".join(sents)
            if t in supp_titles:
                supp_docs.append(doc_txt)
            else:
                dist_docs.append(doc_txt)
                if len(extra_paras) < 400:
                    extra_paras.append(doc_txt)
        if len(supp_docs) < 2 or len(extra_paras) < 20:
            continue

        nb = rng.choice(num_blocks_choices)
        block_buckets: List[List[str]] = [[] for _ in range(nb)]
        # Place supporting docs into STRICTLY DIFFERENT blocks!
        supp_slots = rng.sample(range(nb), min(nb, len(supp_docs)))
        for idx_s, doc in enumerate(supp_docs):
            block_buckets[supp_slots[idx_s % len(supp_slots)]].append(doc)
        # Distribute distractors across all blocks
        rng.shuffle(dist_docs)
        for idx_d, doc in enumerate(dist_docs):
            block_buckets[idx_d % nb].append(doc)
        # Top up each block with real Wikipedia distractor paragraphs to ~480-650 words (~650-850 tokens)
        blocks = []
        for b_i, docs in enumerate(block_buckets):
            rng.shuffle(docs)
            txt = "\n\n".join(docs)
            guard = 0
            while len(txt.split()) < 480 and guard < 8:
                cand = rng.choice(extra_paras)
                if cand[:30] not in txt:
                    txt += "\n\n" + cand
                guard += 1
            blocks.append(f"=== MEMORY BLOCK {b_i} ===\n{txt}\n")

        seen_q.add(qh)
        q_full = f"{q} Reply with ONLY the concise exact answer inside \\boxed{{...}}."
        items.append({
            "id": f"hotpot_{split_name[:3]}_{len(items):04d}",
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


# ---------------------------------------------------------------------------
# Pillar 2: Real MuSiQue 2-4 Hop Chains (supporting paragraphs in SEPARATE blocks)
# ---------------------------------------------------------------------------
def build_musique(split_name: str, count: int, seed: int, num_blocks_choices: List[int]) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    ds = load_dataset("bdsaglam/musique", split=split_name, streaming=True)
    items: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()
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
        if qh in seen_q:
            continue

        paras = row.get("paragraphs") or []
        supp_docs = []
        dist_docs = []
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
                if len(extra_paras) < 400:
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
            while len(txt.split()) < 480 and guard < 6 and extra_paras:
                cand = rng.choice(extra_paras)
                if cand[:30] not in txt:
                    txt += "\n\n" + cand
                guard += 1
            blocks.append(f"=== MEMORY BLOCK {b_i} ===\n{txt}\n")

        seen_q.add(qh)
        q_full = f"{q} Reply with ONLY the concise exact answer inside \\boxed{{...}}."
        items.append({
            "id": f"musique_{split_name[:3]}_{len(items):04d}",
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


# ---------------------------------------------------------------------------
# Pillar 3: Hard 3-Hop & 4-Hop Distributed Ledger Aggregation
# ---------------------------------------------------------------------------
def build_ledger_agg(prefix_tag: str, count: int, seed: int, num_blocks_choices: List[int]) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    sites_pool = ["Site-East", "Site-West", "Site-North", "Site-South", "Site-Core"]
    resources = [("GPUs", "allocated"), ("TB of NVMe", "provisioned"), ("rack units", "reserved"), ("power kW", "budgeted")]

    for i in range(count):
        nb = rng.choice(num_blocks_choices)
        hops = 4 if (i % 2 == 1 and nb >= 6) else 3
        ents = rng.sample(ENTITIES, 8)
        target = f"{ents[0]}-{rng.randint(10, 99)}"
        distractors = [f"{e}-{rng.randint(10, 99)}" for e in ents[1:]]
        sites = rng.sample(sites_pool, hops)
        res_name, verb = rng.choice(resources)
        vals = [rng.randint(12, 89) for _ in range(hops)]
        slots = rng.sample(range(nb), hops)

        op = rng.choice(["sum", "sum", "max"])
        blocks = []
        for b in range(nb):
            w_head = rng.randint(140, 260)
            w_tail = rng.randint(140, 260)
            head = filler(rng, b, w_head)
            tail = filler(rng, b + 50, w_tail)
            if b in slots:
                k = slots.index(b)
                fact = f"\n[LEDGER-{sites[k]}] Cluster {target} {verb} {vals[k]} {res_name}.\n"
            else:
                d_ent = distractors[b % len(distractors)]
                d_site = rng.choice(sites_pool)
                fact = f"\n[LEDGER-{d_site}] Cluster {d_ent} {verb} {rng.randint(12, 89)} {res_name}.\n"
            blocks.append(f"=== MEMORY BLOCK {b} ===\n{head}{fact}{tail}\n")

        sites_str = ", ".join(sites[:-1]) + f", and {sites[-1]}"
        if op == "sum":
            gold = str(sum(vals))
            q_full = f"Sum the total {res_name} {verb} to Cluster {target} across {sites_str}. Reply with ONLY the exact integer inside \\boxed{{...}}."
        else:
            gold = str(max(vals))
            q_full = f"Find the MAXIMUM {res_name} {verb} to Cluster {target} across {sites_str}. Reply with ONLY the exact integer inside \\boxed{{...}}."

        items.append({
            "id": f"ledger_{prefix_tag}_{i:04d}",
            "pillar": "multi_hop_ledger_agg",
            "blocks": blocks,
            "question": q_full,
            "gold": gold,
            "verifier_type": "exact_int",
            "num_blocks": nb,
            "approx_tokens": approx_tok_count(blocks, q_full),
            "q_hash": question_hash(q_full + gold),
        })
    return items


# ---------------------------------------------------------------------------
# Pillar 4: Order-Free Temporal & Semver Conflict Resolution
# ---------------------------------------------------------------------------
def build_temporal_conflict(prefix_tag: str, count: int, seed: int, num_blocks_choices: List[int]) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    metrics = [
        ("rate limit", "req/s"),
        ("retry timeout", "ms"),
        ("max batch size", "items"),
        ("checkpoint TTL", "hours"),
    ]
    for i in range(count):
        nb = rng.choice(num_blocks_choices)
        ents = rng.sample(ENTITIES, 8)
        target = f"Svc-{ents[0]}-{rng.randint(10, 99)}"
        distractors = [f"Svc-{e}-{rng.randint(10, 99)}" for e in ents[1:]]
        metric, unit = rng.choice(metrics)

        n_versions = 3 if nb >= 6 else 2
        slots = rng.sample(range(nb), n_versions)
        # Strictly ordered dates (randomly assigned to blocks so block order != chronological order!)
        dates = sorted([
            f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
            for _ in range(n_versions + 4)
        ])
        chosen_dates = sorted(list(dict.fromkeys(dates)))[:n_versions]
        while len(chosen_dates) < n_versions:
            chosen_dates.append(f"2026-12-{10 + len(chosen_dates):02d}")
        vals = rng.sample(range(120, 980), n_versions)
        gold = str(vals[-1])

        blocks = []
        for b in range(nb):
            head = filler(rng, b, rng.randint(150, 250))
            tail = filler(rng, b + 80, rng.randint(150, 250))
            if b in slots:
                k = slots.index(b)
                fact = f"\n[POLICY {chosen_dates[k]}] {metric.title()} for {target} set to {vals[k]} {unit}.\n"
            else:
                d_ent = distractors[b % len(distractors)]
                d_date = f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
                fact = f"\n[POLICY {d_date}] {metric.title()} for {d_ent} set to {rng.randint(120, 980)} {unit}.\n"
            blocks.append(f"=== MEMORY BLOCK {b} ===\n{head}{fact}{tail}\n")

        q_full = f"What is the MOST RECENT (latest date) {metric} for {target}? Reply with ONLY the exact integer inside \\boxed{{...}}."
        items.append({
            "id": f"temp_{prefix_tag}_{i:04d}",
            "pillar": "order_free_temporal_conflict",
            "blocks": blocks,
            "question": q_full,
            "gold": gold,
            "verifier_type": "exact_int",
            "num_blocks": nb,
            "approx_tokens": approx_tok_count(blocks, q_full),
            "q_hash": question_hash(q_full + gold),
        })
    return items


# ---------------------------------------------------------------------------
# Pillar 5: Multi-File Python Config Resolution (70%) + Absent Abstention (30%)
# ---------------------------------------------------------------------------
def build_code_and_abstention(prefix_tag: str, count: int, seed: int, num_blocks_choices: List[int]) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    n_absent = int(round(count * 0.30))
    n_code = count - n_absent

    for i in range(n_code):
        nb = rng.choice(num_blocks_choices)
        ents = rng.sample(ENTITIES, 8)
        svc = ents[0].lower()
        base_val = rng.randint(10, 60)
        mult = rng.randint(2, 5)
        offset = rng.randint(5, 35)
        gold = str(base_val * mult + offset)
        slots = rng.sample(range(nb), 3)

        blocks = []
        for b in range(nb):
            head = filler(rng, b, rng.randint(140, 220))
            tail = filler(rng, b + 120, rng.randint(140, 220))
            if b == slots[0]:
                code = f"\n```python\n# file: {svc}_base.py\nBASE_QUOTA_{svc.upper()} = {base_val}\n```\n"
            elif b == slots[1]:
                code = f"\n```python\n# file: {svc}_scale.py\nfrom {svc}_base import BASE_QUOTA_{svc.upper()}\nSCALED_{svc.upper()} = BASE_QUOTA_{svc.upper()} * {mult}\n```\n"
            elif b == slots[2]:
                code = f"\n```python\n# file: {svc}_final.py\nfrom {svc}_scale import SCALED_{svc.upper()}\nFINAL_LIMIT_{svc.upper()} = SCALED_{svc.upper()} + {offset}\n```\n"
            else:
                d_svc = ents[1 + (b % 7)].lower()
                code = f"\n```python\n# file: {d_svc}_cfg.py\nFINAL_LIMIT_{d_svc.upper()} = {rng.randint(20, 400)}\n```\n"
            blocks.append(f"=== MEMORY BLOCK {b} ===\n{head}{code}{tail}\n")

        q_full = f"Compute the exact integer value of FINAL_LIMIT_{svc.upper()} from the Python modules across the memory blocks. Reply with ONLY the integer inside \\boxed{{...}}."
        items.append({
            "id": f"code_{prefix_tag}_{i:04d}",
            "pillar": "code_and_abstention",
            "blocks": blocks,
            "question": q_full,
            "gold": gold,
            "verifier_type": "exact_int",
            "num_blocks": nb,
            "approx_tokens": approx_tok_count(blocks, q_full),
            "q_hash": question_hash(q_full + gold),
        })

    for j in range(n_absent):
        nb = rng.choice(num_blocks_choices)
        ents = rng.sample(ENTITIES, 9)
        missing_ent = f"{ents[0]}-{rng.randint(100, 999)}"
        present_ents = [f"{e}-{rng.randint(100, 999)}" for e in ents[1:]]
        blocks = []
        for b in range(nb):
            head = filler(rng, b, rng.randint(160, 240))
            tail = filler(rng, b + 150, rng.randint(160, 240))
            fact = f"\n[ACTIVE RECORD] Verification Vault Code for Project {present_ents[b % len(present_ents)]} is {rng.randint(1000, 9999)}.\n"
            blocks.append(f"=== MEMORY BLOCK {b} ===\n{head}{fact}{tail}\n")
        q_full = (
            f"What is the Verification Vault Code for Project {missing_ent}? "
            f"If Project {missing_ent} is NOT present in any memory block, reply with ONLY \\boxed{{NOT_FOUND}}."
        )
        items.append({
            "id": f"absent_{prefix_tag}_{j:04d}",
            "pillar": "code_and_abstention",
            "blocks": blocks,
            "question": q_full,
            "gold": "NOT_FOUND",
            "verifier_type": "abstention",
            "num_blocks": nb,
            "approx_tokens": approx_tok_count(blocks, q_full),
            "q_hash": question_hash(q_full),
        })

    return items


def write_jsonl(path: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    print("Building 5-pillar non-toy #3 SpliceMem datasets (strictly disjoint train / dev / heldout)...", flush=True)

    # Train: 1,600 items (320 per pillar), 5-7 blocks
    train_hotpot = build_hotpot("train", 320, seed=101, num_blocks_choices=[5, 6])
    train_musique = build_musique("train", 320, seed=102, num_blocks_choices=[5, 6, 7])
    train_ledger = build_ledger_agg("tr", 320, seed=103, num_blocks_choices=[5, 6, 7])
    train_temp = build_temporal_conflict("tr", 320, seed=104, num_blocks_choices=[5, 6, 7])
    train_code = build_code_and_abstention("tr", 320, seed=105, num_blocks_choices=[5, 6])
    train_all = train_hotpot + train_musique + train_ledger + train_temp + train_code
    random.Random(2026).shuffle(train_all)

    # Dev + Heldout from validation splits / distinct seeds (incl. OOD 8-block items in heldout!)
    val_hotpot = build_hotpot("validation", 66, seed=201, num_blocks_choices=[5, 6, 8])
    val_musique = build_musique("validation", 66, seed=202, num_blocks_choices=[5, 6, 8])
    dev_ledger = build_ledger_agg("dev", 16, seed=203, num_blocks_choices=[5, 6])
    ho_ledger = build_ledger_agg("ho", 50, seed=303, num_blocks_choices=[5, 6, 8])
    dev_temp = build_temporal_conflict("dev", 16, seed=204, num_blocks_choices=[5, 6])
    ho_temp = build_temporal_conflict("ho", 50, seed=304, num_blocks_choices=[5, 6, 8])
    dev_code = build_code_and_abstention("dev", 16, seed=205, num_blocks_choices=[5, 6])
    ho_code = build_code_and_abstention("ho", 50, seed=305, num_blocks_choices=[5, 6, 8])

    dev_all = val_hotpot[:16] + val_musique[:16] + dev_ledger + dev_temp + dev_code
    heldout_all = val_hotpot[16:66] + val_musique[16:66] + ho_ledger + ho_temp + ho_code

    # Enforce strict zero overlap across splits via q_hash
    dev_hashes = {r["q_hash"] for r in dev_all}
    ho_hashes = {r["q_hash"] for r in heldout_all}
    assert len(dev_hashes & ho_hashes) == 0, "Overlap between dev and heldout!"
    train_clean = [r for r in train_all if r["q_hash"] not in dev_hashes and r["q_hash"] not in ho_hashes]
    dropped = len(train_all) - len(train_clean)

    write_jsonl(OUT_DIR / "train_raw.jsonl", train_clean)
    write_jsonl(OUT_DIR / "dev_fast.jsonl", dev_all)
    write_jsonl(OUT_DIR / "heldout_real.jsonl", heldout_all)

    print("\n=== #3 SPLICEMEM 5-PILLAR DATASETS BUILT ===", flush=True)
    for name, rows in [("train_raw", train_clean), ("dev_fast", dev_all), ("heldout_real", heldout_all)]:
        avg_toks = round(sum(r["approx_tokens"] for r in rows) / max(1, len(rows)), 1)
        avg_blks = round(sum(r["num_blocks"] for r in rows) / max(1, len(rows)), 2)
        print(f"  {name:14s}: {len(rows):4d} items | avg_blocks={avg_blks} | avg_approx_tokens={avg_toks} | {dict(Counter(r['pillar'] for r in rows))}")
    print(f"  Zero overlap verified (dropped {dropped} train collisions).", flush=True)


if __name__ == "__main__":
    main()

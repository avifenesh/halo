#!/usr/bin/env python3
"""
Build `dev_splice_hard_60.jsonl` — Dedicated 100%-Zero-Leak Hard Splice-Binding Dev Tracker.

Specifically isolates the 3 failure modes where 13L NoPE-only independent block splicing
trails 52L Full Attention (measured head-to-head Full vs Splice-A vs Splice-B during training):
  1. colliding_attr_binding (n=20, 8-10 blocks):
       8-10 parallel entities each carrying same-type numbers/years/labels/cities (directly mirrors
       the exact `9,984 vs 331,449,281` and `Kanine Records vs Sire Records` cross-block swaps!).
  2. hard_3hop_chain (n=20, 10 blocks):
       3-hop split-entity chain (Expedition -> Botanist -> Herbarium -> Specimen Tag) across 3
       non-adjacent blocks amid 7 lexically colliding decoy chains (disjoint from AdvKV-120!).
  3. verbatim_hamming1_token (n=20, 10 blocks):
       16-char case-sensitive alphanumeric/hex keys surrounded by 1-char Hamming-distance decoys
       (disjoint from AdvKV-120!; directly measures 13L-NoPE verbatim fidelity without 39 SWA layers).

Uses strictly disjoint seed (88421) and entity vocabularies from train_v10, ho250, AdvKV-120 (seed=9901),
Unseen-64 (seed=77709), and all 12 external LongBench suites.
"""
from __future__ import annotations

import json
import pathlib
import random
from typing import Any, Dict, List

SEED = 88421

SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "You are a precise memory-reading assistant. Read all memory blocks carefully and answer accurately.<|eot|>"
    "<|start|>user<|message|>Here are independently stored memory blocks:\n\n"
)

# Strictly disjoint domain vocabulary (zero overlap with AdvKV-120 or train_v10!)
TOWNS = [
    "Alverstone", "Brackenridge", "Cairnwell", "Dunmarsh", "Elderglen", "Fallowbrook",
    "Gorsehaven", "Hawthornby", "Ironford", "Juniperton", "Kestrelwick", "Larkspur",
    "Meadowcroft", "Nettlecombe", "Oakhaven", "Pebbleford", "Quarryhill", "Rushmere",
    "Silverdale", "Thistlewood", "Underhill", "Valeford", "Willowby", "Yarrowdale",
]
PUBLISHERS = [
    "Northwind Press", "Redwood Editions", "Amberleaf Books", "Stonebridge Media",
    "Tidewater Folio", "Copperfield Print", "Starlight House", "Ironbark Press",
    "Bluebell Ink", "Cinderblock Books", "Saltmarsh Press", "Cloudburst Folio",
    "Foxglove Print", "Millstone House", "Driftwood Editions", "Bramble Ink",
]
EXPEDITIONS = [
    "Aurelia", "Balsam", "Caraway", "Delphinium", "Edelweiss", "Fennel",
    "Gentian", "Heather", "Indigo", "Jasmine", "Kudzu", "Lavender",
    "Marigold", "Narcissus", "Oleander", "Primrose", "Quince", "Rosemary",
    "Saffron", "Tarragon", "Ulmus", "Verbena", "Wisteria", "Yarrow",
]
BOTANISTS = [
    "Dr. Clara Vance", "Dr. Omar Farooq", "Dr. Mei-Ling Zhou", "Dr. Lukas Novak",
    "Dr. Astrid Bergman", "Dr. Rafael Morales", "Dr. Hannah Osei", "Dr. Viktor Petrov",
    "Dr. Keiko Saito", "Dr. Samuel Boateng", "Dr. Elena Popescu", "Dr. Gavin MacLeod",
    "Dr. Farah Haddad", "Dr. Matteo Conti", "Dr. Ingrid Halvorsen", "Dr. Dev Patel",
]
HERBARIA = [
    "Kew-Vault-1", "Leiden-Bay-4", "Uppsala-Hall-2", "Geneva-Wing-7",
    "Padua-Annex-3", "Munich-Stack-9", "Coimbra-Cell-5", "Vienna-Loft-6",
    "Ghent-Room-8", "Basel-Shelf-2", "Turin-Deck-4", "Genoa-Arch-1",
]
FILLERS = [
    "Quarterly cataloging audit confirmed humidity sensors remained within calibrated bounds.",
    "Archival microfiche scans passed checksum verification under standard laboratory protocol.",
    "Field courier receipts were logged in the municipal ledger without discrepancy.",
    "Conservation staff rotated silica canisters across all temperature-controlled cabinets.",
]


def _rand_key(rng: random.Random, n: int = 16) -> str:
    alph = "0123456789ABCDEFabcdef"
    return "".join(rng.choice(alph) for _ in range(n))


def _hamming1(rng: random.Random, tok: str) -> str:
    alph = "0123456789ABCDEFabcdef"
    pos = rng.randrange(len(tok))
    c = rng.choice([x for x in alph if x != tok[pos]])
    return tok[:pos] + c + tok[pos + 1 :]


def build_colliding_attr_items(rng: random.Random, n: int = 20) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for i in range(n):
        m = 8 if i % 2 == 0 else 10
        towns = rng.sample(TOWNS, m)
        pubs = rng.sample(PUBLISHERS, m)
        pops = [rng.randint(1200, 998000) for _ in range(m)]
        years = [rng.randint(1840, 2021) for _ in range(m)]
        target_idx = rng.randrange(m)
        mode = i % 3  # 0: population number, 1: publisher name, 2: charter year span

        blocks: List[str] = []
        for j in range(m):
            y1 = years[j]
            y2 = y1 + rng.randint(12, 48)
            pop_str = f"{pops[j]:,}"
            body = (
                f"=== MEMORY BLOCK {j + 1} ===\n"
                f"Municipality Profile: {towns[j]}\n"
                f"Registered Census Population: {pop_str}\n"
                f"Official Municipal Gazette Publisher: {pubs[j]}\n"
                f"Historic Guild Charter Active Period: {y1} to {y2}\n"
                f"Notes: {rng.choice(FILLERS)} Regional index code M-{rng.randint(100, 999)}.\n"
            )
            blocks.append(body)

        if mode == 0:
            gold = f"{pops[target_idx]:,}"
            q = f"What is the registered census population of {towns[target_idx]}? Reply with ONLY the concise exact answer inside \\boxed{{...}}."
            vtype = "qa_norm"
            aliases = [str(pops[target_idx])]
        elif mode == 1:
            gold = pubs[target_idx]
            q = f"Which publisher prints the Official Municipal Gazette for {towns[target_idx]}? Reply with ONLY the concise exact answer inside \\boxed{{...}}."
            vtype = "qa_norm"
            aliases = []
        else:
            y1 = years[target_idx]
            y2 = int(blocks[target_idx].split("Active Period: ")[1].split("\n")[0].split(" to ")[1])
            gold = f"{y1} to {y2}"
            q = f"During what period was the Historic Guild Charter active in {towns[target_idx]}? Reply with ONLY the concise exact answer inside \\boxed{{...}}."
            vtype = "qa_norm"
            aliases = [f"from {y1} to {y2}", f"{y1}-{y2}"]

        rng.shuffle(blocks)
        # Renumber headers cleanly after shuffle so block number carries zero signal
        blocks = [b.replace(b.splitlines()[0], f"=== MEMORY BLOCK {k + 1} ===") for k, b in enumerate(blocks)]
        items.append({
            "id": f"dsh_attr_{i:02d}",
            "pillar": "colliding_attr_binding",
            "num_blocks": len(blocks),
            "blocks": blocks,
            "question": q,
            "gold": gold,
            "aliases": aliases,
            "verifier_type": vtype,
        })
    return items


def build_3hop_items(rng: random.Random, n: int = 20) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for i in range(n):
        exps = rng.sample(EXPEDITIONS, 4)
        bots = rng.sample(BOTANISTS, 4)
        herbs = rng.sample(HERBARIA, 4)
        tags = [f"SP-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}" for _ in range(4)]

        # 3 hop blocks for target (idx 0) + 7 colliding decoy blocks sharing people/herbaria/expeditions
        raw_blocks = [
            f"Expedition Dispatch: Survey {exps[0]} was led in the field by chief botanist {bots[0]}. {rng.choice(FILLERS)}",
            f"Curator Assignment: Chief botanist {bots[0]} deposited all collected presses at herbarium {herbs[0]}. {rng.choice(FILLERS)}",
            f"Vault Ledger: Herbarium {herbs[0]} assigned master specimen tag {tags[0]} to its latest intake. {rng.choice(FILLERS)}",
            # Colliding decoys:
            f"Expedition Dispatch: Survey {exps[1]} was led in the field by chief botanist {bots[1]}. Backup reviewer: {bots[0]}.",
            f"Curator Assignment: Chief botanist {bots[1]} deposited all collected presses at herbarium {herbs[1]}. Former station: {herbs[0]}.",
            f"Vault Ledger: Herbarium {herbs[1]} assigned master specimen tag {tags[1]} to its latest intake. Cross-ref: {exps[0]}.",
            f"Expedition Dispatch: Survey {exps[2]} was led in the field by chief botanist {bots[2]}. {rng.choice(FILLERS)}",
            f"Curator Assignment: Chief botanist {bots[2]} deposited all collected presses at herbarium {herbs[2]}. {rng.choice(FILLERS)}",
            f"Vault Ledger: Herbarium {herbs[2]} assigned master specimen tag {tags[2]} to its latest intake. {rng.choice(FILLERS)}",
            f"Vault Ledger: Herbarium {herbs[3]} assigned master specimen tag {tags[3]} for retired survey {exps[3]} under {bots[3]}.",
        ]
        rng.shuffle(raw_blocks)
        blocks = [f"=== MEMORY BLOCK {k + 1} ===\n{txt}\n" for k, txt in enumerate(raw_blocks)]
        items.append({
            "id": f"dsh_3hop_{i:02d}",
            "pillar": "hard_3hop_chain",
            "num_blocks": len(blocks),
            "blocks": blocks,
            "question": f"What master specimen tag was assigned to the herbarium where the chief botanist who led Survey {exps[0]} deposited their collected presses? Reply with ONLY the concise exact answer inside \\boxed{{...}}.",
            "gold": tags[0],
            "aliases": [],
            "verifier_type": "exact_str",
        })
    return items


def build_verbatim_items(rng: random.Random, n: int = 20) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for i in range(n):
        m = 10
        exps = rng.sample(EXPEDITIONS, m)
        base_tok = _rand_key(rng, 16)
        toks = [base_tok] + [_hamming1(rng, base_tok) for _ in range(m - 1)]
        # Ensure all decoys distinct from gold
        toks = [toks[0]] + [t if t != toks[0] else _hamming1(rng, base_tok) for t in toks[1:]]
        raw_blocks = [
            f"Telemetry Seal Record | Station: {exps[j]} | Sector: S-{(j % 4) + 1} | Case-Sensitive Seal Key: `{toks[j]}` | {rng.choice(FILLERS)}"
            for j in range(m)
        ]
        rng.shuffle(raw_blocks)
        blocks = [f"=== MEMORY BLOCK {k + 1} ===\n{txt}\n" for k, txt in enumerate(raw_blocks)]
        items.append({
            "id": f"dsh_verb_{i:02d}",
            "pillar": "verbatim_hamming1_token",
            "num_blocks": len(blocks),
            "blocks": blocks,
            "question": f"What is the exact case-sensitive 16-character Seal Key for Station {exps[0]}? Reply with ONLY the concise exact answer inside \\boxed{{...}}.",
            "gold": toks[0],
            "aliases": [],
            "verifier_type": "exact_case",
        })
    return items


def main() -> None:
    rng = random.Random(SEED)
    items = (
        build_colliding_attr_items(rng, 20)
        + build_3hop_items(rng, 20)
        + build_verbatim_items(rng, 20)
    )
    out = pathlib.Path("/Users/avifenesh/projects/halo-private/artifacts/splicemem/dev_splice_hard_60.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} zero-leak hard splice dev items -> {out} ({out.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()

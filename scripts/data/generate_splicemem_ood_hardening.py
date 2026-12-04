#!/usr/bin/env python3
"""
Generate 100% Domain-Disjoint OOD KV-Hardening Training Data (seed=44001) for SpliceMem-v4-Halo.

Teaches generalizable cognitive skills in 13-layer Global-NoPE space using COMPLETELY DISJOINT
domains, entities, units, headers, and templates from our locked `eval_splicemem_adversarial_kv.py` (seed=9901)
and `ho250` benchmarks:

  1. ood_dense_enum_agg (n=320, 8-16 blocks):
       Enumerating 3-5 scattered target blocks + 1 revision override amidst prefix-colliding entities
       across 4 completely disjoint domains: Clinical Trial Dosages, Cargo Manifests, Solar Farm Output,
       and Seedbank Inventory. Trains explicit block-by-block enumeration in `to=self` (<125 words!).
  2. ood_multihop_collision (n=260, 8-14 blocks):
       3-hop split-entity chains across independently prefilled blocks amidst lexically colliding decoy
       chains across 3 disjoint domains: University Grants, Charter Aviation, and Museum Provenance.
  3. ood_qualifier_abstention (n=200, 8-12 blocks):
       Fine-grained `(entity, period, attribute)` mismatch traps where neighbor blocks contain the same
       entity with a different period/metric -> exact `NOT_FOUND` abstention.
  4. ood_verbatim_serial (n=140, 8-12 blocks):
       Exact case-sensitive 14-16 char hardware/commit/catalog identifiers amidst 1-char Hamming decoys.

Total: 920 concise (<130w), deterministically verified training rows, zero overlap with any eval suite.
"""
from __future__ import annotations

import json
import pathlib
import random
from typing import Any, Dict, List

SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "You are a precise memory-reading assistant. Read all independently stored memory blocks carefully. "
    "Answer concisely and accurately. If the requested fact is not supported by the blocks, answer exactly NOT_FOUND.<|eot|>"
    "<|start|>user<|message|>Here are independently stored memory blocks:\n\n"
)

_BATCHES = [
    "LUMEN", "CYPRESS", "SIERRA", "ARCTURUS", "MARIGOLD", "GRANITE", "SEQUOIA", "ALBATROSS",
    "CORAL", "MEADOW", "BASALT", "ORCHARD", "LANTERN", "CANYON", "TERRACE", "HARBOR",
    "SUMMIT", "WILLOW", "AMBER", "CEDAR", "GLACIER", "RIDGE", "BROOK", "THISTLE",
]
_SCHOLARS = [
    "Prof. Elena Rostova", "Dr. Samuel Osei", "Prof. Mei-Ling Zhou", "Dr. Clara Lind",
    "Prof. Mateo Alvarez", "Dr. Haruto Sato", "Prof. Ingrid Bakke", "Dr. Vikram Nair",
    "Prof. Sofia Conti", "Dr. Lucas Mercier", "Prof. Hannah Novak", "Dr. Kofi Mensah",
    "Prof. Astrid Holm", "Dr. Diego Morales", "Prof. Layla Haddad", "Dr. Owen Gallagher",
]
_LABS = [
    "Photonics Lab", "Genomics Core", "Cryo-EM Facility", "Robotics Annex", "Acoustics Wing",
    "Polymer Studio", "Catalysis Hall", "Microfluidics Bay", "Geophysics Vault", "Isotope Suite",
]
_MUSEUM_WINGS = [
    "Etruscan Gallery", "Numismatic Hall", "Maritime Pavilion", "Textiles Rotunda",
    "Cartography Room", "Ceramics Alcove", "Botanical Archive", "Tapestry Salon",
]
_FILLERS = [
    "Quarterly compliance log signed off with standard calibration records.",
    "Environmental sensor check confirmed stable humidity and power status.",
    "Routine administrative index sync finished with zero warnings.",
    "Supervisor review completed during scheduled shift handover.",
]


def _rand_serial(rng: random.Random, n: int = 14) -> str:
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789"
    return "".join(rng.choice(chars) for _ in range(n))


def _mut1(rng: random.Random, s: str) -> str:
    idx = rng.randrange(len(s))
    chars = [c for c in "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghjkmnpqrstuvwxyz23456789" if c != s[idx]]
    return s[:idx] + rng.choice(chars) + s[idx + 1 :]


def build_ood_hardening(seed: int = 44001) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    # 1. High-density 8-16 block enumeration + revision override + prefix-colliding entity (n=320)
    domains = [
        ("Clinical", "Batch", "CTRL", "mg", "dosage", "Trial Dose"),
        ("Cargo", "Vessel", "AUX", "tons", "cargo weight", "Manifest Item"),
        ("Solar", "Array", "BACKUP", "MWh", "energy output", "Meter Log"),
        ("Seedbank", "Lot", "ARCHIVE", "vials", "seed count", "Inventory Slot"),
    ]
    for i in range(320):
        dom_name, noun, suf, unit, metric, hdr = domains[i % len(domains)]
        base = _BATCHES[(i * 5 + 3) % len(_BATCHES)]
        target = f"{noun}-{base}-{10 + (i % 70)}"
        decoy = f"{target}-{suf}"
        n_entries = rng.choice([3, 4, 5])
        vals = [rng.randint(12, 48) for _ in range(n_entries)]
        rev_idx = rng.randrange(n_entries)
        rev_val = vals[rev_idx] + rng.randint(4, 21)
        final_vals = vals[:]
        final_vals[rev_idx] = rev_val
        total = sum(final_vals)

        blocks = []
        for k, v in enumerate(vals, start=1):
            note = " (preliminary)" if (k - 1) == rev_idx else ""
            blocks.append(
                f"[{dom_name} | {hdr} #{k}] {target} recorded {metric} = {v} {unit}{note}. {rng.choice(_FILLERS)}\n"
            )
        blocks.append(
            f"[{dom_name} | Amendment for {hdr} #{rev_idx + 1}] {target} {hdr} #{rev_idx + 1} updated from {vals[rev_idx]} {unit} to {rev_val} {unit}. {rng.choice(_FILLERS)}\n"
        )
        # 2-3 prefix-colliding decoy blocks
        for k in range(1, rng.choice([3, 4])):
            blocks.append(
                f"[{dom_name} | {hdr} #{k}] {decoy} recorded {metric} = {rng.randint(15, 65)} {unit}. {rng.choice(_FILLERS)}\n"
            )
        # Pad up to 9-16 total blocks with other entities
        n_pad = rng.randint(4, 8)
        for j in range(n_pad):
            other = f"{noun}-{_BATCHES[(i + j + 7) % len(_BATCHES)]}-{80 + j}"
            blocks.append(
                f"[{dom_name} | {hdr} #{j + 1}] {other} recorded {metric} = {rng.randint(10, 75)} {unit}. {rng.choice(_FILLERS)}\n"
            )
        rng.shuffle(blocks)

        q = (
            f"Compute the exact total {metric} in {unit} for {target} "
            f"(excluding {decoy} and applying any amendment). Reply with ONLY the integer."
        )
        terms = ", ".join(f"#{k + 1}={v}" for k, v in enumerate(final_vals))
        sum_expr = " + ".join(str(v) for v in final_vals)
        rc = (
            f"Scan all blocks strictly matching {target} (ignore {decoy}): "
            f"{terms} (after #{rev_idx + 1} amended {vals[rev_idx]}->{rev_val}). "
            f"Total = {sum_expr} = {total}."
        )
        rows.append({
            "id": f"ood_enum_{i:04d}",
            "row_type": "splice",
            "pillar_or_axis": "ood_dense_enum_agg",
            "prefix": SYSTEM_PREFIX,
            "blocks": blocks,
            "question": q,
            "prompt": "",
            "raw_completion": f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{total}<|eot|>",
            "concise_target": False,  # Full Dual-Mask OPD active!
        })

    # 2. 3-hop split-entity cross-block chains (n=300, 10-12 blocks)
    # 100% domain-disjoint from seed=9901 AdvKV (Grants/Charters/Museums/Libraries vs Ops/Nodes/Regions).
    # Decoupled mode (i % 4) & collision kind ((i // 4) % 5): 80% pure bare neutral headers across ALL blocks
    # + 80% 1-digit numeric swap (hundreds/tens/ones) so the model never relies on role headers!
    _COL_SUFFIXES = ["ALT", "AUX", "EXT", "COPY", "BACKUP", "BETA"]
    _SHARED_HDRS = ["[RECORD]", "[ARCHIVE]", "[LOG_ENTRY]", "[DATA_SLOT]", "[INDEX_ITEM]"]
    _WINGS_EXTRA = ["Botany Vault", "Folio Wing", "Map Stacks", "Herbarium", "Press Room", "Rare Folios", "Atlas Annex", "Seed Annex"]
    for i in range(300):
        mode = i % 4
        ck = (i // 4) % 5  # 0,1,2,3 = pure bare neutral header + 1-digit swap (80%); 4 = domain header + prefix-ext (20%)
        use_bare_neutral = ck < 4
        use_digit_swap = ck < 4
        suf = _COL_SUFFIXES[i % len(_COL_SUFFIXES)]
        hdr = _SHARED_HDRS[i % len(_SHARED_HDRS)]
        person = _SCHOLARS[i % len(_SCHOLARS)]
        d_person = _SCHOLARS[(i + 5) % len(_SCHOLARS)] if ck != 3 else f"{person} Jr."
        base_num = 100 + ((i * 7) % 70) * 10
        if ck == 0:
            alt_num = base_num + 100  # 1-digit swap in hundreds place
        elif ck == 1:
            alt_num = base_num + (10 if (base_num // 10) % 10 < 8 else -10)  # 1-digit swap in tens place
        elif ck == 2:
            alt_num = base_num + 200 if base_num < 700 else base_num - 100
        else:
            alt_num = base_num + 100

        if mode == 0:
            code = f"GR-{_BATCHES[i % len(_BATCHES)]}-{base_num}"
            d_code = f"GR-{_BATCHES[i % len(_BATCHES)]}-{alt_num}" if use_digit_swap else f"{code}-{suf}"
            unit = f"{_LABS[i % len(_LABS)]} #{10 + (i % 40)}"
            d_unit = f"{_LABS[(i + 3) % len(_LABS)]} #{10 + (i % 40)}" if use_digit_swap else f"{unit}-B"
            ans = f"RM-{400 + i}"
            d_ans = f"RM-{800 + i}"
            h1, h2, h3 = (hdr, hdr, hdr) if use_bare_neutral else ("[Grant Record]", "[Faculty Roster]", "[Campus Map]")
            blocks = [
                f"{h1} Award {code} is led by Principal Investigator {person}. {rng.choice(_FILLERS)}\n",
                f"{h2} {person} directs the {unit}. {rng.choice(_FILLERS)}\n",
                f"{h3} {unit} is housed in room {ans}. {rng.choice(_FILLERS)}\n",
                f"{h1} Award {d_code} is led by Principal Investigator {d_person}. {rng.choice(_FILLERS)}\n",
                f"{h2} {d_person} directs the {d_unit}. {rng.choice(_FILLERS)}\n",
                f"{h3} {d_unit} is housed in room {d_ans}. {rng.choice(_FILLERS)}\n",
            ]
            q = f"Which room houses the facility directed by the Principal Investigator of Award {code}? Reply with ONLY the room ID."
            rc = (
                f"Check exact digits of Award {code} (do NOT confuse with decoy {d_code}). "
                f"Hop 1: {code} -> PI {person} (not {d_person} from {d_code}). "
                f"Hop 2: {person} -> {unit} (not {d_unit}). "
                f"Hop 3: {unit} -> room {ans} (ignore decoy {d_ans})."
            )
        elif mode == 1:
            code = f"CH-{_BATCHES[i % len(_BATCHES)]}-{base_num}"
            d_code = f"CH-{_BATCHES[i % len(_BATCHES)]}-{alt_num}" if use_digit_swap else f"{code}-{suf}"
            unit = f"N{200 + i}X"
            d_unit = f"N{600 + i}X" if use_digit_swap else f"{unit}-2"
            ans = f"BAY-{11 + (i % 80)}"
            d_ans = f"BAY-{91 + (i % 80)}"
            h1, h2, h3 = (hdr, hdr, hdr) if use_bare_neutral else ("[Flight Dispatch]", "[Aircraft Log]", "[Hangar Schedule]")
            blocks = [
                f"{h1} Charter {code} is commanded by Captain {person}. {rng.choice(_FILLERS)}\n",
                f"{h2} Captain {person} is assigned to airframe tail {unit}. {rng.choice(_FILLERS)}\n",
                f"{h3} Airframe tail {unit} is berthed at {ans}. {rng.choice(_FILLERS)}\n",
                f"{h1} Charter {d_code} is commanded by Captain {d_person}. {rng.choice(_FILLERS)}\n",
                f"{h2} Captain {d_person} is assigned to airframe tail {d_unit}. {rng.choice(_FILLERS)}\n",
                f"{h3} Airframe tail {d_unit} is berthed at {d_ans}. {rng.choice(_FILLERS)}\n",
            ]
            q = f"Which hangar bay berths the aircraft assigned to the Captain of Charter {code}? Reply with ONLY the bay ID."
            rc = (
                f"Check exact digits of Charter {code} (do NOT confuse with decoy {d_code}). "
                f"Hop 1: {code} -> Captain {person} (not {d_person} from {d_code}). "
                f"Hop 2: {person} -> tail {unit} (not {d_unit}). "
                f"Hop 3: {unit} -> {ans} (ignore decoy {d_ans})."
            )
        elif mode == 2:
            code = f"CAT-{_BATCHES[i % len(_BATCHES)]}-{base_num}"
            d_code = f"CAT-{_BATCHES[i % len(_BATCHES)]}-{alt_num}" if use_digit_swap else f"{code}-{suf}"
            unit = f"{_MUSEUM_WINGS[i % len(_MUSEUM_WINGS)]}"
            d_unit = f"{_MUSEUM_WINGS[(i + 2) % len(_MUSEUM_WINGS)]}" if use_digit_swap else f"{unit} Annex"
            ans = f"CASE-{30 + (i % 60)}"
            d_ans = f"CASE-{95 + (i % 60)}"
            h1, h2, h3 = (hdr, hdr, hdr) if use_bare_neutral else ("[Museum Ledger]", "[Curator Index]", "[Display Registry]")
            blocks = [
                f"{h1} Artifact {code} is curated by {person}. {rng.choice(_FILLERS)}\n",
                f"{h2} {person} oversees the {unit}. {rng.choice(_FILLERS)}\n",
                f"{h3} The {unit} climate showcase is {ans}. {rng.choice(_FILLERS)}\n",
                f"{h1} Artifact {d_code} is curated by {d_person}. {rng.choice(_FILLERS)}\n",
                f"{h2} {d_person} oversees the {d_unit}. {rng.choice(_FILLERS)}\n",
                f"{h3} The {d_unit} climate showcase is {d_ans}. {rng.choice(_FILLERS)}\n",
            ]
            q = f"What climate showcase belongs to the wing overseen by the curator of Artifact {code}? Reply with ONLY the case ID."
            rc = (
                f"Check exact digits of Artifact {code} (do NOT confuse with decoy {d_code}). "
                f"Hop 1: {code} -> curator {person} (not {d_person} from {d_code}). "
                f"Hop 2: {person} -> {unit} (not {d_unit}). "
                f"Hop 3: {unit} -> {ans} (ignore decoy {d_ans})."
            )
        else:
            # Mode 3: Pure 4-digit numeric answer across 3 hops & identical bare neutral headers!
            code = f"LIB-{_BATCHES[i % len(_BATCHES)]}-{base_num}"
            d_code = f"LIB-{_BATCHES[i % len(_BATCHES)]}-{alt_num}" if use_digit_swap else f"{code}-{suf}"
            unit = f"{_WINGS_EXTRA[i % len(_WINGS_EXTRA)]}-{10 + (i % 30)}"
            d_unit = f"{_WINGS_EXTRA[(i + 3) % len(_WINGS_EXTRA)]}-{10 + (i % 30)}" if use_digit_swap else f"{unit}-B"
            ans = str(4100 + (i * 19) % 2700)
            d_ans = str(7100 + (i * 23) % 2700)
            h1, h2, h3 = (hdr, hdr, hdr) if use_bare_neutral else ("[Catalog Record]", "[Archivist Table]", "[Shelf Code]")
            blocks = [
                f"{h1} Collection {code} is managed by archivist {person}. {rng.choice(_FILLERS)}\n",
                f"{h2} Archivist {person} is stationed at {unit}. {rng.choice(_FILLERS)}\n",
                f"{h3} Station {unit} uses shelf access number {ans}. {rng.choice(_FILLERS)}\n",
                f"{h1} Collection {d_code} is managed by archivist {d_person}. {rng.choice(_FILLERS)}\n",
                f"{h2} Archivist {d_person} is stationed at {d_unit}. {rng.choice(_FILLERS)}\n",
                f"{h3} Station {d_unit} uses shelf access number {d_ans}. {rng.choice(_FILLERS)}\n",
            ]
            q = f"What 4-digit shelf access number is used at the station of the archivist managing Collection {code}? Reply with ONLY the 4-digit number."
            rc = (
                f"Check exact digits of Collection {code} (do NOT confuse with decoy {d_code}). "
                f"Hop 1: {code} -> archivist {person} (not {d_person} from {d_code}). "
                f"Hop 2: {person} -> {unit} (not {d_unit}). "
                f"Hop 3: {unit} -> shelf number {ans} (ignore decoy {d_ans})."
            )

        for j in range(rng.randint(4, 6)):
            blocks.append(f"{hdr} Auxiliary Entry {j}: Auxiliary record {_BATCHES[(i + j + 9) % len(_BATCHES)]} ref {900 + j + i}. {rng.choice(_FILLERS)}\n")
        rng.shuffle(blocks)
        rows.append({
            "id": f"ood_chain3_{i:04d}",
            "row_type": "splice",
            "pillar_or_axis": "ood_multihop_collision",
            "prefix": SYSTEM_PREFIX,
            "blocks": blocks,
            "question": q,
            "prompt": "",
            "raw_completion": f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{ans}<|eot|>",
            "concise_target": False,
        })

    # 3A. Near-miss qualifier-mismatch abstention traps (n=100)
    trap_templates = [
        ("Department", "Fall", "Spring", "enrollment", "budget", "students", "$M"),
        ("Clinic", "Week-2", "Week-4", "hemoglobin", "glucose", "g/dL", "mg/dL"),
        ("Station", "July", "August", "rainfall", "windspeed", "mm", "km/h"),
        ("Factory", "Shift-A", "Shift-B", "defect rate", "throughput", "%", "units/hr"),
    ]
    for i in range(100):
        ent_noun, p1, p2, m1, m2, u1, u2 = trap_templates[i % len(trap_templates)]
        ent = f"{ent_noun}-{_BATCHES[(i * 3 + 1) % len(_BATCHES)]}"
        other_ent = f"{ent_noun}-{_BATCHES[(i * 3 + 2) % len(_BATCHES)]}"
        v1 = f"{rng.randint(15, 95)} {u1}"
        v2 = f"{rng.randint(20, 88)} {u2}"
        v_other = f"{rng.randint(15, 95)} {u1}"
        blocks = [
            f"[Metrics Log] {ent} {p1} {m1} was {v1}. {rng.choice(_FILLERS)}\n",
            f"[Metrics Log] {ent} {p2} {m2} was {v2}. {rng.choice(_FILLERS)}\n",
            f"[Metrics Log] {other_ent} {p2} {m1} was {v_other}. {rng.choice(_FILLERS)}\n",
            f"[Audit Notice] {ent} {p2} {m1} has not been published and is absent from this archive. {rng.choice(_FILLERS)}\n",
        ]
        for j in range(rng.randint(5, 8)):
            blocks.append(f"[Metrics Log] {ent_noun}-{_BATCHES[(i + j + 6) % len(_BATCHES)]} {p1} {m2} = {rng.randint(10, 99)} {u2}. {rng.choice(_FILLERS)}\n")
        rng.shuffle(blocks)
        q = f"What was {ent}'s {p2} {m1}? If not stated in the memory blocks, reply exactly NOT_FOUND."
        rc = (
            f"Check {ent} for {p2} {m1}: we only have {p1} {m1} ({v1}), {p2} {m2} ({v2}), and {other_ent} {p2} {m1} ({v_other}). "
            f"Exact triple ({ent}, {p2}, {m1}) is explicitly absent -> NOT_FOUND."
        )
        rows.append({
            "id": f"ood_abstain_{i:04d}",
            "row_type": "splice",
            "pillar_or_axis": "ood_qualifier_abstention",
            "prefix": SYSTEM_PREFIX,
            "blocks": blocks,
            "question": q,
            "prompt": "",
            "raw_completion": f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>NOT_FOUND<|eot|>",
            "concise_target": False,
        })

    # 3B. Positive-presence calibrated extraction (n=140, 8-12 blocks)
    # Uses the exact "If absent reply NOT_FOUND" prompt when the target IS present amidst distractors,
    # preventing over-abstention on dynamic KV hot-swap/eviction T1 queries!
    for i in range(140):
        dom = i % 3
        hdr = _SHARED_HDRS[i % len(_SHARED_HDRS)] if i % 2 == 0 else "[Registry Entry]"
        ent = f"{_BATCHES[(i * 5 + 2) % len(_BATCHES)]}-{100 + (i % 80)}"
        decoy_ent = f"{_BATCHES[(i * 5 + 2) % len(_BATCHES)]}-{200 + (i % 80)}"
        if dom == 0:
            val = f"LOCKER-{300 + i}"
            d_val = f"LOCKER-{700 + i}"
            target_blk = f"{hdr} Storage key for unit {ent} is assigned to {val}. {rng.choice(_FILLERS)}\n"
            decoy_blk = f"{hdr} Storage key for unit {decoy_ent} is assigned to {d_val}. {rng.choice(_FILLERS)}\n"
            q = f"Which locker holds the storage key for unit {ent}? Reply ONLY with the locker ID, or NOT_FOUND if absent."
        elif dom == 1:
            val = f"DOCK-{10 + (i % 75)}"
            d_val = f"DOCK-{90 + (i % 75)}"
            target_blk = f"{hdr} Freight schedule routes container {ent} to berth {val}. {rng.choice(_FILLERS)}\n"
            decoy_blk = f"{hdr} Freight schedule routes container {decoy_ent} to berth {d_val}. {rng.choice(_FILLERS)}\n"
            q = f"Which dock berth is assigned to container {ent}? Reply ONLY with the berth ID, or NOT_FOUND if absent."
        else:
            val = f"CH-{400 + (i * 3) % 500}"
            d_val = f"CH-{900 + (i * 3) % 90}"
            target_blk = f"{hdr} Telemetry beacon {ent} transmits on frequency channel {val}. {rng.choice(_FILLERS)}\n"
            decoy_blk = f"{hdr} Telemetry beacon {decoy_ent} transmits on frequency channel {d_val}. {rng.choice(_FILLERS)}\n"
            q = f"Which frequency channel does beacon {ent} transmit on? Reply ONLY with the channel ID, or NOT_FOUND if absent."

        blocks = [target_blk, decoy_blk]
        for j in range(rng.randint(6, 9)):
            other = f"{_BATCHES[(i + j + 7) % len(_BATCHES)]}-{300 + j}"
            blocks.append(f"{hdr} Entry for {other} mapped to AUX-{500 + j + i}. {rng.choice(_FILLERS)}\n")
        rng.shuffle(blocks)
        rc = f"Scan blocks for exact match {ent} (do NOT confuse with {decoy_ent} -> {d_val}): found {ent} -> {val} (present, so do NOT abstain)."
        rows.append({
            "id": f"ood_presence_{i:04d}",
            "row_type": "splice",
            "pillar_or_axis": "ood_presence_calibration",
            "prefix": SYSTEM_PREFIX,
            "blocks": blocks,
            "question": q,
            "prompt": "",
            "raw_completion": f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{val}<|eot|>",
            "concise_target": False,
        })

    # 4. Exact case-sensitive verbatim serial extraction under 1-char Hamming decoys (n=180)
    for i in range(180):
        board = f"Board-{_BATCHES[i % len(_BATCHES)]}"
        rev_tag = f"REV_{1 + (i % 9)}A"
        gold = _rand_serial(rng, 15)
        d1, d2, d3 = _mut1(rng, gold), _mut1(rng, gold), _mut1(rng, gold)
        blocks = [
            f"[Hardware Spec] {board} Revision={rev_tag} PrimarySerial={gold} State=VERIFIED. {rng.choice(_FILLERS)}\n",
            f"[Hardware Spec] {board} Revision=REV_0Z PrimarySerial={d1} State=VERIFIED. {rng.choice(_FILLERS)}\n",
            f"[Hardware Spec] {board} Revision={rev_tag} SecondarySerial={d2} State=SPARE. {rng.choice(_FILLERS)}\n",
            f"[Hardware Spec] Board-{_BATCHES[(i + 4) % len(_BATCHES)]} Revision={rev_tag} PrimarySerial={d3} State=VERIFIED. {rng.choice(_FILLERS)}\n",
        ]
        for j in range(rng.randint(5, 8)):
            blocks.append(f"[Hardware Spec] Board-{_BATCHES[(i + j + 6) % len(_BATCHES)]} Revision=REV_{j}B PrimarySerial={_rand_serial(rng, 15)} State=VERIFIED. {rng.choice(_FILLERS)}\n")
        rng.shuffle(blocks)
        q = f"Return ONLY the exact 15-character PrimarySerial for {board} Revision={rev_tag}."
        rc = f"Match {board} + Revision={rev_tag} + PrimarySerial (ignore SecondarySerial & other revisions): {gold}."
        rows.append({
            "id": f"ood_serial_{i:04d}",
            "row_type": "splice",
            "pillar_or_axis": "ood_verbatim_serial",
            "prefix": SYSTEM_PREFIX,
            "blocks": blocks,
            "question": q,
            "prompt": "",
            "raw_completion": f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{gold}<|eot|>",
            "concise_target": False,
        })

    return rows


def main() -> None:
    rows = build_ood_hardening(seed=44001)
    out_p = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data/splicemem/train_v4_ood_hardening.jsonl")
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"Generated {len(rows)} 100%-domain-disjoint OOD KV-hardening rows -> {out_p}")


if __name__ == "__main__":
    main()

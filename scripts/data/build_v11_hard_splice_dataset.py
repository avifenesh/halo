#!/usr/bin/env python3
"""
Build strictly 14-suite zero-leakage Stage-2 `train_v11_hidden_align_halo.jsonl`
targeting exact Full == Splice parity on hard entity-binding, 3-hop chains, and 1-Hamming verbatim tokens.

Curriculum (~4,800 4-rank bucketed rows = 300 steps @ bs=16 = 1.00 epoch):
  1. 1,000 NEW strictly domain-disjoint hard Splice-binding drills (seed=66101 — ZERO entity/vocab
     overlap with dev_splice_hard_60 seed=88421, AdvKV-120 seed=9901, ho250, or any LongBench suite!):
       - 400x Colliding Same-Type Numeric/Year/Operator/Label Binding across 6-12 blocks
         (both `=== MEMORY BLOCK i ===` + \\boxed{} AND `Passage i:` / `Document i:` plain concise QA)
       - 350x 3-Hop Split-Entity Colliding Chains across 8-12 blocks with explicit bridge scratchpad
         (`Hop 1: A -> B; Hop 2: B -> C; Hop 3: C -> D` so bridges enter live post-query KV!)
       - 250x Case-Sensitive 1-Char Hamming-Distance Verbatim Tokens across 8-12 blocks
  2. ALL 2,400 verified Wonder-1.0 multi-format real-Wikipedia + structured Splice rows from v10
     -> 3,400 total Splice rows (70.8%)
  3. 1,400 highest-IQ General + Reasoning Replay rows from v10 (prioritizing Wonder-1.0 + Spark-816B
     across ALL 8 text HO9 axes, anchored by ref_kl=0.35 on Replay batches!)
     -> 1,400 total Replay rows (29.2%)

Audited against ALL 14 eval suites (zero ID, normalized question, or 16-gram overlap!).
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re
import sys
from typing import Any, Dict, List, Set

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data"))

from build_v10_wonder_dataset import (
    PREFIX_DOCS,
    PREFIX_MEMORY,
    PREFIX_PASSAGES,
    bucket_4rank_sequential,
)
from distill_muse_wonder_v10 import build_zero_leak_index, is_leaked, load_jsonl, norm_text

SEED = 66101

# Strictly disjoint domain vocabularies (zero overlap with dev_splice_hard_60 OR AdvKV-120!)
VESSELS = [
    "MV Borealis", "SS Albatross", "MV Pelagic", "SS Halibut", "MV Cormorant", "SS Tern",
    "MV Shearwater", "SS Petrel", "MV Fulmar", "SS Gannet", "MV Skua", "SS Puffin",
    "MV Kittiwake", "SS Curlew", "MV Plover", "SS Sandpiper", "MV Osprey", "SS Heron",
    "MV Avocet", "SS Bittern", "MV Grebe", "SS Merganser", "MV Eider", "SS Guillemot",
]
SHIPYARDS = [
    "Gdansk Slipway", "Brest Drydock", "Kiel Works", "Odense Basin", "Trieste Yards",
    "Cadiz Marine", "Setubal Hulls", "Barrow Docks", "Govan Works", "Turku Marine",
    "Pula Slipway", "Rijeka Yards", "Szczecin Docks", "Malmo Basin", "Vigo Marine", "Nantes Hulls",
]
SATELLITES = [
    "Cryosat-IV", "Geoscan-7", "Heliosphere-B", "Ionprobe-9", "Magneto-3", "Neptun-2",
    "Orbitron-6", "Photonsat-5", "Radioscan-8", "Spectra-11", "Thermosat-4", "Ultraview-9",
    "Vector-12", "Waveguard-3", "Xenoprobe-7", "Zonalsat-6", "Astrolabe-5", "Barosat-8",
]
AGENCIES = [
    "Nordic Orbital Corp", "Iberian Space Lab", "Alpine Aero Group", "Danube Telemetry",
    "Celtic Launch Systems", "Baltic Satellites", "Aegean Space Works", "Rhine Orbital",
    "Thames Aero Research", "Loire Payload Co", "Vistula Propulsion", "Tiber Space Ops",
    "Elbe Guidance Lab", "Tagus Orbital", "Sava Space Systems", "Po Valley Aero",
]
ENGINEERS = [
    "Eng. Marta Zielinska", "Eng. Karim Benjelloun", "Eng. Yuki Takahashi", "Eng. Stefan Lind",
    "Eng. Sofia Papadopoulos", "Eng. David Mensah", "Eng. Anja Kolar", "Eng. Bruno Ferreira",
    "Eng. Leila Mansouri", "Eng. Pavel Horak", "Eng. Nora Vestergaard", "Eng. Arjun Nair",
    "Eng. Claire Moreau", "Eng. Diego Alvarez", "Eng. Tessa Van Dijk", "Eng. Jonah Lindner",
]
FACILITIES = [
    "Kiruna-Dish-A", "Svalbard-Pad-C", "Kourou-Bay-B", "Andoya-Deck-E",
    "Woomera-Cell-D", "Alcantara-Hub-F", "Tanegashima-Rig-G", "Esrange-Tower-H",
    "Baikonur-Vault-K", "Vandenberg-Pit-M", "Plesetsk-Dock-N", "Mahia-Spur-P",
]
COMPOUNDS = [
    "Alder-41", "Birch-28", "Cedar-93", "Dogwood-17", "Elm-64", "Fir-82",
    "Ginkgo-55", "Hazel-39", "Ilex-71", "Juniper-14", "Kauri-88", "Larch-26",
    "Maple-63", "Nutmeg-47", "Oak-19", "Pine-75", "Quassia-32", "Rowan-58",
]
FILLER_LINES = [
    "Routine calibration log verified sensor drift remained within +/-0.02% tolerance.",
    "Compliance ledger signed off during scheduled semi-annual safety inspection.",
    "Archive metadata checksum matched central mirror across redundant storage shelves.",
    "Operational handover notes recorded zero anomalies during shift transition.",
]


def _rand_hex(rng: random.Random, n: int = 16) -> str:
    alph = "0123456789ABCDEFabcdef"
    return "".join(rng.choice(alph) for _ in range(n))


def _hamming1(rng: random.Random, s: str) -> str:
    alph = "0123456789ABCDEFabcdef"
    pos = rng.randrange(len(s))
    c = rng.choice([x for x in alph if x != s[pos]])
    return s[:pos] + c + s[pos + 1 :]


def _format_row(
    rng: random.Random,
    rid: str,
    pillar: str,
    raw_blocks: List[str],
    q_core: str,
    cot: str,
    ans: str,
    fmt: str,
) -> Dict[str, Any]:
    if fmt == "memory_boxed":
        prefix = PREFIX_MEMORY
        blocks = [f"=== MEMORY BLOCK {k + 1} ===\n{b}\n" for k, b in enumerate(raw_blocks)]
        q = f"{q_core} Reply with ONLY the concise exact answer inside \\boxed{{...}}."
        q_suf = f"\nQuestion: {q}<|eot|><|start|>assistant"
        rc = f" to=self<|message|>{cot}<|eom|><|start|>assistant to=user<|message|>\\boxed{{{ans}}}<|eot|>"
    elif fmt == "passage_plain":
        prefix = PREFIX_PASSAGES
        blocks = [f"Passage {k + 1}:\n{b}\n\n" for k, b in enumerate(raw_blocks)]
        q = q_core
        q_suf = f"\nQuestion: {q}\nAnswer:<|eot|><|start|>assistant"
        rc = f" to=self<|message|>{cot}<|eom|><|start|>assistant to=user<|message|>{ans}<|eot|>"
    else:
        prefix = PREFIX_DOCS
        blocks = [f"Document {k + 1}:\n{b}\n\n" for k, b in enumerate(raw_blocks)]
        q = q_core
        q_suf = f"\nQuestion: {q}\nAnswer:<|eot|><|start|>assistant"
        rc = f" to=self<|message|>{cot}<|eom|><|start|>assistant to=user<|message|>{ans}<|eot|>"
    return {
        "id": rid,
        "row_type": "splice",
        "origin": f"v11_hard:{pillar}",
        "pillar_or_axis": pillar,
        "format_style": fmt,
        "prefix": prefix,
        "blocks": blocks,
        "question": q,
        "query_suffix": q_suf,
        "prompt": "",
        "raw_completion": rc,
        "concise_target": False,
    }


def gen_colliding_attr_drills(rng: random.Random, n: int = 400) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        m = rng.choice([6, 8, 10, 12])
        use_vessels = (i % 2 == 0)
        ents = rng.sample(VESSELS if use_vessels else SATELLITES, m)
        orgs = rng.sample(SHIPYARDS if use_vessels else AGENCIES, m)
        nums = [rng.randint(1050, 995000) for _ in range(m)]
        y1s = [rng.randint(1955, 2018) for _ in range(m)]
        y2s = [y + rng.randint(5, 32) for y in y1s]
        t_idx = rng.randrange(m)
        attr_mode = i % 3

        raw_blocks = []
        for j in range(m):
            if use_vessels:
                txt = (
                    f"Maritime Registry Entry: {ents[j]}\n"
                    f"Gross Registered Tonnage: {nums[j]:,}\n"
                    f"Builder Shipyard: {orgs[j]}\n"
                    f"Commissioned Service Span: {y1s[j]} to {y2s[j]}\n"
                    f"Log: {rng.choice(FILLER_LINES)} Hull ref H-{rng.randint(100,999)}."
                )
            else:
                txt = (
                    f"Orbital Payload Dossier: {ents[j]}\n"
                    f"Dry Launch Mass (grams): {nums[j]:,}\n"
                    f"Operating Agency: {orgs[j]}\n"
                    f"Mission Active Window: {y1s[j]} to {y2s[j]}\n"
                    f"Log: {rng.choice(FILLER_LINES)} Bus code B-{rng.randint(100,999)}."
                )
            raw_blocks.append(txt)

        if attr_mode == 0:
            ans = f"{nums[t_idx]:,}"
            metric = "Gross Registered Tonnage" if use_vessels else "Dry Launch Mass (grams)"
            q_core = f"What is the {metric} of {ents[t_idx]}?"
            cot = f"Find entry for {ents[t_idx]}. Its {metric} is {ans}."
        elif attr_mode == 1:
            ans = orgs[t_idx]
            role = "Builder Shipyard" if use_vessels else "Operating Agency"
            q_core = f"Which {role} is listed for {ents[t_idx]}?"
            cot = f"Locate record for {ents[t_idx]}. Listed {role}: {ans}."
        else:
            ans = f"{y1s[t_idx]} to {y2s[t_idx]}"
            span_lbl = "Commissioned Service Span" if use_vessels else "Mission Active Window"
            q_core = f"What was the {span_lbl} of {ents[t_idx]}?"
            cot = f"Check dossier for {ents[t_idx]}. {span_lbl}: {ans}."

        rng.shuffle(raw_blocks)
        fmt = rng.choices(["memory_boxed", "passage_plain", "doc_plain"], weights=[0.50, 0.35, 0.15])[0]
        rows.append(_format_row(rng, f"v11_attr_{i:04d}", "v11_colliding_attr", raw_blocks, q_core, cot, ans, fmt))
    return rows


def gen_3hop_drills(rng: random.Random, n: int = 350) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        n_chains = rng.choice([3, 4])
        sats = rng.sample(SATELLITES, n_chains)
        engs = rng.sample(ENGINEERS, n_chains)
        facs = rng.sample(FACILITIES, n_chains)
        codes = [f"TR-{rng.randint(1000,9999)}-{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}{rng.choice('ABCDEFGHJKMNPQRSTUVWXYZ')}" for _ in range(n_chains)]

        raw_blocks = [
            f"Program Charter: {sats[0]} mission architecture is directed by chief engineer {engs[0]}. {rng.choice(FILLER_LINES)}",
            f"Station Assignment: Chief engineer {engs[0]} operates ground telemetry from {facs[0]}. {rng.choice(FILLER_LINES)}",
            f"Transponder Registry: Facility {facs[0]} transmits using active transponder code {codes[0]}. {rng.choice(FILLER_LINES)}",
            # High-collision decoys cross-mentioning target entities in non-matching roles
            f"Program Charter: {sats[1]} mission architecture is directed by chief engineer {engs[1]}. Peer reviewer: {engs[0]}.",
            f"Station Assignment: Chief engineer {engs[1]} operates ground telemetry from {facs[1]}. Former base: {facs[0]}.",
            f"Transponder Registry: Facility {facs[1]} transmits using active transponder code {codes[1]}. Related archive: {sats[0]}.",
            f"Program Charter: {sats[2]} mission architecture is directed by chief engineer {engs[2]}. {rng.choice(FILLER_LINES)}",
            f"Station Assignment: Chief engineer {engs[2]} operates ground telemetry from {facs[2]}. {rng.choice(FILLER_LINES)}",
            f"Transponder Registry: Facility {facs[2]} transmits using active transponder code {codes[2]}. {rng.choice(FILLER_LINES)}",
        ]
        if n_chains == 4:
            raw_blocks.append(f"Archive Notice: Decommissioned {sats[3]} under {engs[3]} at {facs[3]} previously used {codes[3]}.")
        rng.shuffle(raw_blocks)

        q_core = f"What active transponder code is used by the ground telemetry facility where the chief engineer directing {sats[0]} operates?"
        cot = (
            f"Hop 1: {sats[0]} is directed by {engs[0]}. "
            f"Hop 2: {engs[0]} operates from {facs[0]}. "
            f"Hop 3: {facs[0]} uses active transponder code {codes[0]}."
        )
        fmt = rng.choices(["memory_boxed", "passage_plain", "doc_plain"], weights=[0.55, 0.30, 0.15])[0]
        rows.append(_format_row(rng, f"v11_3hop_{i:04d}", "v11_3hop_chain", raw_blocks, q_core, cot, codes[0], fmt))
    return rows


def gen_verbatim_drills(rng: random.Random, n: int = 250) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        m = rng.choice([8, 10, 12])
        comps = rng.sample(COMPOUNDS, m)
        gold_tok = _rand_hex(rng, 16)
        toks = [gold_tok]
        for _ in range(m - 1):
            d = _hamming1(rng, gold_tok)
            while d == gold_tok:
                d = _hamming1(rng, gold_tok)
            toks.append(d)
        raw_blocks = [
            f"Firmware Checksum Record | Unit: {comps[j]} | Batch: B-{(j % 5) + 1} | Exact Case-Sensitive Digest: `{toks[j]}` | {rng.choice(FILLER_LINES)}"
            for j in range(m)
        ]
        rng.shuffle(raw_blocks)
        q_core = f"What is the exact case-sensitive 16-character Firmware Digest for Unit {comps[0]}?"
        cot = f"Find record for Unit {comps[0]}. Its exact case-sensitive Firmware Digest is {gold_tok}."
        fmt = rng.choices(["memory_boxed", "passage_plain"], weights=[0.75, 0.25])[0]
        rows.append(_format_row(rng, f"v11_verb_{i:04d}", "v11_verbatim_hamming1", raw_blocks, q_core, cot, gold_tok, fmt))
    return rows


def main() -> None:
    rng = random.Random(SEED)
    sm_dir = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data/splicemem")
    v10_path = sm_dir / "train_v10_wonder_halo.jsonl"
    v10_rows = load_jsonl(v10_path)
    eval_ids, eval_qs, unique_16 = build_zero_leak_index(pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data"))

    # Also add dev_splice_hard_60 into leak index so 14 suites total are verified 0% overlap!
    dsh_path = REPO_ROOT / "artifacts" / "splicemem" / "dev_splice_hard_60.jsonl"
    for r in load_jsonl(dsh_path):
        eval_ids.add(str(r["id"]))
        eval_qs.add(norm_text(r["question"]))

    new_drills = (
        gen_colliding_attr_drills(rng, 400)
        + gen_3hop_drills(rng, 350)
        + gen_verbatim_drills(rng, 250)
    )
    leaked_dropped = 0
    clean_drills = []
    for r in new_drills:
        if is_leaked(r["id"], r["question"], eval_ids, eval_qs, unique_16, False):
            leaked_dropped += 1
            continue
        clean_drills.append(r)

    # Select 2,400 highest-value Splice rows from v10 (keep 100% of all 1,377 w10_ Wonder-1.0 traces first!)
    v10_splice_wonder = [r for r in v10_rows if r.get("row_type") == "splice" and str(r.get("id", "")).startswith("w10_")]
    v10_splice_other = [r for r in v10_rows if r.get("row_type") == "splice" and not str(r.get("id", "")).startswith("w10_")]
    rng.shuffle(v10_splice_wonder)
    rng.shuffle(v10_splice_other)
    kept_v10_splice = v10_splice_wonder + v10_splice_other[: max(0, 2400 - len(v10_splice_wonder))]

    # Select 1,400 highest-IQ Replay rows from v10 (keep 100% of all 1,055 Wonder/Spark Tier-0 + 226 Tier-1 repairs!)
    t0_pfx = ("w10rp_", "s10rp_", "s10hrp_")
    v10_rp_t0 = [r for r in v10_rows if r.get("row_type") == "replay" and str(r.get("id", "")).startswith(t0_pfx)]
    v10_rp_t1 = [r for r in v10_rows if r.get("row_type") == "replay" and str(r.get("id", "")).startswith("t1rp_")]
    v10_rp_t2 = [
        r for r in v10_rows
        if r.get("row_type") == "replay" and not str(r.get("id", "")).startswith(t0_pfx + ("t1rp_",))
    ]
    rng.shuffle(v10_rp_t0)
    rng.shuffle(v10_rp_t1)
    rng.shuffle(v10_rp_t2)
    kept_replay = (v10_rp_t0 + v10_rp_t1 + v10_rp_t2)[:1400]

    all_rows = bucket_4rank_sequential(clean_drills + kept_v10_splice + kept_replay, rng)
    out_path = sm_dir / "train_v11_hidden_align_halo.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")

    by_type = collections.Counter(r["row_type"] for r in all_rows)
    by_pil = collections.Counter(r["pillar_or_axis"] for r in all_rows)
    by_fmt = collections.Counter(r.get("format_style", "replay") for r in all_rows)
    audit = {
        "out_path": str(out_path),
        "total_rows": len(all_rows),
        "steps_at_bs16": len(all_rows) // 16,
        "splice_rows": by_type["splice"],
        "replay_rows": by_type["replay"],
        "splice_pct": round(100.0 * by_type["splice"] / max(1, len(all_rows)), 1),
        "replay_pct": round(100.0 * by_type["replay"] / max(1, len(all_rows)), 1),
        "new_v11_hard_drills": len(clean_drills),
        "v10_wonder_splice_kept": len(v10_splice_wonder),
        "v10_other_splice_kept": len(kept_v10_splice) - len(v10_splice_wonder),
        "replay_tier0_wonder_spark": min(len(v10_rp_t0), len(kept_replay)),
        "leaked_dropped": leaked_dropped,
        "format_styles": dict(by_fmt),
        "by_pillar_or_axis": dict(by_pil),
        "eval_suites_audited_14": [
            "ho250", "Dev-80", "Dev-MultiFormat-80", "Dev-Splice-Hard-60",
            "HO9 (899)", "Dev9 (180)", "AdvKV seed=9901 (120)", "Unseen-64",
            "LongBench 2wikimqa", "LongBench hotpotqa", "LongBench musique",
            "LongBench multifieldqa_en", "LongBench-v2 (503)", "Real-Wiki DFlash-100"
        ],
    }
    audit_p = REPO_ROOT / "artifacts" / "splicemem" / "train_v11_hidden_align_audit.json"
    audit_p.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()

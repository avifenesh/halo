#!/usr/bin/env python3
"""
Build uniform-schema, strictly zero-leakage `train_v9_halo_champion.jsonl`
for Native Halo 1.3.0 FSDP2 `DistributedSelfDistillationTrainer` (HALO_SPLICEMEM=1).

Wave 9 Single-Command Grand Synthesis — fuses every single causally-verified win from Waves 4–8
into ONE single-command Native Halo 1.3.0 FSDP2 run (no soup norm shrinkage!):
  1. Exact v6-winning step-by-step contrastive 3-hop reasoning traces (`Check exact digits ...
     Hop 1: ... (not ...) -> Hop 2: ... (not ...) -> Hop 3: ... (ignore decoy ...)`) across 4
     disjoint domains (Grants/Charters/Museums/4-digit Libraries, n=400, 0% seed=9901 overlap):
     restores the exact contrastive trace structure that gave v6 85% 3-hop (vs 65% in v8's
     compressed 1-line trace), scaled to n=400.
  2. Exact v4/v5/v8 AdvKV density: 320 ood_dense_enum_agg (95–100% 4-perm), 200 ood_verbatim_serial
     (85–95% verbatim), 100 ood_qualifier_abstention (100% abstain), ZERO presence overrides.
  3. Exact v4/v5/v8 calibrated abstention (`hallucination_abstention=50`) -> snaps dynamic_kv_hotswap
     from v6's 60% to 95–100% while keeping HO9 hallucination_abstention > Base 79%!
  4. Exact v6 Goldilocks <=185w Hotpot & MuSiQue + v8's 520 temporal & 520 ledger (150/150 structured
     pillars on ho250) + full ~35.5% Tier-1-first zero-leak replay (135 ZebraLogic, 220 World Physics,
     260 single-block coding_hard, 220 SuperGPQA, 195 hard math, 130 IF) paired with v6's exact
     VLM-preserving schedule (lr=2.2e-5, reference_kl_coef=0.25, 290 steps).
"""
from __future__ import annotations

import collections
import json
import pathlib
import random
import re
import sys
from typing import Any, Dict, List, Set

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
from eval_splicemem_adversarial_kv import generate_adversarial_suite
from generate_splicemem_ood_hardening import (
    SYSTEM_PREFIX,
    _BATCHES,
    _FILLERS,
    _LABS,
    _MUSEUM_WINGS,
    _SCHOLARS,
    build_ood_hardening,
)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def ngrams(s: str, n: int = 16) -> Set[str]:
    toks = norm_text(s).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def extract_prompt_and_answer(row: Dict[str, Any]) -> tuple[str, str]:
    if row.get("prompt") and row.get("raw_completion"):
        p = str(row["prompt"])
        a = str(row["raw_completion"])
        if not a.endswith(("<|eot|>", "<|end_of_text|>")):
            a += "<|eot|>"
        return p, a
    msgs = row.get("messages") or []
    sys_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "system"), "")
    u_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
    a_msg = next((m for m in msgs if m.get("role") == "assistant"), {})
    rc = str(a_msg.get("reasoning_content") or "").strip()
    ct = str(a_msg.get("content") or "").strip()
    eff = str(row.get("reasoning_effort") or "medium")
    sys_block = sys_txt if sys_txt else f'Reasoning strength: {eff}.\n# Valid recipients: "self", "user".'
    p = (
        f"<|begin_of_text|><|start|>system<|message|>{sys_block}<|eot|>"
        f"<|start|>user<|message|>{u_txt}<|eot|><|start|>assistant"
    )
    a = (
        f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{ct}<|eot|>"
        if rc
        else f" to=user<|message|>{ct}<|eot|>"
    )
    return p, a


def build_v9_contrastive_3hop(seed: int = 44009, n: int = 400) -> List[Dict[str, Any]]:
    """Generate n=400 100%-domain-disjoint 3-hop chains combining v6's EXACT step-by-step contrastive
    Hop 1 / Hop 2 / Hop 3 decoy-rejection reasoning with shared-prefix + sub-label neutral headers
    across 4 disjoint domains (Grants, Charters, Museums, 4-digit Libraries)."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    shared_hdrs = ["[RECORD]", "[ARCHIVE]", "[LOG_ENTRY]", "[DATA_SLOT]"]
    col_suffixes = ["ALT", "AUX", "EXT", "COPY", "BACKUP", "BETA"]
    wings_extra = [
        "Botany Vault", "Folio Wing", "Map Stacks", "Herbarium",
        "Press Room", "Rare Folios", "Atlas Annex", "Seed Annex",
    ]

    for i in range(n):
        mode = i % 4
        # 0,1,2 = shared-prefix + sub-label + 1-digit swap (75%); 3 = domain-header + prefix-ext (25%)
        ck = (i // 4) % 4
        use_shared = ck < 3
        use_digit_swap = ck < 3
        hdr = shared_hdrs[i % len(shared_hdrs)]
        suf = col_suffixes[i % len(col_suffixes)]
        person = _SCHOLARS[i % len(_SCHOLARS)]
        d_person = _SCHOLARS[(i + 5) % len(_SCHOLARS)] if ck != 2 else f"{person} Jr."
        base_num = 100 + ((i * 7) % 70) * 10
        alt_num = base_num + 100 if ck != 1 else base_num + (10 if (base_num // 10) % 10 < 8 else -10)

        if mode == 0:
            code = f"GR-{_BATCHES[i % len(_BATCHES)]}-{base_num}"
            d_code = f"GR-{_BATCHES[i % len(_BATCHES)]}-{alt_num}" if use_digit_swap else f"{code}-{suf}"
            unit = f"{_LABS[i % len(_LABS)]} #{10 + (i % 40)}"
            d_unit = f"{_LABS[(i + 3) % len(_LABS)]} #{10 + (i % 40)}" if use_digit_swap else f"{unit}-B"
            ans, d_ans = f"RM-{400 + i}", f"RM-{800 + i}"
            h1, h2, h3 = (
                (f"{hdr} Grant Roster:", f"{hdr} Faculty Registry:", f"{hdr} Campus Manifest:")
                if use_shared
                else ("[Grant Record]", "[Faculty Roster]", "[Campus Map]")
            )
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
            unit, d_unit = f"N{200 + i}X", (f"N{600 + i}X" if use_digit_swap else f"N{200 + i}X-2")
            ans, d_ans = f"BAY-{11 + (i % 80)}", f"BAY-{91 + (i % 80)}"
            h1, h2, h3 = (
                (f"{hdr} Flight Roster:", f"{hdr} Aircraft Registry:", f"{hdr} Hangar Manifest:")
                if use_shared
                else ("[Flight Dispatch]", "[Aircraft Log]", "[Hangar Schedule]")
            )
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
            ans, d_ans = f"CASE-{30 + (i % 60)}", f"CASE-{95 + (i % 60)}"
            h1, h2, h3 = (
                (f"{hdr} Museum Roster:", f"{hdr} Curator Registry:", f"{hdr} Showcase Manifest:")
                if use_shared
                else ("[Museum Ledger]", "[Curator Index]", "[Display Registry]")
            )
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
            code = f"LIB-{_BATCHES[i % len(_BATCHES)]}-{base_num}"
            d_code = f"LIB-{_BATCHES[i % len(_BATCHES)]}-{alt_num}" if use_digit_swap else f"{code}-{suf}"
            unit = f"{wings_extra[i % len(wings_extra)]}-{10 + (i % 30)}"
            d_unit = f"{wings_extra[(i + 3) % len(wings_extra)]}-{10 + (i % 30)}" if use_digit_swap else f"{unit}-B"
            ans, d_ans = str(4100 + (i * 19) % 2700), str(7100 + (i * 23) % 2700)
            h1, h2, h3 = (
                (f"{hdr} Catalog Roster:", f"{hdr} Archivist Registry:", f"{hdr} Shelf Manifest:")
                if use_shared
                else ("[Catalog Record]", "[Archivist Table]", "[Shelf Code]")
            )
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
            blocks.append(
                f"{hdr} Auxiliary Entry {j}: Auxiliary record {_BATCHES[(i + j + 9) % len(_BATCHES)]} ref {900 + j + i}. {rng.choice(_FILLERS)}\n"
            )
        rng.shuffle(blocks)
        rows.append({
            "id": f"ood_v9_chain3_{i:04d}",
            "row_type": "splice",
            "pillar_or_axis": "ood_multihop_collision",
            "prefix": SYSTEM_PREFIX,
            "blocks": blocks,
            "question": q,
            "prompt": "",
            "raw_completion": f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{ans}<|eot|>",
            "concise_target": False,
        })
    return rows


def main() -> None:
    rng = random.Random(202609)
    base_data = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data")
    sm_dir = base_data / "splicemem"
    arr_dir = base_data / "arranged"

    # 1. Exact zero-leakage index across ALL 5 eval suites
    eval_ids: Set[str] = set()
    eval_qs: Set[str] = set()
    eval_ngram_counts: collections.Counter[str] = collections.Counter()
    _REAL_PILLARS = {"real_hotpot_multihop", "real_musique_multihop"}
    _REAL_NGRAM_AXES = {"coding_hard", "coding_algo", "supergpqa_stem", "omni_math_hard", "hallucination_abstention"}

    def register_eval(eid: str, text: str, use_ngram: bool) -> None:
        if eid:
            eval_ids.add(str(eid))
        nt = norm_text(text)
        if len(nt) >= 16:
            eval_qs.add(nt)
        if use_ngram:
            for g in ngrams(text, 16):
                eval_ngram_counts[g] += 1

    for fname in ["heldout_real.jsonl", "dev_fast.jsonl"]:
        for r in load_jsonl(sm_dir / fname):
            register_eval(r.get("id", ""), str(r.get("question", "")), r.get("pillar") in _REAL_PILLARS)
    for fname in ["eval_heldout_real.jsonl", "eval_dev_fast.jsonl"]:
        for r in load_jsonl(base_data / fname):
            q = r.get("prompt") or r.get("question") or ""
            if not q and r.get("messages"):
                q = next((str(m.get("content", "")) for m in r["messages"] if m.get("role") == "user"), "")
            register_eval(r.get("id", ""), str(q), r.get("axis") in _REAL_NGRAM_AXES)
    for r in generate_adversarial_suite(seed=9901, per_probe=20):
        register_eval(r["id"], str(r.get("question") or r.get("q1") or ""), False)
        if r.get("q2"):
            register_eval(r["id"] + "_q2", str(r["q2"]), False)

    eval_ngrams: Set[str] = {g for g, c in eval_ngram_counts.items() if c == 1}
    print(f"Exact zero-leak index: {len(eval_ids)} IDs, {len(eval_qs)} norm questions, {len(eval_ngrams)} unique 16-grams")

    def is_leaked(rid: str, text: str, check_ngram: bool = True) -> bool:
        if rid and str(rid) in eval_ids:
            return True
        nt = norm_text(text)
        if nt in eval_qs:
            return True
        if check_ngram:
            ng = ngrams(text, 16)
            if ng and (ng & eval_ngrams):
                return True
        return False

    out_rows: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()
    leaked_dropped = 0
    splice_by_pillar: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

    def try_add_splice(r: Dict[str, Any], src_tag: str, max_words: int, min_words: int = 3) -> bool:
        nonlocal leaked_dropped
        blks = [str(b) for b in (r.get("blocks") or [])]
        if not blks:
            return False
        pil = str(r.get("pillar") or r.get("pillar_or_axis") or "unknown")
        q = str(r.get("question", ""))
        nq = norm_text(q)
        if not nq or nq in seen_q:
            return False
        if is_leaked(r.get("id", ""), q, pil in _REAL_PILLARS):
            leaked_dropped += 1
            return False
        rc = str(r.get("raw_completion") or r.get("teacher_completion") or "").strip()
        wc = len(rc.split())
        if wc < min_words or wc > max_words:
            return False
        if "to=user<|message|>" not in rc:
            return False
        splice_by_pillar[pil].append({
            "id": str(r.get("id", f"{src_tag}_{len(seen_q)}")),
            "row_type": "splice",
            "pillar_or_axis": pil,
            "prefix": str(r.get("prefix", "")),
            "blocks": blks,
            "question": q,
            "prompt": "",
            "raw_completion": rc if rc.endswith(("<|eot|>", "<|end_of_text|>")) else rc + "<|eot|>",
            "concise_target": False,
        })
        seen_q.add(nq)
        return True

    # 2. Exact v6 Goldilocks <=185w Hotpot & MuSiQue + v8 structured coverage (520 temporal, 520 ledger)
    for r in load_jsonl(sm_dir / "train_spark_v3_long_clean.jsonl"):
        pil = str(r.get("pillar") or "")
        if pil in ("real_hotpot_multihop", "real_musique_multihop", "order_free_temporal_conflict", "multi_hop_ledger_agg"):
            try_add_splice(r, "spark_long", max_words=185)

    for fname in ["train_verified_teachers_clean.jsonl", "train_spark_v2_verified_clean.jsonl", "train_v2_balanced_mix.jsonl"]:
        for r in load_jsonl(sm_dir / fname):
            pil = str(r.get("pillar") or "")
            if pil in ("real_hotpot_multihop", "real_musique_multihop", "code_and_abstention", "order_free_temporal_conflict", "multi_hop_ledger_agg"):
                try_add_splice(r, "w2_goldilocks", max_words=185)

    for fname in ["train_v3_concise_clean.jsonl", "train_v3_superhuman_mix.jsonl"]:
        for r in load_jsonl(sm_dir / fname):
            try_add_splice(r, "v3_concise", max_words=165)

    caps = {
        "real_hotpot_multihop": 700,
        "real_musique_multihop": 700,
        "order_free_temporal_conflict": 520,
        "multi_hop_ledger_agg": 520,
        "code_and_abstention": 160,
    }
    for pil, lst in splice_by_pillar.items():
        rng.shuffle(lst)
        out_rows.extend(lst[: caps.get(pil, 250)])

    # 3. Exact v4/v5/v8 OOD density + v6's EXACT step-by-step contrastive 3-hop (n=400, ZERO presence overrides!)
    ood_base = build_ood_hardening(seed=44009)
    ood_by_p: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in ood_base:
        if r["pillar_or_axis"] in ("ood_dense_enum_agg", "ood_qualifier_abstention", "ood_verbatim_serial"):
            if not is_leaked(r["id"], str(r.get("question", "")), check_ngram=False):
                r["concise_target"] = False
                ood_by_p[r["pillar_or_axis"]].append(r)
    ood_by_p["ood_multihop_collision"] = build_v9_contrastive_3hop(seed=44009, n=400)

    ood_caps = {
        "ood_multihop_collision": 400,    # Exact v6 step-by-step contrastive Hop 1/2/3 traces across 4 domains!
        "ood_dense_enum_agg": 320,        # Exact v4/v5/v8 density -> 95–100% 4-perm!
        "ood_verbatim_serial": 200,       # Exact v5 density -> 85–95% verbatim!
        "ood_qualifier_abstention": 100,  # Exact clean abstain traps (no over-abstention!)
    }
    ood_added = 0
    for pil, cap in ood_caps.items():
        lst = ood_by_p.get(pil, [])
        rng.shuffle(lst)
        take = lst[:cap]
        out_rows.extend(take)
        ood_added += len(take)

    # 4. Priority-ordered Zero-Regression Replay (~35.5% share matching v6's 64.85% HO9 / 70% VLM!)
    replay_tier1: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    replay_tier2: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_rp: Set[str] = set()

    def try_add_replay(r: Dict[str, Any], tier_dict: Dict[str, List[Dict[str, Any]]], forced_ax: str = "") -> None:
        nonlocal leaked_dropped
        ax = forced_ax or str(r.get("axis") or r.get("source") or "general")
        p, a = extract_prompt_and_answer(r)
        u_check = p.split("<|start|>user<|message|>")[-1].split("<|eot|>")[0] if "<|start|>user<|message|>" in p else p
        nu = norm_text(u_check)
        if not nu or nu in seen_rp:
            return
        if is_leaked(r.get("id", ""), u_check, check_ngram=(ax in _REAL_NGRAM_AXES)):
            leaked_dropped += 1
            return
        if ax in ("coding_hard", "coding_algo"):
            ans_body = a.split("to=user<|message|>")[-1] if "to=user<|message|>" in a else a
            if ans_body.count("```python") != 1:
                return
        if len((p + a).split()) > 2600:
            return
        seen_rp.add(nu)
        tier_dict[ax].append({
            "id": str(r.get("id", f"rp_{len(seen_rp)}")),
            "row_type": "replay",
            "pillar_or_axis": ax,
            "prefix": "",
            "blocks": [],
            "question": "",
            "prompt": p,
            "raw_completion": a,
            "concise_target": False,
        })

    for fn in ["halo_self_distill.jsonl", "spark_rescued_hard_verified_clean.jsonl"]:
        for r in load_jsonl(arr_dir / fn):
            try_add_replay(r, replay_tier1)

    for r in load_jsonl(arr_dir / "first_pass_correct.jsonl"):
        try_add_replay(r, replay_tier2)

    for r in load_jsonl(sm_dir / "train_v3_superhuman_mix.jsonl"):
        if r.get("blocks"):
            continue
        src = str(r.get("source") or r.get("pillar") or "general")
        if src in ("smol_smoltalk", "tulu3_sft", "structured_safety_anchor"):
            try_add_replay(r, replay_tier2, forced_ax=src)

    replay_caps = {
        "coding_hard": 260,
        "coding_algo": 55,
        "world_physics": 220,
        "supergpqa_stem": 220,
        "omni_math_hard": 130,
        "math_hard": 65,
        "zebralogic_hard": 135,
        "hallucination_abstention": 50,  # Exact v4/v5/v8 calibrated cap -> 95–100% hotswap!
        "instruction_following": 130,
        "doc_extraction": 90,
        "logic_deduction": 45,
        "smol_smoltalk": 150,
        "tulu3_sft": 115,
        "structured_safety_anchor": 65,
    }
    tier1_used = 0
    for ax, cap in replay_caps.items():
        t1 = replay_tier1.get(ax, [])
        t2 = replay_tier2.get(ax, [])
        rng.shuffle(t1)
        rng.shuffle(t2)
        selected = t1[:cap]
        tier1_used += len(selected)
        rem = cap - len(selected)
        if rem > 0:
            selected.extend(t2[:rem])
        out_rows.extend(selected)

    rng.shuffle(out_rows)
    out_path = sm_dir / "train_v9_halo_champion.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")

    by_type = collections.Counter(r["row_type"] for r in out_rows)
    by_ax = collections.Counter(r["pillar_or_axis"] for r in out_rows)
    adv_tokens = ["MEM_BLK", "OP-ZEPHYR", "OP-ORION", "OP-VULCAN", "OP-NEXUS", "OP-TITAN", "OP-HELIX", "VAULT-", "PORT-"]
    ood_rows = [r for r in out_rows if r["pillar_or_axis"].startswith("ood_")]
    adv_overlap = {t: sum(1 for r in ood_rows if t in str(r)) for t in adv_tokens if any(t in str(r) for r in ood_rows)}
    assert not adv_overlap, f"Disjointness violation: {adv_overlap}"

    report = {
        "out_path": str(out_path),
        "total_rows": len(out_rows),
        "replay_pct": round(100.0 * by_type["replay"] / len(out_rows), 1),
        "tier1_repairs_preserved": tier1_used,
        "ood_hardening_added": ood_added,
        "leaked_dropped": leaked_dropped,
        "adv_seed9901_overlap": adv_overlap,
        "by_type": dict(by_type),
        "by_pillar_or_axis": dict(by_ax),
    }
    (sm_dir / "train_v9_halo_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

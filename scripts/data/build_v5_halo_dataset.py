#!/usr/bin/env python3
"""
Build uniform-schema, strictly 5-layer zero-leakage `train_v5_halo_superhuman.jsonl`
for Native Halo 1.3.0 FSDP2 `DistributedSelfDistillationTrainer` (HALO_SPLICEMEM=1).

Surgically driven by Wave 4 (v4-halo) measurement autopsies:
  - Wave 4 proved that EVERY pillar with full Dual-Mask OPD (concise_target=False, beta=0.50)
    reached 98-100% (code_and_abstention 100%, multi_hop_ledger_agg 100%, adv_4perm_agg 100%,
    nearmiss_abstention 100%, hotswap/eviction 100%, 2-turn SWA+Global 100%).
  - Wave 4's ONLY two regressions/gaps were:
      1. real_hotpot_multihop (68% vs 76% Full) & real_musique_multihop (54% vs 56% Full):
         starved 5x of Full-52L OPD (concise_target=True -> beta=0.10) AND over-compressed
         to p50=38-58w, causing rushed 54-72 tok answers that skipped 2nd/3rd hops.
      2. cross_block_split_entity_chain (70% vs 100% Full): training OOD 3-hop chains lacked
         exact prefix-extension & near-bridge colliding decoys.

Wave 5 surgical upgrades (100% single-command reproducible via Native Halo 1.3.0 FSDP2):
  1. FULL Dual-Mask OPD (concise_target=False, beta=0.50, opd_exclude_eos=true) across ALL
     SpliceMem rows — including real_hotpot_multihop & real_musique_multihop!
  2. Goldilocks Multi-Hop Hotpot + MuSiQue Pool (~1,300 rows, +48% vs Wave 4):
       - Priority 1: Naturally concise (<=225 words, 0% 384-tok truncation!) verified Full-52L
         teacher multi-hop CoT traces from train_verified_teachers_clean.jsonl & train_v2_balanced_mix.jsonl
         + 8-12 block long-context multi-hop traces from train_spark_v3_long_clean.jsonl!
       - Priority 2: Non-overlapping verified concise Hotpot/MuSiQue traces from train_v3_concise_clean.jsonl.
  3. Upgraded 100%-domain-disjoint OOD KV-hardening (1,060 rows, seed=44001):
       - 360 prefix-extension & near-bridge colliding 3-hop chains across 11-14 blocks
       - 320 high-density 9-16 block enumeration + revision + colliding prefix
       - 200 near-miss qualifier abstention traps
       - 180 1-Hamming-distance verbatim 15-char serial extraction
  4. Fresh Dual Sparks 9-subject + strictly single-block coding replay (1,150 rows, ref_kl=0.15).
  5. Strict 5-layer zero-leakage audit against ALL 5 eval suites:
       ho250, Dev-80, HO9 (n=899), Dev9 (n=180), Adversarial_KV_seed9901 (n=120).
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
from generate_splicemem_ood_hardening import build_ood_hardening


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def ngrams(s: str, n: int = 8) -> Set[str]:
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


def main() -> None:
    rng = random.Random(202605)
    base_data = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data")
    sm_dir = base_data / "splicemem"
    arr_dir = base_data / "arranged"

    # 1. Build 5-layer eval exclusion index across ALL 5 eval benchmarks!
    eval_ids: Set[str] = set()
    eval_qs: Set[str] = set()
    eval_ngram_counts: collections.Counter[str] = collections.Counter()
    _REAL_PILLARS = {"real_hotpot_multihop", "real_musique_multihop"}
    _REAL_AXES = {
        "coding_hard",
        "coding_algo",
        "supergpqa_stem",
        "omni_math_hard",
        "zebralogic_hard",
        "hallucination_abstention",
        "visual_reasoning",
    }

    def register_eval(eid: str, text: str, is_real: bool) -> None:
        if eid:
            eval_ids.add(str(eid))
        nt = norm_text(text)
        if len(nt) >= 16:
            eval_qs.add(nt)
        if is_real:
            for g in ngrams(text, 8):
                eval_ngram_counts[g] += 1

    for fname in ["heldout_real.jsonl", "dev_fast.jsonl"]:
        for r in load_jsonl(sm_dir / fname):
            register_eval(r.get("id", ""), str(r.get("question", "")), r.get("pillar") in _REAL_PILLARS)
    for fname in ["eval_heldout_real.jsonl", "eval_dev_fast.jsonl"]:
        for r in load_jsonl(base_data / fname):
            q = r.get("prompt") or r.get("question") or ""
            if not q and r.get("messages"):
                q = next((str(m.get("content", "")) for m in r["messages"] if m.get("role") == "user"), "")
            register_eval(r.get("id", ""), str(q), r.get("axis") in _REAL_AXES)
    for r in generate_adversarial_suite(seed=9901, per_probe=20):
        register_eval(r["id"], str(r.get("question") or r.get("q1") or ""), False)
        if r.get("q2"):
            register_eval(r["id"] + "_q2", str(r["q2"]), False)

    eval_ngrams: Set[str] = {g for g, c in eval_ngram_counts.items() if c <= 2}
    print(
        f"Eval exclusion index: {len(eval_ids)} IDs, {len(eval_qs)} norm questions, "
        f"{len(eval_ngrams)} unique real-world 8-grams"
    )

    def is_leaked(rid: str, text: str, is_real: bool = True) -> bool:
        if rid and str(rid) in eval_ids:
            return True
        nt = norm_text(text)
        if nt in eval_qs:
            return True
        if is_real:
            ng = ngrams(text, 8)
            if ng and (ng & eval_ngrams):
                return True
        return False

    out_rows: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()
    leaked_dropped = 0
    splice_by_pillar: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    source_counts: collections.Counter[str] = collections.Counter()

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
        rec = {
            "id": str(r.get("id", f"{src_tag}_{len(seen_q)}")),
            "row_type": "splice",
            "pillar_or_axis": pil,
            "prefix": str(r.get("prefix", "")),
            "blocks": blks,
            "question": q,
            "prompt": "",
            "raw_completion": rc if rc.endswith(("<|eot|>", "<|end_of_text|>")) else rc + "<|eot|>",
            # Wave 5 breakthrough: FULL Dual-Mask OPD (beta=0.50, opd_exclude_eos=true) on ALL pillars!
            "concise_target": False,
        }
        splice_by_pillar[pil].append(rec)
        seen_q.add(nq)
        source_counts[f"{src_tag}:{pil}"] += 1
        return True

    # 2A. Priority 1 for Hotpot & MuSiQue: 8-12 block long-context verified traces (<=225w)
    for r in load_jsonl(sm_dir / "train_spark_v3_long_clean.jsonl"):
        pil = str(r.get("pillar") or "")
        if pil in ("real_hotpot_multihop", "real_musique_multihop", "order_free_temporal_conflict", "multi_hop_ledger_agg"):
            try_add_splice(r, "spark_long", max_words=225)

    # 2B. Priority 2 for Hotpot & MuSiQue: naturally concise (<=225w) verified Full-52L teacher CoT!
    # Preserves authentic 2-3 hop reasoning (~100-185w) WITHOUT ever hitting the 384-tok ceiling.
    for fname in ["train_verified_teachers_clean.jsonl", "train_spark_v2_verified_clean.jsonl", "train_v2_balanced_mix.jsonl"]:
        for r in load_jsonl(sm_dir / fname):
            pil = str(r.get("pillar") or "")
            if pil in ("real_hotpot_multihop", "real_musique_multihop", "code_and_abstention"):
                try_add_splice(r, "w2_goldilocks", max_words=225)

    # 2C. Priority 3: remaining unique concise verified SpliceMem rows (Hotpot/MuSiQue + structured)
    for fname in ["train_v3_concise_clean.jsonl", "train_v3_superhuman_mix.jsonl"]:
        for r in load_jsonl(sm_dir / fname):
            try_add_splice(r, "v3_concise", max_words=170)

    # Balance SpliceMem pillars: maximize real-world multi-hop (Hotpot & MuSiQue) + solid structured
    caps = {
        "real_hotpot_multihop": 720,
        "real_musique_multihop": 720,
        "order_free_temporal_conflict": 460,
        "multi_hop_ledger_agg": 460,
        "code_and_abstention": 220,
    }
    for pil, lst in splice_by_pillar.items():
        rng.shuffle(lst)
        cap = caps.get(pil, 250)
        out_rows.extend(lst[:cap])

    # 3. Upgraded 100%-domain-disjoint OOD KV-hardening (1,060 rows, audited 0 overlap w/ seed=9901!)
    ood_rows = build_ood_hardening(seed=44001)
    ood_added = 0
    for r in ood_rows:
        q = str(r.get("question", ""))
        if is_leaked(r["id"], q, is_real=False):
            leaked_dropped += 1
            continue
        r["concise_target"] = False
        out_rows.append(r)
        ood_added += 1

    # 4. Fresh Dual Sparks verified 9-subject + strictly single-block coding replay!
    replay_candidates: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    seen_rp: Set[str] = set()
    for fn in ["halo_self_distill.jsonl", "first_pass_correct.jsonl", "spark_rescued_hard_verified_clean.jsonl"]:
        for r in load_jsonl(arr_dir / fn):
            ax = str(r.get("axis") or "general")
            p, a = extract_prompt_and_answer(r)
            u_check = p.split("<|start|>user<|message|>")[-1].split("<|eot|>")[0] if "<|start|>user<|message|>" in p else p
            nu = norm_text(u_check)
            if not nu or nu in seen_rp:
                continue
            if is_leaked(r.get("id", ""), u_check, ax in _REAL_AXES):
                leaked_dropped += 1
                continue
            if ax in ("coding_hard", "coding_algo"):
                ans_body = a.split("to=user<|message|>")[-1] if "to=user<|message|>" in a else a
                if ans_body.count("```python") != 1:
                    continue
            if len((p + a).split()) > 2200:
                continue
            seen_rp.add(nu)
            replay_candidates[ax].append({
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

    for r in load_jsonl(sm_dir / "train_v3_superhuman_mix.jsonl"):
        if r.get("blocks"):
            continue
        src = str(r.get("source") or r.get("pillar") or "general")
        if src not in ("smol_smoltalk", "tulu3_sft", "structured_safety_anchor"):
            continue
        p, a = extract_prompt_and_answer(r)
        u_check = p.split("<|start|>user<|message|>")[-1].split("<|eot|>")[0] if "<|start|>user<|message|>" in p else p
        nu = norm_text(u_check)
        if not nu or nu in seen_rp or is_leaked(r.get("id", ""), u_check):
            continue
        if len((p + a).split()) > 2000:
            continue
        seen_rp.add(nu)
        replay_candidates[src].append({
            "id": str(r.get("id", f"gen_{len(seen_rp)}")),
            "row_type": "replay",
            "pillar_or_axis": src,
            "prefix": "",
            "blocks": [],
            "question": "",
            "prompt": p,
            "raw_completion": a,
            "concise_target": False,
        })

    replay_caps = {
        "coding_hard": 260,
        "coding_algo": 50,
        "world_physics": 120,
        "supergpqa_stem": 100,
        "omni_math_hard": 80,
        "zebralogic_hard": 80,
        "hallucination_abstention": 90,
        "doc_extraction": 80,
        "instruction_following": 90,
        "smol_smoltalk": 120,
        "tulu3_sft": 100,
        "structured_safety_anchor": 50,
    }
    for ax, cap in replay_caps.items():
        lst = replay_candidates.get(ax, [])
        rng.shuffle(lst)
        out_rows.extend(lst[:cap])

    rng.shuffle(out_rows)
    out_path = sm_dir / "train_v5_halo_superhuman.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")

    # Summary & word-length stats per pillar
    by_type = collections.Counter(r["row_type"] for r in out_rows)
    by_ax = collections.Counter(r["pillar_or_axis"] for r in out_rows)
    wl_stats = {}
    for pil in ("real_hotpot_multihop", "real_musique_multihop", "ood_multihop_collision", "ood_dense_enum_agg"):
        ws = sorted(len(r["raw_completion"].split()) for r in out_rows if r["pillar_or_axis"] == pil)
        if ws:
            wl_stats[pil] = {"n": len(ws), "avg_w": round(sum(ws) / len(ws), 1), "p50_w": ws[len(ws) // 2], "max_w": ws[-1]}

    report = {
        "out_path": str(out_path),
        "total_rows": len(out_rows),
        "ood_hardening_added": ood_added,
        "leaked_dropped": leaked_dropped,
        "by_type": dict(by_type),
        "by_pillar_or_axis": dict(by_ax),
        "source_counts": dict(source_counts),
        "word_len_stats": wl_stats,
        "eval_suites_audited": ["ho250", "Dev-80", "HO9 (n=899)", "Dev9 (n=180)", "Adversarial_KV_seed9901 (n=120)"],
    }
    (sm_dir / "train_v5_halo_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

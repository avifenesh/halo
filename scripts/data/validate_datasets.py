#!/usr/bin/env python3
"""
Strict dataset validator for ALL Halo competition datasets under self_distill/data/:
  - Replay prompts & on-policy completions (data/replay/*)
  - #3 SpliceMem 5-pillar train / dev / heldout & verified teachers (data/splicemem/*)
  - 9-Subject Fast Dev & Locked Held-Out Evals (eval_dev_fast.jsonl, eval_heldout_real.jsonl)
  - Arranged Self-Distillation traces (data/arranged/*)

Exits non-zero if ANY critical quality, cleanliness, or cross-split leakage gate fails.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Set

ROOT = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data")

RE_MOJIBAKE = re.compile(r"(?:Ã.|â€.|آ®|ï»¿|\ufffd|[\x00-\x08\x0b\x0c\x0e-\x1f])")
RE_NON_ENGLISH = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0600-\u06FF\u0900-\u097F¿¡]")
RE_UC_SPAM = re.compile(
    r"(?:^\s*(?:\d+[.)]|[-*•])\s|Given the text:|Here is a piece of text:|Answer according to:|Generate according to:|Based on the (above|text|passage|article)\b|Read the (following|above) (text|passage|article))",
    re.I,
)
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
RE_ATTACHMENT = re.compile(r"\b(attached|attachment|file below|screenshot|image above|image below|audio file|mp3|\.pdf)\b", re.I)
RE_LONG_ESSAY = re.compile(r"\b([89]\d{2}|[1-9],?\d{3})\s*-?\s*words?\b", re.I)
RE_MISSING_CTX_ANS = re.compile(
    r"(didn't provide|did not provide|please provide the (text|passage|article|code|document)|haven't provided|no (text|passage|article|code|document) (was )?(provided|attached|given|included))",
    re.I,
)
RE_REP_LOOP = re.compile(r"(.{25,})\1{2,}")


def load_jl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm_hash(text: str) -> str:
    s = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)
            print(f"  [FAIL] {msg}")
        else:
            print(f"  [PASS] {msg}")

    # 1. General 9-subject evals
    print("=== 1. 9-SUBJECT EVALS ===")
    eval_hashes: Set[str] = set()
    for fn in ("eval_dev_fast.jsonl", "eval_heldout_real.jsonl"):
        rows = load_jl(ROOT / fn)
        empty_p = sum(1 for r in rows if len(str(r.get("prompt", "")).strip()) < 15)
        empty_g = sum(1 for r in rows if not str(r.get("gold", "")).strip() and r.get("verifier_type") != "if_rules")
        moji = sum(1 for r in rows if RE_MOJIBAKE.search(str(r.get("prompt", ""))))
        for r in rows:
            if r.get("prompt"):
                eval_hashes.add(norm_hash(str(r["prompt"])))
        check(len(rows) > 0 and empty_p == 0 and empty_g == 0,
              f"{fn}: n={len(rows)} empty_p={empty_p} empty_g={empty_g} (upstream_ctrl_warn={moji})")

    # 2. SpliceMem 5-pillar datasets
    print("\n=== 2. #3 SPLICEMEM 5-PILLAR DATASETS ===")
    sm_hashes: Dict[str, Set[str]] = {}
    for fn in ("train_raw.jsonl", "dev_fast.jsonl", "heldout_real.jsonl"):
        rows = load_jl(ROOT / "splicemem" / fn)
        under_2k = sum(1 for r in rows if r.get("approx_tokens", 0) < 2200)
        empty_g = sum(1 for r in rows if not str(r.get("gold", "")).strip())
        hp_mq = [r for r in rows if r.get("pillar") in ("real_hotpot_multihop", "real_musique_multihop")]
        gold_present = sum(1 for r in hp_mq if str(r["gold"]).lower() in "\n".join(r["blocks"]).lower())
        hs = {r.get("q_hash") or norm_hash(r["question"]) for r in rows}
        sm_hashes[fn] = hs
        if fn != "train_raw.jsonl":
            eval_hashes.update(hs)
        check(
            len(rows) > 0 and under_2k == 0 and empty_g == 0 and gold_present == len(hp_mq),
            f"splicemem/{fn}: n={len(rows)} <2200tok={under_2k} empty_gold={empty_g} real_qa_gold_in_ctx={gold_present}/{len(hp_mq)}",
        )
    tr_dev = len(sm_hashes["train_raw.jsonl"] & sm_hashes["dev_fast.jsonl"])
    tr_ho = len(sm_hashes["train_raw.jsonl"] & sm_hashes["heldout_real.jsonl"])
    dev_ho = len(sm_hashes["dev_fast.jsonl"] & sm_hashes["heldout_real.jsonl"])
    check(tr_dev == 0 and tr_ho == 0 and dev_ho == 0,
          f"splicemem zero cross-split overlap: train∩dev={tr_dev} train∩heldout={tr_ho} dev∩heldout={dev_ho}")

    tv = load_jl(ROOT / "splicemem/train_verified_teachers.jsonl")
    if tv:
        bad_tv = sum(1 for r in tv if not str(r.get("answer", "")).strip() or RE_REP_LOOP.search(str(r.get("raw_completion", ""))))
        check(bad_tv == 0, f"splicemem/train_verified_teachers.jsonl: n={len(tv)} bad={bad_tv}")

    # 3. Replay prompts & completions
    print("\n=== 3. ON-POLICY REPLAY POOL ===")
    rp = load_jl(ROOT / "replay/replay_prompts_1200.jsonl")
    check(len(rp) == 1200, f"replay_prompts_1200.jsonl count={len(rp)} (expected 1200)")
    issues = Counter()
    exact_hashes: Set[str] = set()
    leak_hits = 0
    pref_by_src: Dict[str, Counter] = {}
    for r in rp:
        p = r["prompt"]
        src = r["source"]
        h = norm_hash(p)
        if h in exact_hashes:
            issues["exact_dup"] += 1
        exact_hashes.add(h)
        if h in eval_hashes:
            leak_hits += 1
        if RE_MOJIBAKE.search(p):
            issues["mojibake"] += 1
        if RE_NON_ENGLISH.search(p):
            issues["non_english"] += 1
        if src in ("smol_smoltalk", "tulu3_sft"):
            if RE_UC_SPAM.search(p):
                issues["uc_spam_or_fragment"] += 1
            if RE_URL.search(p):
                issues["url_trap"] += 1
            if RE_ATTACHMENT.search(p):
                issues["attachment_trap"] += 1
            if RE_LONG_ESSAY.search(p):
                issues["long_essay_trap"] += 1
            if len(p) < 40 or p.rstrip().endswith((":", ",", ";", "-", "(")):
                issues["bad_length_or_ending"] += 1
            pref_by_src.setdefault(src, Counter())[p[:70].lower().strip()] += 1
        if src == "structured_safety_anchor":
            pref_by_src.setdefault(src, Counter())[p[:70].lower().strip()] += 1
        if src == "long_causal_reading":
            if not p.rstrip().endswith((".", "?", "!", '"', "'")):
                issues["long_reading_bad_ending"] += 1

    check(sum(issues.values()) == 0, f"replay_prompts cleanliness issues={dict(issues)}")
    check(leak_hits == 0, f"replay_prompts zero leakage against all evals: hits={leak_hits}")
    for src in ("smol_smoltalk", "tulu3_sft", "structured_safety_anchor"):
        c = pref_by_src.get(src, Counter())
        tot = sum(c.values())
        uniq = len(c)
        pct = 100.0 * uniq / max(1, tot)
        check(pct >= 98.0, f"replay {src} prefix-70 uniqueness: {uniq}/{tot} ({pct:.1f}%)")

    ro = load_jl(ROOT / "replay/replay_onpolicy.jsonl")
    if ro:
        bad_ro = sum(
            1
            for r in ro
            if not str(r.get("answer", "")).strip()
            or RE_MISSING_CTX_ANS.search(str(r.get("answer", "")))
            or RE_REP_LOOP.search(str(r.get("answer", "")) + str(r.get("reasoning_content", "")))
        )
        check(bad_ro == 0, f"replay_onpolicy.jsonl: n={len(ro)} bad={bad_ro}")

    # 4. Arranged traces
    print("\n=== 4. ARRANGED SELF-DISTILL TRACES ===")
    for fn in ("first_pass_correct.jsonl", "halo_self_distill.jsonl"):
        rows = load_jl(ROOT / "arranged" / fn)
        bad_schema = 0
        for r in rows:
            msgs = r.get("messages") or []
            if not msgs or not str(msgs[-1].get("content", "")).strip():
                bad_schema += 1
        check(len(rows) > 0 and bad_schema == 0, f"arranged/{fn}: n={len(rows)} bad_schema={bad_schema}")

    print("\n=== SUMMARY ===")
    if failures:
        print(f"FAILED {len(failures)} CHECKS:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("ALL DATASET VALIDATION GATES PASSED (0 FAILURES)!")


if __name__ == "__main__":
    main()

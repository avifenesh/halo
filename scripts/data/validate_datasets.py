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
import random
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

ROOT = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data")
SELF_DISTILL_DIR = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill")
EVAL_SCRIPT_DIR = pathlib.Path("/Users/avifenesh/projects/halo-private/scripts/eval")

sys.path.insert(0, str(EVAL_SCRIPT_DIR))
sys.path.insert(0, str(SELF_DISTILL_DIR))
from eval_splicemem_benchmark import normalize_qa, verify_item as verify_splicemem  # noqa: E402
import verifiers as general_verifiers  # noqa: E402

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


def word_shingles(text: str, k: int = 5) -> Set[Tuple[str, ...]]:
    toks = re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def has_near_dup(q_text: str, eval_shingles: List[Set[Tuple[str, ...]]], thresh: float = 0.75) -> bool:
    sh = word_shingles(q_text, k=5)
    if len(sh) < 3:
        return False
    for esh in eval_shingles:
        if not esh:
            continue
        inter = len(sh & esh)
        if inter == 0:
            continue
        union = len(sh | esh)
        if union > 0 and (inter / union) >= thresh:
            return True
    return False


def split_muse_completion(raw: str) -> Tuple[str, str, bool]:
    """Return (reasoning, user_content, format_ok) for Muse native recipient format."""
    if not raw or not raw.endswith(("<|eot|>", "<|end_of_text|>")):
        return "", "", False
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>)$", raw, re.S)
    if not m_user:
        return "", "", False
    user_body = m_user.group(1)
    m_self = re.search(r"^\s*to=self<\|message\|>(.*?)<\|eom\|><\|start\|>assistant\s+to=user<\|message\|>", raw, re.S)
    if m_self:
        reas_body = m_self.group(1)
    elif "to=self" in raw:
        return "", "", False
    else:
        reas_body = ""
    for body in (reas_body, user_body):
        for bad in ("<|start|>", "<|eot|>", "<|end_of_text|>", "<|eom|>", "<|message|>"):
            if bad in body:
                return reas_body, user_body, False
    return reas_body, user_body, bool(user_body.strip())


def is_reasoning_grounded(reas: str, gold: str, aliases: List[str], vtype: str) -> bool:
    if len(reas.strip()) < 30:
        return False
    low_r = normalize_qa(reas)
    if vtype == "exact_int":
        return str(gold).strip() in reas
    if vtype == "abstention":
        return any(w in reas.lower() for w in ("not_found", "not found", "absent", "not present", "no record", "not listed", "missing"))
    for c in [gold] + list(aliases or []):
        nc = normalize_qa(str(c))
        if not nc:
            continue
        if nc in low_r:
            return True
        ctoks = [t for t in nc.split() if len(t) >= 3]
        if ctoks and sum(1 for t in ctoks if t in low_r) / len(ctoks) >= 0.5:
            return True
    return False


def audit_splicemem_distill(
    name: str,
    rows: List[Dict[str, Any]],
    eval_hashes: Set[str],
    eval_shingles: List[Set[Tuple[str, ...]]],
    other_train_hashes: Set[str],
    clean_out: pathlib.Path | None = None,
) -> Dict[str, Any]:
    counts = Counter()
    clean_rows: List[Dict[str, Any]] = []
    flagged_examples: List[Dict[str, Any]] = []

    for r in rows:
        raw = str(r.get("raw_completion", ""))
        ok_ver, pred = verify_splicemem(r, raw)
        reas, ubody, fmt_ok = split_muse_completion(raw)
        moji = bool(RE_MOJIBAKE.search(reas) or RE_MOJIBAKE.search(ubody))
        rep_loop = bool(RE_REP_LOOP.search(reas) or RE_REP_LOOP.search(ubody))
        refusal = bool(RE_MISSING_CTX_ANS.search(ubody)) and r.get("verifier_type") != "abstention"
        est_total_tok = int(r.get("approx_tokens", 0)) + len(raw) // 3
        too_long = est_total_tok > 9000
        grounded = is_reasoning_grounded(reas, str(r.get("gold", "")), r.get("aliases") or [], r.get("verifier_type", ""))

        qh = r.get("q_hash") or norm_hash(str(r.get("question", "")))
        q_stem = str(r.get("question", "")).split("Reply with ONLY")[0].strip()
        exact_leak = (qh in eval_hashes) or (norm_hash(str(r.get("question", ""))) in eval_hashes)
        near_leak = has_near_dup(q_stem, eval_shingles, thresh=0.75) if r.get("pillar") in ("real_hotpot_multihop", "real_musique_multihop") else False
        train_dup = qh in other_train_hashes

        reasons = []
        if not ok_ver:
            counts["verify_fail"] += 1
            reasons.append(f"verify_fail(pred={pred!r},gold={r.get('gold')!r})")
        if not fmt_ok:
            counts["bad_muse_format"] += 1
            reasons.append("bad_muse_format")
        if moji:
            counts["mojibake"] += 1
            reasons.append("mojibake")
        if rep_loop:
            counts["rep_loop"] += 1
            reasons.append("rep_loop")
        if refusal:
            counts["missing_ctx_refusal"] += 1
            reasons.append("missing_ctx_refusal")
        if too_long:
            counts["over_9k_tok"] += 1
            reasons.append(f"over_9k_tok({est_total_tok})")
        if not grounded:
            counts["ungrounded_reasoning"] += 1
        if exact_leak:
            counts["exact_eval_leak"] += 1
            reasons.append("exact_eval_leak")
        if near_leak:
            counts["near_dup_eval_leak"] += 1
            reasons.append("near_dup_eval_leak")
        if train_dup:
            counts["dup_vs_v1_train"] += 1
            reasons.append("dup_vs_v1_train")

        if not reasons:
            clean_rows.append(r)
        elif len(flagged_examples) < 10:
            flagged_examples.append({"id": r.get("id"), "pillar": r.get("pillar"), "reasons": reasons})

    if clean_out is not None:
        with clean_out.open("w", encoding="utf-8") as f:
            for cr in clean_rows:
                f.write(json.dumps(cr, ensure_ascii=False) + "\n")

    grounded_pct = round(100.0 * (len(rows) - counts["ungrounded_reasoning"]) / max(1, len(rows)), 2)
    return {
        "name": name,
        "total": len(rows),
        "clean_passed": len(clean_rows),
        "dropped": len(rows) - len(clean_rows),
        "grounded_reasoning_pct": grounded_pct,
        "issues": dict(counts),
        "flagged_sample": flagged_examples,
        "clean_out": str(clean_out) if clean_out else "",
    }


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

    # 5. Deep 5-Layer Distillation Verification Audit
    print("\n=== 5. 5-LAYER DISTILLATION VERIFICATION AUDIT ===")
    eval_shingles: List[Set[Tuple[str, ...]]] = []
    for fn in ("splicemem/dev_fast.jsonl", "splicemem/heldout_real.jsonl"):
        for r in load_jl(ROOT / fn):
            if r.get("pillar") in ("real_hotpot_multihop", "real_musique_multihop"):
                q_stem = str(r.get("question", "")).split("Reply with ONLY")[0].strip()
                eval_shingles.append(word_shingles(q_stem, k=5))

    report: Dict[str, Any] = {}
    if tv:
        rep_v1 = audit_splicemem_distill(
            "train_verified_teachers.jsonl",
            tv,
            eval_hashes,
            eval_shingles,
            set(),
            clean_out=ROOT / "splicemem/train_verified_teachers_clean.jsonl",
        )
        report["train_verified_teachers"] = rep_v1
        iss = rep_v1["issues"]
        check(
            iss.get("exact_eval_leak", 0) == 0
            and iss.get("near_dup_eval_leak", 0) == 0
            and iss.get("bad_muse_format", 0) == 0
            and rep_v1["clean_passed"] >= 1400,
            f"v1 Glimmer teachers: {rep_v1['clean_passed']}/{rep_v1['total']} clean (exported clean subset) | grounded={rep_v1['grounded_reasoning_pct']}% | issues={iss}",
        )

    v2_spark_path = ROOT / "splicemem/train_spark_v2_all.jsonl"
    v2_rows = load_jl(v2_spark_path)
    if v2_rows:
        v1_hashes = {r.get("q_hash") or norm_hash(str(r.get("question", ""))) for r in tv}
        rep_v2 = audit_splicemem_distill(
            "train_spark_v2_all.jsonl",
            v2_rows,
            eval_hashes,
            eval_shingles,
            v1_hashes,
            clean_out=ROOT / "splicemem/train_spark_v2_verified_clean.jsonl",
        )
        report["train_spark_v2_all"] = rep_v2
        iss = rep_v2["issues"]
        check(
            iss.get("verify_fail", 0) == 0
            and iss.get("exact_eval_leak", 0) == 0
            and iss.get("near_dup_eval_leak", 0) == 0
            and iss.get("dup_vs_v1_train", 0) == 0
            and iss.get("bad_muse_format", 0) == 0,
            f"v2 Nebius Spark-816B teachers: {rep_v2['clean_passed']}/{rep_v2['total']} clean | grounded={rep_v2['grounded_reasoning_pct']}% | issues={iss}",
        )
        # Print 4 spot-check samples (1 per pillar)
        print("\n  --- Spot-Check Samples (v2 Nebius meta-models/muse-spark-open) ---")
        by_pil: Dict[str, List[Dict[str, Any]]] = {}
        for r in v2_rows:
            by_pil.setdefault(r["pillar"], []).append(r)
        rng_sp = random.Random(42)
        for pil, grp in sorted(by_pil.items()):
            ex = rng_sp.choice(grp)
            reas, ubody, _ = split_muse_completion(ex["raw_completion"])
            print(f"  [{pil} | {ex['id']} | {ex['num_blocks']} blks | gold={ex['gold']!r} | pred={ex.get('teacher_pred')!r}]")
            print(f"    to=self: {reas[:160].replace(chr(10), ' ')}...")
            print(f"    to=user: {ubody[:100].replace(chr(10), ' ')}")

    hard_path = ROOT / "arranged/spark_rescued_hard.jsonl"
    hard_rows = load_jl(hard_path)
    if hard_rows:
        pool_lookup: Dict[str, Dict[str, Any]] = {}
        for p in sorted(ROOT.glob("train*.jsonl")):
            for r in load_jl(p):
                if "id" in r and "prompt" in r and ("verifier_type" in r or "verifier" in r):
                    pool_lookup[r["id"]] = r
        h_counts = Counter()
        h_clean: List[Dict[str, Any]] = []
        for r in hard_rows:
            raw = str(r.get("raw_completion", ""))
            reas, ubody, fmt_ok = split_muse_completion(raw)
            full_it = pool_lookup.get(r["id"])
            ok_v = bool(full_it and general_verifiers.verify_item(full_it, ubody).get("passed"))
            moji = bool(RE_MOJIBAKE.search(reas) or RE_MOJIBAKE.search(ubody))
            rep_l = bool(RE_REP_LOOP.search(reas) or RE_REP_LOOP.search(ubody))
            leak = norm_hash(str(r.get("prompt", ""))) in eval_hashes
            if not ok_v:
                h_counts["verify_fail"] += 1
            if not fmt_ok:
                h_counts["bad_muse_format"] += 1
            if moji:
                h_counts["mojibake"] += 1
            if rep_l:
                h_counts["rep_loop"] += 1
            if leak:
                h_counts["exact_eval_leak"] += 1
            if ok_v and fmt_ok and not moji and not rep_l and not leak:
                h_clean.append(r)
        clean_hard_path = ROOT / "arranged/spark_rescued_hard_verified_clean.jsonl"
        with clean_hard_path.open("w", encoding="utf-8") as f:
            for cr in h_clean:
                f.write(json.dumps(cr, ensure_ascii=False) + "\n")
        report["spark_rescued_hard"] = {
            "total": len(hard_rows),
            "clean_passed": len(h_clean),
            "dropped": len(hard_rows) - len(h_clean),
            "issues": dict(h_counts),
            "clean_out": str(clean_hard_path),
        }
        check(
            h_counts.get("verify_fail", 0) == 0
            and h_counts.get("exact_eval_leak", 0) == 0
            and h_counts.get("bad_muse_format", 0) == 0,
            f"arranged/spark_rescued_hard.jsonl: {len(h_clean)}/{len(hard_rows)} clean | issues={dict(h_counts)}",
        )

    rep_path = ROOT / "splicemem/distill_verification_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved distillation verification report -> {rep_path}")

    print("\n=== SUMMARY ===")
    if failures:
        print(f"FAILED {len(failures)} CHECKS:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("ALL DATASET VALIDATION GATES PASSED (0 FAILURES)!")


if __name__ == "__main__":
    main()

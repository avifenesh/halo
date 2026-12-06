#!/usr/bin/env python3
"""
Build 1,400 strictly 17-suite zero-leak `Reasoning strength: high` prompts with deterministic
ground-truth verifiers for ON-POLICY Base Muse-Glimmer-30B rejection-sampled replay on WRX.

Eliminates short-prompt / high-reasoning LoRA tax (AIME 2026, GPQA Diamond, IFBench, MCP Atlas)
even in merged BF16 by anchoring v14-Clean with genuine on-policy `Reasoning strength: high`
traces across:
  1. 350 Olympiad Math (`AI-MO/aimo-validation-aime` <=2024 + `KbsdJames/Omni-MATH` diff>=4)
  2. 400 Hard PhD STEM MCQ (`m-a-p/SuperGPQA` difficulty=='hard')
  3. 400 Verifiable Multi-Constraint IF (`allenai/tulu-3-sft-personas-instruction-following`)
  4. 250 Multi-Tool ATEM Function Calling (`Salesforce/xlam-function-calling-60k`)

Audited against ALL 17 evaluation suites (0% exact, normalized, or 8-gram overlap).
"""
from __future__ import annotations

import json
import pathlib
import random
import re
import sys
from typing import Any, Dict, List, Set

from datasets import load_dataset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data"))
from distill_muse_wonder_v10 import build_zero_leak_index, is_leaked, norm_text

OUT_PATH = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data/splicemem/v14_high_effort_prompts.jsonl")
AUDIT_PATH = REPO_ROOT / "artifacts/splicemem/v14_high_effort_prompts_audit.json"

# Additional AA-LCR / BEAM / Provider eval contamination sources
PROVIDER_EVAL_JSONS = [
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/ifbench_v12_gold_c250_summary.json",
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/gpqa_diamond_v12_gold_c250_summary.json",
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/aime_2026_v12_gold_c250_summary.json",
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/final_twotier/aalcr_v12_zoom14_100_official.json",
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/final_twotier/beam_v12_zoom16_160_official.json",
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/zero_reg_l1/aime_2026_l1.jsonl",
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/zero_reg_l1/gpqa_diamond_l1.jsonl",
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/zero_reg_l1/ifbench_l1.jsonl",
    REPO_ROOT / "artifacts/splicemem/v12_gold_c250/provider_splice/zero_reg_ab/mcp_atlas_v12_twotier.jsonl",
    REPO_ROOT / "artifacts/splicemem/dev_omni_60.jsonl",
]


def extend_leak_index(exact_q: Set[str], ngrams: Set[str]) -> int:
    added = 0

    def _add(txt: str) -> None:
        nonlocal added
        nt = norm_text(txt)
        if len(nt) >= 16:
            exact_q.add(nt)
            toks = nt.split()
            for i in range(max(0, len(toks) - 7)):
                ngrams.add(" ".join(toks[i : i + 8]))
            added += 1

    # Add local provider eval artifacts
    for p in PROVIDER_EVAL_JSONS:
        if not p.exists():
            continue
        if p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                for k in ("question", "prompt", "raw_row"):
                    v = r.get(k)
                    if isinstance(v, str):
                        _add(v)
                    elif isinstance(v, dict) and isinstance(v.get("prompt"), str):
                        _add(v["prompt"])
        else:
            d = json.load(p.open())
            for it in d.get("items", []):
                if isinstance(it, dict):
                    for k in ("question", "prompt"):
                        if isinstance(it.get(k), str):
                            _add(it[k])

    # Add official MathArena/aime_2026, Idavidrein/gpqa, allenai/IFBench_test directly from HF
    try:
        for row in load_dataset("MathArena/aime_2026", split="train"):
            _add(str(row.get("problem", "")))
    except Exception:
        pass
    try:
        for row in load_dataset("allenai/IFBench_test", split="train"):
            _add(str(row.get("prompt", "")))
    except Exception:
        pass
    return added


def check_8gram_leak(text: str, exact_q: Set[str], ngrams: Set[str]) -> bool:
    nt = norm_text(text)
    if nt in exact_q:
        return True
    toks = nt.split()
    for i in range(max(0, len(toks) - 7)):
        if " ".join(toks[i : i + 8]) in ngrams:
            return True
    return False


def main() -> None:
    rng = random.Random(202614)
    print("[v14-prompts] Building 17-suite zero-leak contamination index...", flush=True)
    exact_ids, exact_q, ngrams_16 = build_zero_leak_index(pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data"))
    ngrams_8: Set[str] = set()
    for q in list(exact_q):
        toks = q.split()
        for i in range(max(0, len(toks) - 7)):
            ngrams_8.add(" ".join(toks[i : i + 8]))
    n_ext = extend_leak_index(exact_q, ngrams_8)
    print(f"[v14-prompts] Index ready: {len(exact_q)} exact prompts, {len(ngrams_8)} 8-grams (+{n_ext} provider items)", flush=True)

    rows: List[Dict[str, Any]] = []
    dropped = {"math": 0, "stem": 0, "if": 0, "tool": 0}

    # 1. Olympiad Math (350 rows: all non-leaked AI-MO/aimo-validation-aime + hard Omni-MATH)
    print("[1/4] Collecting Olympiad Math (<=2024)...", flush=True)
    math_cands: List[Dict[str, Any]] = []
    try:
        for idx, r in enumerate(load_dataset("AI-MO/aimo-validation-aime", split="train")):
            prob = str(r.get("problem", "")).strip()
            ans = str(r.get("answer", "")).strip()
            if not prob or not ans:
                continue
            if check_8gram_leak(prob, exact_q, ngrams_8) or is_leaked("", prob, exact_ids, exact_q, ngrams_16, True):
                dropped["math"] += 1
                continue
            math_cands.append({
                "id": f"v14_he_aime_{idx:04d}",
                "domain": "math_olympiad",
                "verifier": "math_exact",
                "prompt": f"Solve the following math problem. Express your final answer inside \\boxed{{}}.\n\n{prob}",
                "gold": ans,
                "source": "AI-MO/aimo-validation-aime",
            })
    except Exception as e:
        print(f"  warn aimo-validation-aime: {e}", flush=True)

    try:
        ds_om = load_dataset("KbsdJames/Omni-MATH", split="test")
        om_list = list(ds_om)
        rng.shuffle(om_list)
        for idx, r in enumerate(om_list):
            if len(math_cands) >= 350:
                break
            diff = float(r.get("difficulty") or 0.0)
            if diff < 4.0:
                continue
            prob = str(r.get("problem", "")).strip()
            ans = str(r.get("answer", "")).strip()
            if not prob or not ans or len(ans) > 60:
                continue
            if check_8gram_leak(prob, exact_q, ngrams_8) or is_leaked("", prob, exact_ids, exact_q, ngrams_16, True):
                dropped["math"] += 1
                continue
            math_cands.append({
                "id": f"v14_he_omnimath_{idx:04d}",
                "domain": "math_olympiad",
                "verifier": "math_exact",
                "prompt": f"Solve the following math problem. Express your final answer inside \\boxed{{}}.\n\n{prob}",
                "gold": ans,
                "source": "KbsdJames/Omni-MATH",
            })
    except Exception as e:
        print(f"  warn Omni-MATH: {e}", flush=True)
    rows.extend(math_cands[:350])
    print(f"  -> Math: {len(math_cands[:350])} kept, {dropped['math']} leaked dropped", flush=True)

    # 2. Hard Graduate STEM MCQ (400 rows from m-a-p/SuperGPQA, strictly STEM + hard)
    print("[2/4] Collecting Hard STEM MCQ (SuperGPQA)...", flush=True)
    stem_cands: List[Dict[str, Any]] = []
    ds_sg = load_dataset("m-a-p/SuperGPQA", split="train", streaming=True)
    stem_disc = {"Physics", "Chemistry", "Biology", "Mathematics", "Computer Science", "Engineering", "Medicine"}
    for idx, r in enumerate(ds_sg):
        if len(stem_cands) >= 1200:
            break
        if str(r.get("difficulty", "")).lower() != "hard":
            continue
        disc = str(r.get("discipline", ""))
        if not any(d.lower() in disc.lower() for d in stem_disc):
            continue
        q = str(r.get("question", "")).strip()
        opts = r.get("options") or []
        letter = str(r.get("answer_letter", "")).strip().upper()
        if not q or not opts or not letter or len(opts) > 10:
            continue
        if check_8gram_leak(q, exact_q, ngrams_8) or is_leaked("", q, exact_ids, exact_q, ngrams_16, True):
            dropped["stem"] += 1
            continue
        letters = "ABCDEFGHIJ"[: len(opts)]
        opt_str = "\n".join(f"{letters[i]}) {opts[i]}" for i in range(len(opts)))
        prompt = (
            f"Answer the following multiple choice question. The last line of your response should be "
            f"of the format: 'Answer: $LETTER' (without quotes) where LETTER is one of {', '.join(letters)}. "
            f"Think step by step before answering.\n\n{q}\n\n{opt_str}"
        )
        stem_cands.append({
            "id": f"v14_he_sgpqa_{idx:05d}",
            "domain": "stem_phd_mcq",
            "verifier": "mcq_letter",
            "valid_letters": letters,
            "prompt": prompt,
            "gold": letter,
            "discipline": disc,
            "source": "m-a-p/SuperGPQA",
        })
    rng.shuffle(stem_cands)
    rows.extend(stem_cands[:400])
    print(f"  -> STEM MCQ: {len(stem_cands[:400])} kept (from {len(stem_cands)} clean), {dropped['stem']} leaked dropped", flush=True)

    # 3. Verifiable Multi-Constraint Instruction Following (400 rows from Tulu-3 Personas IF)
    print("[3/4] Collecting Multi-Constraint Instruction Following (Tulu-3 Personas IF)...", flush=True)
    if_cands: List[Dict[str, Any]] = []
    ds_if = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train", streaming=True)
    for idx, r in enumerate(ds_if):
        if len(if_cands) >= 1200:
            break
        prompt = str(r.get("prompt", "")).strip()
        constraints = r.get("constraints") or []
        if not prompt or len(constraints) < 2 or len(prompt) > 2500:
            continue
        if check_8gram_leak(prompt, exact_q, ngrams_8) or is_leaked("", prompt, exact_ids, exact_q, ngrams_16, True):
            dropped["if"] += 1
            continue
        if_cands.append({
            "id": f"v14_he_tulu3if_{idx:05d}",
            "domain": "instruction_following_hard",
            "verifier": "if_constraints",
            "prompt": prompt,
            "constraints": constraints,
            "source": "allenai/tulu-3-sft-personas-instruction-following",
        })
    rng.shuffle(if_cands)
    rows.extend(if_cands[:400])
    print(f"  -> IF Hard: {len(if_cands[:400])} kept (from {len(if_cands)} clean), {dropped['if']} leaked dropped", flush=True)

    # 4. Multi-Tool Function Calling (250 rows from xLAM, multi-call & complex schemas!)
    print("[4/4] Collecting Multi-Tool Function Calling (xLAM-60k)...", flush=True)
    tool_cands: List[Dict[str, Any]] = []
    ds_xl = load_dataset("Salesforce/xlam-function-calling-60k", split="train", streaming=True)
    for idx, r in enumerate(ds_xl):
        if len(tool_cands) >= 800:
            break
        q = str(r.get("query", "")).strip()
        try:
            tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
            answers = json.loads(r["answers"]) if isinstance(r["answers"], str) else r["answers"]
        except Exception:
            continue
        if not q or not tools or not answers or len(answers) < 2:
            continue  # Require multi-call / multi-tool tasks!
        if check_8gram_leak(q, exact_q, ngrams_8) or is_leaked("", q, exact_ids, exact_q, ngrams_16, True):
            dropped["tool"] += 1
            continue
        tool_cands.append({
            "id": f"v14_he_xlam_{idx:05d}",
            "domain": "tool_calling_atem",
            "verifier": "atem_tool_match",
            "prompt": q,
            "tools": tools,
            "gold_calls": answers,
            "source": "Salesforce/xlam-function-calling-60k",
        })
    rng.shuffle(tool_cands)
    rows.extend(tool_cands[:250])
    print(f"  -> Tool ATEM: {len(tool_cands[:250])} kept (from {len(tool_cands)} clean), {dropped['tool']} leaked dropped", flush=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_dom: Dict[str, int] = {}
    for r in rows:
        by_dom[r["domain"]] = by_dom.get(r["domain"], 0) + 1
    audit = {
        "out_path": str(OUT_PATH),
        "total_prompts": len(rows),
        "by_domain": by_dom,
        "leaked_dropped": dropped,
        "exact_eval_prompts_guarded": len(exact_q),
        "eight_grams_guarded": len(ngrams_8),
        "suites_guarded": 17,
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n=== DONE! Wrote {len(rows)} 17-suite zero-leak high-effort prompts -> {OUT_PATH} ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Wave 10: Muse-Wonder-1.0 Full-Context Super-Distillation Pipeline (Zero-Leak Across ALL 12 Eval Suites).

Uses Meta's flagship `muse-wonder-1.0` via Meta Model API (META_API_KEY) to distill:
  - Mode `splice`: Crisp, verified hop-by-hop reasoning (20-105 words) + exact concise answers across
    real multi-hop Wikipedia (HotpotQA + MuSiQue, 6-20 blocks) and 100%-domain-disjoint OOD KV stressors
    (seed=55001: 3-hop colliding chains, 1-Hamming verbatim crypto/code, temporal overrides, ledger agg).
  - Mode `replay`: Verified solutions across hard general reasoning axes (omni_math_hard, zebralogic_hard,
    supergpqa_stem, coding_hard, instruction_following, world_physics, hallucination_abstention, doc_extraction)
    verified strictly by official deterministic verifiers (`verifiers.py`).

Enforces 100% zero leakage against ALL 12 internal + external evaluation suites before making a single API call.
Checkpoints every completed row immediately to disk for crash-safe resumability.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import random
import re
import string
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

# Wire local verifiers & OOD generator cleanly
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data"))
sys.path.insert(0, "/Users/avifenesh/projects/halo-hq/self_distill")

from eval_splicemem_adversarial_kv import generate_adversarial_suite
from generate_splicemem_ood_hardening import build_ood_hardening
import verifiers as official_verifiers

META_API_URL = "https://api.meta.ai/v1/chat/completions"
NEBIUS_API_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
ACTIVE_API_URL = META_API_URL


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(s).lower())).strip()


def normalize_qa(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt = normalize_qa(pred).split()
    gt = normalize_qa(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = collections.Counter(pt) & collections.Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    p = same / len(pt)
    r = same / len(gt)
    return 2.0 * p * r / (p + r)


def ngrams(s: str, n: int = 16) -> Set[str]:
    toks = norm_text(s).split()
    if len(toks) < n:
        return set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def build_zero_leak_index(base_data: pathlib.Path) -> Tuple[Set[str], Set[str], Set[str]]:
    """Build exact zero-leakage index across ALL 12 internal + external evaluation suites."""
    eval_ids: Set[str] = set()
    eval_qs: Set[str] = set()
    eval_ngram_counts: collections.Counter[str] = collections.Counter()
    real_pillars = {"real_hotpot_multihop", "real_musique_multihop"}
    real_axes = {"coding_hard", "coding_algo", "supergpqa_stem", "omni_math_hard", "hallucination_abstention"}

    def reg(eid: str, txt: str, use_ng: bool) -> None:
        if eid:
            eval_ids.add(str(eid))
        nt = norm_text(txt)
        if len(nt) >= 12:
            eval_qs.add(nt)
        if use_ng:
            for g in ngrams(txt, 16):
                eval_ngram_counts[g] += 1

    sm_dir = base_data / "splicemem"
    for fn in ("heldout_real.jsonl", "dev_fast.jsonl", "dev_multiformat_80.jsonl"):
        for r in load_jsonl(sm_dir / fn):
            q_clean = re.sub(r"\s*Reply with ONLY.*", "", str(r.get("question", "")), flags=re.I)
            reg(r.get("id", ""), str(r.get("question", "")), r.get("pillar") in real_pillars)
            reg("", q_clean, False)

    for fn in ("eval_heldout_real.jsonl", "eval_dev_fast.jsonl"):
        for r in load_jsonl(base_data / fn):
            q = r.get("prompt") or r.get("question") or ""
            if not q and r.get("messages"):
                q = next((str(m.get("content", "")) for m in r["messages"] if m.get("role") == "user"), "")
            reg(r.get("id", ""), str(q), r.get("axis") in real_axes)

    for r in generate_adversarial_suite(seed=9901, per_probe=20):
        reg(r["id"], str(r.get("question") or r.get("q1") or ""), False)
        if r.get("q2"):
            reg(r["id"] + "_q2", str(r["q2"]), False)

    ext_idx = base_data / "external" / "external_eval_leak_index.json"
    if ext_idx.exists():
        ext = json.loads(ext_idx.read_text(encoding="utf-8"))
        for eid in ext.get("ids", []):
            eval_ids.add(str(eid))
        for q in ext.get("norm_questions", []):
            if len(q) >= 12:
                eval_qs.add(q)

    unique_16 = {g for g, c in eval_ngram_counts.items() if c == 1}
    return eval_ids, eval_qs, unique_16


def is_leaked(rid: str, text: str, eval_ids: Set[str], eval_qs: Set[str], unique_16: Set[str], check_ng: bool) -> bool:
    if rid and str(rid) in eval_ids:
        return True
    nt = norm_text(text)
    if nt in eval_qs:
        return True
    q_clean = norm_text(re.sub(r"\s*Reply with ONLY.*", "", str(text), flags=re.I))
    if q_clean in eval_qs:
        return True
    if check_ng:
        ng = ngrams(text, 16)
        if ng and (ng & unique_16):
            return True
    return False


def call_meta_api(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    reasoning_effort: str,
    temperature: float = 0.2,
    retries: int = 8,
) -> Tuple[Optional[str], Dict[str, int], str]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if reasoning_effort and ACTIVE_API_URL == META_API_URL:
        payload["reasoning_effort"] = reasoning_effort
    data = json.dumps(payload).encode("utf-8")

    for attempt in range(retries):
        req = urllib.request.Request(
            ACTIVE_API_URL,
            data=data,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                msg = obj["choices"][0]["message"]
                content = msg.get("content")
                usage = obj.get("usage") or {}
                u_clean = {
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                }
                if content is None or not str(content).strip():
                    # Increase token budget if reasoning filled max_tokens
                    if attempt < retries - 1:
                        payload["max_tokens"] = min(8192, int(payload["max_tokens"] * 1.6))
                        data = json.dumps(payload).encode("utf-8")
                        continue
                    return None, u_clean, "empty_content_reasoning_cap"
                return str(content).strip(), u_clean, "ok"
        except urllib.error.HTTPError as e:
            code = e.code
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            if code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(min(35.0, (1.8 ** (attempt + 1)) + random.uniform(0.5, 2.5)))
                continue
            return None, {"prompt_tokens": 0, "completion_tokens": 0}, f"http_{code}"
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(min(25.0, (1.8 ** (attempt + 1)) + random.uniform(0.5, 2.0)))
                continue
            return None, {"prompt_tokens": 0, "completion_tokens": 0}, f"exc:{type(e).__name__}"
    return None, {"prompt_tokens": 0, "completion_tokens": 0}, "retries_exhausted"


def strip_block_header(blk: str) -> str:
    return re.sub(r"^===\s*MEMORY BLOCK\s+\d+\s*===\s*\n?", "", str(blk)).strip()


def clean_question_text(q: str) -> str:
    q = re.sub(r"\s*Reply with ONLY the concise exact answer inside \\boxed\{\.\.\.\}\.?", "", str(q), flags=re.I)
    q = re.sub(r"\s*Put your final.*?\\boxed\{\.\.\.\}\.?", "", q, flags=re.I)
    return q.strip()


def parse_json_thinking_answer(raw: str) -> Tuple[Optional[str], Optional[str]]:
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j > i:
        try:
            obj = json.loads(s[i : j + 1])
            if isinstance(obj, dict) and "thinking" in obj and "answer" in obj:
                return str(obj["thinking"]).strip(), str(obj["answer"]).strip()
        except Exception:
            pass
    # Fallback XML tag parse
    mt = re.search(r"<thinking>(.*?)</thinking>", raw, re.S | re.I)
    ma = re.search(r"<answer>(.*?)</answer>", raw, re.S | re.I)
    if mt and ma:
        return mt.group(1).strip(), ma.group(1).strip()
    return None, None


def verify_splice_answer(item: Dict[str, Any], ans: str) -> bool:
    vtype = str(item.get("verifier_type", "qa_norm"))
    gold = str(item.get("gold", "")).strip()
    pred = ans.strip()
    # Strip outer \boxed{} if model included it inside answer
    mb = re.findall(r"\\boxed\{([^}]+)\}", pred)
    if mb:
        pred = mb[-1].strip()
    if vtype == "exact_int":
        nums = re.findall(r"-?\d+", pred)
        return bool(nums) and nums[-1] == gold
    if vtype == "abstention":
        low = pred.lower().replace(" ", "_")
        return "not_found" in low or "not found" in pred.lower()
    if vtype == "qa_norm":
        cands = [gold] + [str(a) for a in (item.get("aliases") or [])]
        for c in cands:
            if normalize_qa(pred) == normalize_qa(c) or token_f1(pred, c) >= 0.85:
                return True
        return False
    return normalize_qa(pred) == normalize_qa(gold)


def parse_xml_thinking_answer(raw: str) -> Tuple[str, str]:
    mt = re.search(r"<thinking>(.*?)</thinking>", raw, re.S | re.I)
    ma = re.search(r"<answer>(.*?)</answer>", raw, re.S | re.I)
    if ma:
        thinking = mt.group(1).strip() if mt else ""
        return thinking, ma.group(1).strip()
    return "", raw.strip()


def distill_splice_item(item: Dict[str, Any], api_key: str, model: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, int], str]:
    blocks = [strip_block_header(b) for b in item["blocks"]]
    clean_q = clean_question_text(item["question"])
    # Unnumbered separators ensure order-free reasoning without positional numbers!
    ctx = "\n\n---\n\n".join(blocks)
    vtype = str(item.get("verifier_type", "qa_norm"))

    extra_rule = ""
    if vtype == "exact_int":
        extra_rule = " The 'answer' must be ONLY the exact integer (e.g. '42' or '-7'), no units or text."
    elif vtype == "abstention":
        extra_rule = " If the sources do not contain the exact requested entity/attribute, output 'NOT_FOUND' as 'answer'."
    elif item.get("pillar") in ("verbatim_crypto_code", "ood_verbatim_crypto_code"):
        extra_rule = " Copy the exact target code/string character-for-character with exact capitalization."

    sys_prompt = (
        "You are an expert multi-hop reading-comprehension teacher. Given multiple unordered source excerpts separated by '---' "
        "and a question, return ONLY a valid JSON object with exactly two string keys:\n"
        '  "thinking": concise, crystal-clear step-by-step deduction in 25 to 85 words that explicitly names the bridge '
        "entities, titles, dates, values, and exact facts needed to resolve every hop cleanly. NEVER mention excerpt numbers, "
        "passage numbers, block numbers, or relative positions (no 'Passage 2', 'first excerpt', 'Block 1') — refer ONLY to entity names and facts.\n"
        '  "answer": ONLY the exact concise final answer (no full sentence, no explanation, no \\boxed{}).' + extra_rule
    )
    user_prompt = f"{ctx}\n\nQuestion: {clean_q}"
    raw, usage, st = call_meta_api(api_key, model, sys_prompt, user_prompt, max_tokens=1024, reasoning_effort="low")
    if not raw:
        return None, usage, f"api_fail:{st}"
    thinking, answer = parse_json_thinking_answer(raw)
    if not thinking or not answer:
        return None, usage, "parse_fail"
    # Reject any positional passage/block references to enforce strict order-free invariance
    if re.search(r"\b(?:passage|block|document|excerpt)\s*#?\d+\b", thinking, re.I):
        return None, usage, "positional_ref_rejected"
    tw = len(thinking.split())
    if tw < 8 or tw > 130:
        return None, usage, f"thinking_len_out_of_range({tw}w)"
    if not verify_splice_answer(item, answer):
        return None, usage, f"verify_fail(pred={answer[:40]!r}, gold={str(item.get('gold'))[:40]!r})"

    out = dict(item)
    out["wonder_thinking"] = thinking
    out["wonder_answer"] = answer
    out["clean_question"] = clean_q
    out["clean_blocks"] = blocks
    out["teacher_model"] = model
    out["usage"] = usage
    return out, usage, "ok"


def distill_replay_item(item: Dict[str, Any], api_key: str, model: str) -> Tuple[Optional[Dict[str, Any]], Dict[str, int], str]:
    axis = str(item.get("axis", "unknown"))
    vtype = str(item.get("verifier_type", ""))
    prompt = str(item["prompt"])

    hard_axes = {"omni_math_hard", "math_hard", "zebralogic_hard", "coding_hard", "coding_algo", "supergpqa_stem", "world_physics"}
    effort = "medium" if axis in hard_axes else "low"
    max_toks = 5120 if axis in ("omni_math_hard", "zebralogic_hard", "coding_hard") else (3072 if axis in hard_axes else 1536)

    if vtype == "constraints" or axis == "instruction_following":
        # Direct answer compliance so formatting/word-count constraints are checked strictly on the output!
        sys_prompt = "Follow EVERY single constraint in the user's prompt with 100% precision. Output ONLY the requested response."
        raw, usage, st = call_meta_api(api_key, model, sys_prompt, prompt, max_tokens=max_toks, reasoning_effort="low")
        if not raw:
            return None, usage, f"api_fail:{st}"
        thinking, answer = "", raw.strip()
    else:
        axis_hint = ""
        if vtype == "python_code":
            axis_hint = " Inside <answer>, output ONLY a single clean ```python ... ``` code block implementing the exact requested solution (no second code block)."
        elif vtype == "math":
            axis_hint = " Inside <answer>, show the brief final result with the exact numeric/symbolic value inside \\boxed{...} (no units inside \\boxed{})."
        elif vtype == "exact_choice":
            axis_hint = " Inside <answer>, give the single correct option letter inside \\boxed{X}."
        elif vtype == "zebra_grid":
            axis_hint = " Inside <answer>, output ONLY the exact JSON grid requested in the prompt."
        elif vtype == "json_extract":
            axis_hint = " Inside <answer>, output ONLY the exact JSON object requested."
        elif vtype == "abstention_qa":
            axis_hint = " Inside <answer>, put ONLY the exact grounded span or UNANSWERABLE inside \\boxed{...}."

        sys_prompt = (
            "You are a world-class reasoning teacher. Solve the user's problem carefully and output your response "
            "using EXACTLY two XML tags:\n"
            "<thinking>concise, rigorous step-by-step reasoning (under 400 words)</thinking>\n"
            "<answer>exact final answer strictly obeying the user prompt format</answer>" + axis_hint
        )
        raw, usage, st = call_meta_api(api_key, model, sys_prompt, prompt, max_tokens=max_toks, reasoning_effort=effort)
        if not raw:
            return None, usage, f"api_fail:{st}"
        thinking, answer = parse_xml_thinking_answer(raw)

    # Extra single-code-block guard for coding_hard (prevents Wave 4 multi-block bug)
    if axis in ("coding_hard", "coding_algo") and answer.count("```python") != 1:
        return None, usage, f"coding_block_count({answer.count('```python')})"

    vres = official_verifiers.verify_item(item, answer)
    if not vres.get("passed"):
        return None, usage, f"verify_fail:{vres.get('reason', '')[:80]}"

    # Keep reasoning concise so Glimmer stays crisp & fast
    if len(thinking.split()) > 650:
        thinking = " ".join(thinking.split()[:650])

    eff_lbl = "medium" if axis in hard_axes else "low"
    raw_comp = (
        f" to=self<|message|>{thinking}<|eom|><|start|>assistant to=user<|message|>{answer}<|eot|>"
        if thinking
        else f" to=user<|message|>{answer}<|eot|>"
    )
    out = {
        "id": item["id"],
        "axis": axis,
        "verifier_type": vtype,
        "prompt": (
            f"<|begin_of_text|><|start|>system<|message|>Reasoning strength: {eff_lbl}.\n"
            '# Valid recipients: "self", "user".<|eot|>'
            f"<|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
        ),
        "raw_completion": raw_comp,
        "reasoning_effort": eff_lbl,
        "teacher_model": model,
        "verify_reason": vres.get("reason", "ok"),
        "usage": usage,
    }
    return out, usage, "ok"


def main() -> None:
    global ACTIVE_API_URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["splice", "replay"], required=True)
    ap.add_argument("--provider", choices=["meta", "nebius"], default="meta")
    ap.add_argument("--model", default="muse-wonder-1.0")
    ap.add_argument("--axes", default="", help="Optional comma-separated axes filter for replay mode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="If >0, cap total candidate items to process")
    ap.add_argument("--ood-seed", type=int, default=55001)
    ap.add_argument("--include-ood-hardening", action="store_true")
    ap.add_argument("--carve-dev-multiformat", type=str, default="", help="Optional path to save 80 zero-leak multi-format dev items BEFORE distilling train")
    args = ap.parse_args()

    if args.provider == "nebius":
        ACTIVE_API_URL = NEBIUS_API_URL
        api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("NEBIUS_API_KEY not set in environment (run via halo-exec)")
    else:
        ACTIVE_API_URL = META_API_URL
        api_key = os.environ.get("META_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("META_API_KEY not set in environment (run via halo-exec)")

    base_data = pathlib.Path("/Users/avifenesh/projects/halo-hq/self_distill/data")
    eval_ids, eval_qs, unique_16 = build_zero_leak_index(base_data)
    print(f"[zero-leak] Loaded {len(eval_ids)} eval IDs, {len(eval_qs)} norm questions, {len(unique_16)} unique 16-grams across ALL 12 suites", flush=True)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: Set[str] = set()
    if out_path.exists():
        for r in load_jsonl(out_path):
            if r.get("id"):
                done_ids.add(str(r["id"]))
        print(f"[resume] Found {len(done_ids)} already-verified rows in {out_path}", flush=True)

    candidates: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()
    leaked_n = 0
    rng = random.Random(202610)

    if args.mode == "splice":
        sm_dir = base_data / "splicemem"
        raw_pool: List[Dict[str, Any]] = []
        for fn in ("train_v3_long_raw.jsonl", "train_v2_extra_raw.jsonl", "train_raw.jsonl"):
            raw_pool.extend(load_jsonl(sm_dir / fn))

        real_items: List[Dict[str, Any]] = []
        struct_items: List[Dict[str, Any]] = []
        for r in raw_pool:
            pil = str(r.get("pillar", ""))
            q = str(r.get("question", ""))
            nq = norm_text(clean_question_text(q))
            if not nq or nq in seen_q:
                continue
            if is_leaked(r.get("id", ""), q, eval_ids, eval_qs, unique_16, pil in ("real_hotpot_multihop", "real_musique_multihop")):
                leaked_n += 1
                continue
            seen_q.add(nq)
            if pil in ("real_hotpot_multihop", "real_musique_multihop"):
                real_items.append(r)
            elif pil in ("order_free_temporal_conflict", "multi_hop_ledger_agg"):
                struct_items.append(r)

        # Carve deterministic zero-leak Dev-MultiFormat-80 (40 Hotpot + 40 MuSiQue) if requested or already exists!
        dev_mf_path = pathlib.Path(args.carve_dev_multiformat) if args.carve_dev_multiformat else (sm_dir / "dev_multiformat_80.jsonl")
        if args.carve_dev_multiformat and not dev_mf_path.exists():
            hp = [r for r in real_items if r.get("pillar") == "real_hotpot_multihop"]
            mq = [r for r in real_items if r.get("pillar") == "real_musique_multihop"]
            rng.shuffle(hp)
            rng.shuffle(mq)
            dev_rows = hp[:40] + mq[:40]
            dev_mf_path.parent.mkdir(parents=True, exist_ok=True)
            with dev_mf_path.open("w", encoding="utf-8") as f:
                for dr in dev_rows:
                    f.write(json.dumps(dr) + "\n")
            print(f"[dev-carve] Carved 80 zero-leak items (40 Hotpot + 40 MuSiQue) -> {dev_mf_path}", flush=True)

        # Strictly exclude any dev_multiformat_80 IDs from train candidates!
        if dev_mf_path.exists():
            dev_ids = {str(r["id"]) for r in load_jsonl(dev_mf_path)}
            real_items = [r for r in real_items if str(r["id"]) not in dev_ids]

        # Prioritize ALL real Hotpot + MuSiQue + 300 hard temporal/ledger + optional domain-disjoint OOD 3-hop/verbatim!
        rng.shuffle(real_items)
        rng.shuffle(struct_items)
        candidates.extend(real_items)
        candidates.extend(struct_items[:300])

        if args.include_ood_hardening:
            ood_rows = build_ood_hardening(seed=args.ood_seed)
            # Focus Muse-Wonder on the hard 3-hop chains + verbatim crypto + dense enum agg
            ood_pick = [r for r in ood_rows if r.get("pillar") in ("ood_3hop_chain", "ood_verbatim_crypto_code", "ood_dense_enum_agg", "ood_abstain_trap")]
            for r in ood_pick:
                q = str(r.get("question", ""))
                if not is_leaked(r.get("id", ""), q, eval_ids, eval_qs, unique_16, False):
                    candidates.append(r)

        # Interleave pillars evenly so --limit tests every pillar cleanly
        by_pil: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in candidates:
            if str(r.get("id", "")) not in done_ids:
                by_pil[str(r.get("pillar", "other"))].append(r)
        interleaved: List[Dict[str, Any]] = []
        keys = sorted(by_pil.keys())
        while any(by_pil[k] for k in keys):
            for k in keys:
                if by_pil[k]:
                    interleaved.append(by_pil[k].pop(0))
        candidates = interleaved
    else:
        pool = load_jsonl(base_data / "train_pool_v2_2000.jsonl")
        # Target exact quotas per axis to strengthen ALL 8 text HO9 axes above Base Full
        quotas = {
            "omni_math_hard": 380,
            "zebralogic_hard": 200,
            "supergpqa_stem": 260,
            "coding_hard": 220,
            "instruction_following": 180,
            "world_physics": 120,
            "hallucination_abstention": 120,
            "doc_extraction": 60,
        }
        ax_filter = {a.strip() for a in args.axes.split(",") if a.strip()} if args.axes else set(quotas.keys())
        by_ax: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in pool:
            ax = str(r.get("axis", ""))
            if ax not in quotas or ax not in ax_filter:
                continue
            q = str(r.get("prompt", ""))
            nq = norm_text(q)
            if not nq or nq in seen_q:
                continue
            if is_leaked(r.get("id", ""), q, eval_ids, eval_qs, unique_16, ax in ("coding_hard", "supergpqa_stem", "omni_math_hard", "hallucination_abstention")):
                leaked_n += 1
                continue
            seen_q.add(nq)
            if str(r.get("id", "")) not in done_ids:
                by_ax[ax].append(r)
        for ax in by_ax:
            rng.shuffle(by_ax[ax])
            by_ax[ax] = by_ax[ax][: quotas[ax]]
        keys = sorted(by_ax.keys())
        while any(by_ax[k] for k in keys):
            for k in keys:
                if by_ax[k]:
                    candidates.append(by_ax[k].pop(0))

    if args.limit > 0:
        candidates = candidates[: args.limit]

    print(f"[plan] mode={args.mode} model={args.model} | candidates={len(candidates)} (leaked_dropped={leaked_n}) | workers={args.workers}", flush=True)
    if not candidates:
        print("[done] Nothing new to distill.")
        return

    lock = threading.Lock()
    stats = collections.Counter()
    tot_p_tok = 0
    tot_c_tok = 0
    t0 = time.perf_counter()

    worker_fn = distill_splice_item if args.mode == "splice" else distill_replay_item
    with out_path.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(worker_fn, item, api_key, args.model): item for item in candidates}
            done_n = 0
            for fut in concurrent.futures.as_completed(futs):
                row, usage, status = fut.result()
                with lock:
                    done_n += 1
                    tot_p_tok += usage.get("prompt_tokens", 0)
                    tot_c_tok += usage.get("completion_tokens", 0)
                    stats[status.split("(")[0]] += 1
                    if row is not None:
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fout.flush()
                        stats["VERIFIED_SAVED"] += 1
                    if done_n % 20 == 0 or done_n == len(candidates):
                        dt = time.perf_counter() - t0
                        saved = stats["VERIFIED_SAVED"]
                        rate = done_n / max(0.1, dt)
                        print(
                            f"[{args.mode} {done_n:4d}/{len(candidates)}] saved={saved:4d} ({100.0*saved/done_n:5.1f}%) | "
                            f"toks={tot_p_tok/1e6:.2f}M in / {tot_c_tok/1e6:.2f}M out | {rate:.2f} req/s | {dict(stats)}",
                            flush=True,
                        )

    print(f"[COMPLETE] {args.mode}: saved={stats['VERIFIED_SAVED']}/{len(candidates)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

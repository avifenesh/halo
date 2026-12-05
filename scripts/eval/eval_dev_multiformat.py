#!/usr/bin/env python3
"""
Fast 1-GPU Zero-Leak Multi-Format Dev Evaluator (`dev_multiformat_80.jsonl`).

Evaluates any checkpoint or PEFT LoRA on 80 held-out real Wikipedia multi-hop items
(40 HotpotQA + 40 MuSiQue, strictly 0% overlap with train & ALL external LongBench suites)
formatted in external RAG multi-passage style (`Passage 1:\n...`, plain concise QA without
`\\boxed{}`, `max_new_tokens=192`, greedy decode) — serving as a strict zero-leak proxy
for external LongBench during dense checkpoint & soup selection.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import string
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_splicemem_longctx import encode_blocks_fast, greedy_decode_from_cache, splice_blocks


def strip_hdr(b: str) -> str:
    return re.sub(r"^===\s*MEMORY BLOCK\s+\d+\s*===\s*\n?", "", str(b)).strip()


def clean_q(q: str) -> str:
    q = re.sub(r"\s*Reply with ONLY the concise exact answer inside \\boxed\{\.\.\.\}\.?", "", str(q), flags=re.I)
    return q.strip()


def norm_ans(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def score_f1_em(pred: str, gold: str, aliases: List[str] | None = None) -> Tuple[float, float]:
    cands = [gold] + [str(a) for a in (aliases or [])]
    pt = norm_ans(pred).split()
    best_f1 = 0.0
    best_em = 0.0
    for g in cands:
        if norm_ans(pred) == norm_ans(g):
            best_em = 1.0
        gt = norm_ans(g).split()
        if not pt or not gt:
            f1 = float(pt == gt)
        else:
            common = collections.Counter(pt) & collections.Counter(gt)
            same = sum(common.values())
            if same == 0:
                f1 = 0.0
            else:
                p = same / len(pt)
                r = same / len(gt)
                f1 = 2.0 * p * r / (p + r)
        best_f1 = max(best_f1, f1)
    return best_f1, best_em


def extract_user_answer(raw: str) -> str:
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw, re.S)
    seg = m_user.group(1) if m_user else raw
    seg = seg.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()
    mb = re.findall(r"\\boxed\{([^}]+)\}", seg)
    if mb:
        return mb[-1].strip()
    seg = re.sub(r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is)?\s*[:\-]\s*", "", seg, flags=re.I).strip()
    lines = [ln.strip() for ln in seg.splitlines() if ln.strip()]
    return lines[0] if lines else seg


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--lora-path", default="")
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--include-full", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0", local_files_only=True
    )
    if args.lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora_path).merge_and_unload()
    model.eval()
    lm = model.model.language_model
    global_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "full_attention"]
    stop_ids = {tok.eos_token_id}
    for s in ("<|eot|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    sys_prefix = (
        "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
        '# Valid recipients: "self", "user".\n'
        "Answer the question based on the given passages. Only give the concise answer and do not output any other words.<|eot|>"
        "<|start|>user<|message|>Here are the source passages:\n\n"
    )
    prefix_ids = tok(sys_prefix, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
    p_len = prefix_ids.shape[1]

    items = [json.loads(l) for l in pathlib.Path(args.data).open(encoding="utf-8") if l.strip()]
    recs: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        blocks = [f"Passage {i + 1}:\n{strip_hdr(b)}\n\n" for i, b in enumerate(it["blocks"])]
        q_txt = f"\nQuestion: {clean_q(it['question'])}\nAnswer:<|eot|><|start|>assistant"
        blk_ids = [tok(b, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0") for b in blocks]
        q_ids = tok(q_txt, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
        m = len(blk_ids)

        pc, pb = encode_blocks_fast(lm, prefix_ids, blk_ids, global_layers, batch_size=8)
        ca = splice_blocks(pc, pb, global_layers, list(range(m)))
        gen_a, ttft_a = greedy_decode_from_cache(model, lm, q_ids, ca, p_len, args.max_new_tokens, stop_ids, True)
        del ca
        cb = splice_blocks(pc, pb, global_layers, list(reversed(range(m))))
        gen_b, _ = greedy_decode_from_cache(model, lm, q_ids, cb, p_len, args.max_new_tokens, stop_ids, True)
        del cb, pc, pb

        raw_a = tok.decode(gen_a, skip_special_tokens=False)
        raw_b = tok.decode(gen_b, skip_special_tokens=False)
        pa = extract_user_answer(raw_a)
        pb_ans = extract_user_answer(raw_b)
        f1_a, em_a = score_f1_em(pa, str(it["gold"]), it.get("aliases"))
        f1_b, em_b = score_f1_em(pb_ans, str(it["gold"]), it.get("aliases"))
        perm_ok = (norm_ans(pa) == norm_ans(pb_ans)) or (em_a > 0.5 and em_b > 0.5)

        rec: Dict[str, Any] = {
            "id": it["id"],
            "pillar": it.get("pillar", ""),
            "gold": str(it["gold"]),
            "pred_a": pa,
            "pred_b": pb_ans,
            "f1_a": round(f1_a, 4),
            "em_a": em_a,
            "f1_b": round(f1_b, 4),
            "em_b": em_b,
            "perm_ok": perm_ok,
            "tok_a": len(gen_a),
            "hit_cap_a": len(gen_a) >= args.max_new_tokens,
            "ttft_ms": round(ttft_a, 1),
        }

        if args.include_full:
            from transformers.cache_utils import DynamicCache
            full_ids = torch.cat([prefix_ids] + blk_ids + [q_ids], dim=1)
            fc = DynamicCache(config=lm.config)
            tot_f = full_ids.shape[1]
            h_f = None
            for cs in range(0, tot_f, 4096):
                ce = min(tot_f, cs + 4096)
                out_f = lm(
                    input_ids=full_ids[:, cs:ce],
                    position_ids=torch.arange(cs, ce, device="cuda:0").unsqueeze(0),
                    cache_position=torch.arange(cs, ce, device="cuda:0"),
                    past_key_values=fc,
                    use_cache=True,
                )
                fc = out_f.past_key_values
                if ce == tot_f:
                    h_f = out_f.last_hidden_state[:, -1:, :]
                del out_f
            lg = lm.config.final_logit_softcapping * torch.tanh(
                (model.lm_head(h_f) * lm.config.output_multiplier) / lm.config.final_logit_softcapping
            )
            tid = int(lg[0, 0].argmax(dim=-1).item())
            f_pos = tot_f
            gen_f = []
            for _ in range(args.max_new_tokens):
                gen_f.append(tid)
                if tid in stop_ids:
                    break
                out_s = lm(
                    input_ids=torch.tensor([[tid]], device="cuda:0"),
                    position_ids=torch.tensor([[f_pos]], device="cuda:0"),
                    cache_position=torch.tensor([f_pos], device="cuda:0"),
                    past_key_values=fc,
                    use_cache=True,
                )
                hs = out_s.last_hidden_state[:, -1:, :]
                lg = lm.config.final_logit_softcapping * torch.tanh(
                    (model.lm_head(hs) * lm.config.output_multiplier) / lm.config.final_logit_softcapping
                )
                tid = int(lg[0, 0].argmax(dim=-1).item())
                fc = out_s.past_key_values
                f_pos += 1
            del fc
            pf = extract_user_answer(tok.decode(gen_f, skip_special_tokens=False))
            f1_f, em_f = score_f1_em(pf, str(it["gold"]), it.get("aliases"))
            rec["pred_full"] = pf
            rec["f1_full"] = round(f1_f, 4)
            rec["em_full"] = em_f
            rec["tok_full"] = len(gen_f)
            rec["hit_cap_full"] = len(gen_f) >= args.max_new_tokens

        recs.append(rec)

    n = max(1, len(recs))
    summary: Dict[str, Any] = {
        "model_path": args.model_path,
        "lora_path": args.lora_path or None,
        "n": len(recs),
        "splice_f1_a": round(100.0 * sum(r["f1_a"] for r in recs) / n, 2),
        "splice_em_a": round(100.0 * sum(r["em_a"] for r in recs) / n, 2),
        "splice_f1_b": round(100.0 * sum(r["f1_b"] for r in recs) / n, 2),
        "perm_agree_pct": round(100.0 * sum(r["perm_ok"] for r in recs) / n, 2),
        "avg_tok_a": round(sum(r["tok_a"] for r in recs) / n, 1),
        "hit_cap_pct_a": round(100.0 * sum(r["hit_cap_a"] for r in recs) / n, 1),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    if args.include_full:
        summary["full_f1"] = round(100.0 * sum(r["f1_full"] for r in recs) / n, 2)
        summary["full_em"] = round(100.0 * sum(r["em_full"] for r in recs) / n, 2)
        summary["hit_cap_pct_full"] = round(100.0 * sum(r["hit_cap_full"] for r in recs) / n, 1)

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps({"summary": summary, "records": recs}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

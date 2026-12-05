#!/usr/bin/env python3
"""
Provider-Selected Official Benchmarks under 13L-NoPE SWA-Dropped Splice Mode (#3 SpliceMem).

Evaluates our fine-tuned SpliceMem model (e.g. SpliceMem-v12-Gold checkpoint-250) strictly in
13L-NoPE SWA-dropped Splice mode (physically discarding ALL 39 local SWA KV layers of the user
prompt AND visual image tokens before generating token 0, keeping ONLY the 13 global NoPE layers
{3,7,...,51} = 4.0x prompt/image KV compression!) under Meta's official Muse-Glimmer-30B High
Reasoning methodology (muse-glimmer-methodology.pdf):
  - Reasoning strength: high
  - temperature = 1.0, top_p = 0.95, top_k = 64

Supported official benchmarks (zero Docker, 100% deterministic official verifiers):
  1. ifbench       — allenai/IFBench (official bundled 294 tasks, or allenai/IFBench_test)
                     Meta Base Muse-Glimmer-30B High = 77.0%
  2. gpqa_diamond  — Idavidrein/gpqa gpqa_diamond.csv (198 PhD STEM MCQs)
                     Meta Base Muse-Glimmer-30B High = 83.5%
  3. aime_2026     — MathArena/aime_2026 (30 competition math problems)
                     Meta Base Muse-Glimmer-30B High = 94.7%
  4. mmmu_pro      — MMMU/MMMU_Pro standard (10 options) (1,730 multimodal image+text MCQs)
                     Meta Base Muse-Glimmer-30B High = 74.0%

Engine:
  - True 13L-NoPE SWA-dropped prefill (text & ViT-G/14 multimodal images!)
  - Batched DynamicCache decode with active-slot compaction (zero wasted compute on finished slots)
  - Multi-GPU sharding (--shard-idx / --num-shards) + per-batch resumable JSONL checkpointing
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import pathlib
import random
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
from transformers.cache_utils import DynamicCache

META_OFFICIAL_BASELINES = {
    "ifbench": 77.0,
    "gpqa_diamond": 83.5,
    "aime_2026": 94.7,
    "mmmu_pro": 74.0,
}


def parse_glimmer_completion(raw: str) -> Tuple[str, str]:
    reasoning = ""
    m_self = re.search(r"to=self<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|$)", raw, re.S)
    if m_self:
        reasoning = m_self.group(1).strip()
    m_user = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw, re.S)
    if m_user:
        answer = m_user.group(1).strip()
    elif m_self:
        answer = ""
    else:
        answer = raw.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()
    return reasoning, answer


def extract_mcq_letter(text: str, valid_letters: str = "ABCD") -> str:
    if not text:
        return ""
    cls = f"[{valid_letters}]"
    # 1. Explicit "Answer: X" / "Final Answer: (X)" / "**Answer:** X"
    patterns = [
        rf"(?i)(?:final\s+)?answer\s*(?:is)?\s*[:=\-]\s*\*?\*?\(?({cls})\)?\*?\*?(?:\b|$)",
        rf"\\boxed\{{\s*(?:\\text\{{\s*)?\(?({cls})\)?\.?\s*\}}?\s*\}}",
        rf"(?i)(?:the\s+correct\s+(?:answer|option|choice)\s+is)\s*\*?\*?\(?({cls})\)?\*?\*?(?:\b|$)",
        rf"(?i)\*\*({cls})\*\*\s*$",
        rf"(?m)^\s*\(?({cls})\)?\.?\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, text)
        if matches:
            return matches[-1].upper()
    # Last line standalone letter fallback
    last_line = text.strip().splitlines()[-1].strip() if text.strip() else ""
    m = re.search(rf"\b({cls})\b", last_line)
    if m:
        return m.group(1).upper()
    return ""


def extract_aime_int(text: str) -> str:
    if not text:
        return ""
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    cand = boxed[-1] if boxed else text.strip().splitlines()[-1]
    nums = re.findall(r"-?\d+", cand)
    if not nums:
        return ""
    try:
        return str(int(nums[-1]))
    except Exception:
        return nums[-1]


def load_suite_items(suite: str, data_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    if suite == "ifbench":
        # Prefer exact official 294-task bundled JSONL from allenai/IFBench package
        jsonl_path = None
        try:
            import ifbench  # type: ignore

            p = pathlib.Path(ifbench.data_path())
            if p.exists():
                jsonl_path = p
        except Exception:
            pass
        if jsonl_path is not None:
            items = []
            with jsonl_path.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    items.append(
                        {
                            "idx": idx,
                            "id": str(row.get("key", idx)),
                            "prompt": row["prompt"],
                            "raw_row": row,
                        }
                    )
            return items
        # Fallback: HF allenai/IFBench_test
        from datasets import load_dataset

        ds = load_dataset("allenai/IFBench_test", split="train")
        items = []
        for idx, row in enumerate(ds):
            r = dict(row)
            items.append({"idx": idx, "id": str(r.get("key", idx)), "prompt": r["prompt"], "raw_row": r})
        return items

    if suite == "gpqa_diamond":
        from huggingface_hub import hf_hub_download

        csv_path = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset")
        items = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                q = row["Question"].strip()
                correct = row["Correct Answer"].strip()
                choices = [
                    correct,
                    row["Incorrect Answer 1"].strip(),
                    row["Incorrect Answer 2"].strip(),
                    row["Incorrect Answer 3"].strip(),
                ]
                rng = random.Random(202600 + idx)
                rng.shuffle(choices)
                gold_letter = "ABCD"[choices.index(correct)]
                prompt = (
                    "Answer the following multiple choice question. The last line of your response "
                    "should be of the following format: 'Answer: $LETTER' (without quotes) where "
                    "LETTER is one of A, B, C, D. Think step by step before answering.\n\n"
                    f"{q}\n\n"
                    f"A) {choices[0]}\n"
                    f"B) {choices[1]}\n"
                    f"C) {choices[2]}\n"
                    f"D) {choices[3]}"
                )
                items.append(
                    {
                        "idx": idx,
                        "id": f"gpqa_diamond_{idx:03d}",
                        "prompt": prompt,
                        "gold": gold_letter,
                        "subdomain": row.get("Subdomain", ""),
                    }
                )
        return items

    if suite == "aime_2026":
        from datasets import load_dataset

        ds = load_dataset("MathArena/aime_2026", split="train")
        items = []
        for idx, row in enumerate(ds):
            prob = str(row["problem"]).strip()
            ans = str(int(str(row["answer"]).strip()))
            prompt = (
                "Solve the following math problem. Express your final answer as an integer "
                "between 0 and 999 inside \\boxed{}.\n\n"
                f"{prob}"
            )
            items.append(
                {
                    "idx": idx,
                    "id": f"aime2026_{row.get('problem_idx', idx)}",
                    "prompt": prompt,
                    "gold": ans,
                }
            )
        return items

    if suite == "mmmu_pro":
        from datasets import load_dataset
        import ast
        import string

        ds = load_dataset("MMMU/MMMU_Pro", "standard (10 options)", split="test")
        items = []
        for idx, row in enumerate(ds):
            opts_raw = row["options"]
            if isinstance(opts_raw, (list, tuple)):
                opts = list(opts_raw)
            elif isinstance(opts_raw, str):
                try:
                    parsed = ast.literal_eval(opts_raw)
                    opts = list(parsed) if isinstance(parsed, (list, tuple)) else [str(parsed)]
                except Exception:
                    try:
                        parsed = json.loads(opts_raw)
                        opts = list(parsed) if isinstance(parsed, (list, tuple)) else [str(parsed)]
                    except Exception:
                        opts = [opts_raw]
            else:
                opts = [str(opts_raw)]
            opts = opts[:26]
            letters = string.ascii_uppercase[: len(opts)]
            opt_lines = "\n".join(f"{letters[i]}) {opts[i]}" for i in range(len(opts)))
            q_text = str(row["question"]).strip()
            images = []
            for k in range(1, 8):
                im = row.get(f"image_{k}")
                if im is not None:
                    images.append((k, im))
            prompt = (
                "Answer the following multiple choice question based on the provided image(s). "
                f"The last line of your response should be of the format: 'Answer: $LETTER' "
                f"(without quotes) where LETTER is one of {', '.join(letters)}.\n\n"
                f"{q_text}\n\n{opt_lines}"
            )
            items.append(
                {
                    "idx": idx,
                    "id": str(row.get("id", f"mmmu_pro_{idx:04d}")),
                    "prompt": prompt,
                    "images": images,
                    "gold": str(row["answer"]).strip().upper(),
                    "subject": str(row.get("subject", "")),
                    "valid_letters": letters,
                }
            )
        return items

    raise ValueError(f"Unsupported suite: {suite}")


def build_multimodal_user_content(prompt: str, images: List[Tuple[int, Any]]) -> List[Dict[str, Any]]:
    """Build Muse-Glimmer chat content interleaving PIL images where <image k> tags appear."""
    if not images:
        return [{"type": "text", "text": prompt}]
    img_map = {k: im.convert("RGB") for k, im in images}
    used = set()
    parts: List[Dict[str, Any]] = []
    pos = 0
    for m in re.finditer(r"<image\s*(\d+)>", prompt):
        k = int(m.group(1))
        if m.start() > pos:
            parts.append({"type": "text", "text": prompt[pos : m.start()]})
        if k in img_map:
            parts.append({"type": "image", "image": img_map[k]})
            used.add(k)
        pos = m.end()
    if pos < len(prompt):
        parts.append({"type": "text", "text": prompt[pos:]})
    # Prepend any images not referenced via <image k> tag
    unreferenced = [{"type": "image", "image": img_map[k]} for k, _ in images if k not in used]
    return unreferenced + parts


def sample_top_k_top_p(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator,
) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    lg = logits.float() / temperature
    k = min(top_k, lg.shape[-1]) if top_k > 0 else lg.shape[-1]
    top_vals, top_idx = torch.topk(lg, k, dim=-1)
    probs = torch.softmax(top_vals, dim=-1)
    if 0.0 < top_p < 1.0:
        cum = torch.cumsum(probs, dim=-1)
        mask = (cum - probs) > top_p
        probs = probs.masked_fill(mask, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return top_idx.gather(-1, sampled)


def project_glimmer_logits(h: torch.Tensor, lm_head, lm_cfg) -> torch.Tensor:
    lg = lm_head(h) * lm_cfg.output_multiplier
    cap = getattr(lm_cfg, "final_logit_softcapping", None)
    if cap is not None and cap > 0:
        lg = cap * torch.tanh(lg / cap)
    return lg


def find_user_boundaries(
    input_ids_1d: torch.Tensor,
    start_id: int,
    msg_id: int,
    eot_id: int,
    prefix_token_len: int,
) -> Tuple[int, int]:
    """
    Locate exact (p_len, end_user) boundaries in tokenized chat template:
      [0 : p_len]          = system prompt + <|eot|><|start|>user<|message|> (kept in ALL 52L)
      [p_len : end_user]   = user content + all ViT image tokens (kept ONLY in 13L-NoPE; 39 SWA DROPPED!)
      [end_user : total]   = <|eot|><|start|>assistant (decoded at pos = p_len .. p_len + suffix_len - 1)
    """
    ids = input_ids_1d.tolist()
    # Find last <|eot|> before final <|start|>assistant
    end_user = len(ids) - 3
    for i in range(len(ids) - 1, prefix_token_len, -1):
        if ids[i] == eot_id:
            end_user = i
            break
    return prefix_token_len, end_user


@torch.no_grad()
def prefill_item_splice13(
    model,
    lm,
    processor,
    tokenizer,
    item: Dict[str, Any],
    reasoning_effort: str,
    prefix_ids: torch.Tensor,
    prefix_cache: DynamicCache,
    global_set: set,
    n_layers: int,
    start_id: int,
    msg_id: int,
    eot_id: int,
    device: torch.device,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator,
) -> Dict[str, Any]:
    """
    Encode one item (text or multimodal images+text) and PHYSICALLY DROP all 39 local SWA KV layers
    of the user prompt + visual tokens (keeping ONLY 13 global NoPE layers!), then run the
    `<|eot|><|start|>assistant` suffix at pos=prefix_len to obtain the spliced cache & first token.
    """
    prefix_len = int(prefix_ids.shape[1])
    sys_text = f"You are a helpful AI assistant.\nReasoning strength: {reasoning_effort}."
    if "images" in item and item["images"]:
        user_content: Any = build_multimodal_user_content(item["prompt"], item["images"])
    else:
        user_content = item["prompt"]

    messages = [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_content},
    ]

    if processor is not None and ("images" in item and item["images"]):
        enc = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
    else:
        text_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(text_prompt, add_special_tokens=False, return_tensors="pt")

    input_ids = enc["input_ids"].to(device)
    if input_ids.shape[1] >= prefix_len and input_ids[0, :prefix_len].tolist() != prefix_ids[0].tolist():
        raise RuntimeError(
            f"Prefix token mismatch on item {item['id']}: "
            f"got {input_ids[0, :prefix_len].tolist()[:8]} vs expected {prefix_ids[0].tolist()[:8]}"
        )
    p_len, end_user = find_user_boundaries(input_ids[0], start_id, msg_id, eot_id, prefix_len)
    user_tok_count = end_user - p_len
    suffix_ids = input_ids[:, end_user:]  # <|eot|><|start|>assistant
    suffix_len = suffix_ids.shape[1]

    # Step 1: Full prefill of system + user (+ images via model.model)
    prefill_kwargs: Dict[str, Any] = {
        "input_ids": input_ids[:, :end_user],
        "past_key_values": DynamicCache(config=lm.config),
        "use_cache": True,
    }
    has_images = False
    for k, v in enc.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if torch.is_tensor(v):
            has_images = True
            if v.is_floating_point():
                prefill_kwargs[k] = v.to(device=device, dtype=torch.bfloat16)
            else:
                prefill_kwargs[k] = v.to(device=device)

    if has_images:
        out_pre = model.model(**prefill_kwargs)
    else:
        out_pre = lm(
            input_ids=prefill_kwargs["input_ids"],
            past_key_values=prefill_kwargs["past_key_values"],
            use_cache=True,
        )
    raw_cache = out_pre.past_key_values

    # Step 2: 13L-NoPE SPLICE — drop ALL 39 local SWA KV layers across user prompt & images!
    # Copy clean system prefix SWA KV from precomputed `prefix_cache` (immune to >2048 SWA eviction!).
    spliced = DynamicCache(config=lm.config)
    for li in range(n_layers):
        if li in global_set:
            k_t = raw_cache.layers[li].keys
            v_t = raw_cache.layers[li].values
            spliced.update(k_t.contiguous(), v_t.contiguous(), li)
        else:
            kp = prefix_cache.layers[li].keys
            vp = prefix_cache.layers[li].values
            spliced.update(kp.clone(), vp.clone(), li)
    del raw_cache, out_pre

    # Step 3: Run `<|eot|><|start|>assistant` at position_ids = p_len .. p_len + suffix_len - 1
    dtype = next(lm.parameters()).dtype
    neg_inf = torch.finfo(dtype).min
    g_past = spliced.layers[3].keys.shape[2]
    l_past = spliced.layers[0].keys.shape[2]
    tri = torch.tril(torch.ones((suffix_len, suffix_len), device=device, dtype=torch.bool))
    mg = torch.full((1, 1, suffix_len, g_past + suffix_len), neg_inf, device=device, dtype=dtype)
    mg[0, 0, :, :g_past] = 0.0
    mg[0, 0, :, g_past:].masked_fill_(tri, 0.0)
    ml = torch.full((1, 1, suffix_len, l_past + suffix_len), neg_inf, device=device, dtype=dtype)
    ml[0, 0, :, :l_past] = 0.0
    ml[0, 0, :, l_past:].masked_fill_(tri, 0.0)
    pos_q = torch.arange(p_len, p_len + suffix_len, device=device, dtype=torch.long).unsqueeze(0)

    out_q = lm(
        input_ids=suffix_ids,
        position_ids=pos_q,
        attention_mask={"full_attention": mg, "sliding_attention": ml},
        past_key_values=spliced,
        use_cache=True,
    )
    logits0 = project_glimmer_logits(out_q.last_hidden_state[:, -1:, :], model.lm_head, lm.config)[:, 0, :]
    tok0 = sample_top_k_top_p(logits0, temperature, top_k, top_p, generator)

    return {
        "cache": out_q.past_key_values,
        "tok0": tok0,  # [1, 1]
        "g_len": out_q.past_key_values.layers[3].keys.shape[2],
        "l_len": out_q.past_key_values.layers[0].keys.shape[2],
        "next_pos": p_len + suffix_len,
        "prompt_tokens": int(input_ids.shape[1]),
        "spliced_user_tokens": int(user_tok_count),
    }


@torch.no_grad()
def run_batched_splice_decode(
    model,
    lm,
    prefilled: List[Dict[str, Any]],
    global_set: set,
    n_layers: int,
    max_new_tokens: int,
    stop_ids: set,
    temperature: float,
    top_k: int,
    top_p: float,
    device: torch.device,
    seed_base: int,
) -> List[List[int]]:
    """
    Pack prefilled 13L-NoPE spliced items into a single batched DynamicCache and decode with
    dynamic active-slot compaction so finished sequences never waste GPU compute.
    """
    bsz = len(prefilled)
    dtype = next(lm.parameters()).dtype
    neg_inf = torch.finfo(dtype).min
    sw = int(lm.config.sliding_window)

    g_lens = [p["g_len"] for p in prefilled]
    max_g = max(g_lens)
    pad_lens = [max_g - g for g in g_lens]
    # All items share identical l_len = p_len + suffix_len and identical next_pos!
    next_pos = prefilled[0]["next_pos"]

    batched_cache = DynamicCache(config=lm.config)
    for li in range(n_layers):
        if li in global_set:
            ks, vs = [], []
            for i, p in enumerate(prefilled):
                k = p["cache"].layers[li].keys
                v = p["cache"].layers[li].values
                pl = pad_lens[i]
                if pl > 0:
                    z = torch.zeros((1, k.shape[1], pl, k.shape[3]), dtype=k.dtype, device=device)
                    k = torch.cat([z, k], dim=2)
                    v = torch.cat([z, v], dim=2)
                ks.append(k)
                vs.append(v)
            batched_cache.update(torch.cat(ks, dim=0).contiguous(), torch.cat(vs, dim=0).contiguous(), li)
        else:
            ks = [p["cache"].layers[li].keys for p in prefilled]
            vs = [p["cache"].layers[li].values for p in prefilled]
            batched_cache.update(torch.cat(ks, dim=0).contiguous(), torch.cat(vs, dim=0).contiguous(), li)

    # Free per-item caches immediately
    for p in prefilled:
        p["cache"] = None

    gen_ids: List[List[int]] = [[] for _ in range(bsz)]
    cur_toks = torch.cat([p["tok0"] for p in prefilled], dim=0)  # [B, 1]
    active_orig_idx = list(range(bsz))
    active_pads = list(pad_lens)

    # Record token 0 and prune any immediately stopped items
    alive_local = []
    for loc_i, orig_i in enumerate(active_orig_idx):
        tid = int(cur_toks[loc_i, 0].item())
        gen_ids[orig_i].append(tid)
        if tid not in stop_ids:
            alive_local.append(loc_i)

    def compact_state(keep_locs: List[int]) -> None:
        nonlocal batched_cache, cur_toks, active_orig_idx, active_pads
        idx_t = torch.tensor(keep_locs, device=device, dtype=torch.long)
        for li in range(n_layers):
            batched_cache.layers[li].keys = batched_cache.layers[li].keys.index_select(0, idx_t).contiguous()
            batched_cache.layers[li].values = batched_cache.layers[li].values.index_select(0, idx_t).contiguous()
        cur_toks = cur_toks.index_select(0, idx_t).contiguous()
        active_orig_idx = [active_orig_idx[j] for j in keep_locs]
        active_pads = [active_pads[j] for j in keep_locs]

    if len(alive_local) == 0:
        return gen_ids
    if len(alive_local) < len(active_orig_idx):
        compact_state(alive_local)

    gen_rng = torch.Generator(device=device)
    gen_rng.manual_seed(seed_base)

    for step in range(max_new_tokens - 1):
        b_cur = len(active_orig_idx)
        if b_cur == 0:
            break
        pos_t = torch.full((b_cur, 1), next_pos, device=device, dtype=torch.long)
        g_cur = batched_cache.layers[3].keys.shape[2] + 1
        l_cur = min(batched_cache.layers[0].keys.shape[2] + 1, sw)

        mg = torch.zeros((b_cur, 1, 1, g_cur), device=device, dtype=dtype)
        for j, pl in enumerate(active_pads):
            if pl > 0:
                mg[j, 0, 0, :pl] = neg_inf
        ml = torch.zeros((b_cur, 1, 1, l_cur), device=device, dtype=dtype)

        out_s = lm(
            input_ids=cur_toks,
            position_ids=pos_t,
            attention_mask={"full_attention": mg, "sliding_attention": ml},
            past_key_values=batched_cache,
            use_cache=True,
        )
        batched_cache = out_s.past_key_values
        lg = project_glimmer_logits(out_s.last_hidden_state[:, -1:, :], model.lm_head, lm.config)[:, 0, :]
        cur_toks = sample_top_k_top_p(lg, temperature, top_k, top_p, gen_rng)
        next_pos += 1

        # Check stop tokens
        tok_list = cur_toks[:, 0].tolist()
        keep_locs = []
        for loc_i, tid in enumerate(tok_list):
            orig_i = active_orig_idx[loc_i]
            gen_ids[orig_i].append(tid)
            if tid not in stop_ids:
                keep_locs.append(loc_i)

        if len(keep_locs) == 0:
            break
        # Dynamic compaction as soon as ANY slot finishes (or >=1 finishes when small batch)
        if len(keep_locs) < b_cur:
            compact_state(keep_locs)

    del batched_cache
    return gen_ids


def evaluate_ifbench_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run official allenai/IFBench strict & loose verifiers on `to=user` answers."""
    if pathlib.Path("/tmp/IFBench").exists() and "/tmp/IFBench" not in sys.path:
        sys.path.insert(0, "/tmp/IFBench")
    try:
        import evaluation_lib  # type: ignore
    except ImportError:
        from ifbench import evaluation_lib  # type: ignore

    strict_prompt_pass = 0
    loose_prompt_pass = 0
    strict_inst_pass = 0
    loose_inst_pass = 0
    total_inst = 0
    per_item = []

    for rec in records:
        raw_row = rec["raw_row"]
        ans = rec["answer"]
        inp = evaluation_lib.InputExample(
            key=raw_row.get("key", rec["idx"]),
            instruction_id_list=raw_row["instruction_id_list"],
            prompt=raw_row["prompt"],
            kwargs=raw_row["kwargs"],
        )
        p2r = {inp.prompt: ans}
        s_out = evaluation_lib.test_instruction_following_strict(inp, p2r)
        l_out = evaluation_lib.test_instruction_following_loose(inp, p2r)
        strict_prompt_pass += int(s_out.follow_all_instructions)
        loose_prompt_pass += int(l_out.follow_all_instructions)
        strict_inst_pass += sum(int(x) for x in s_out.follow_instruction_list)
        loose_inst_pass += sum(int(x) for x in l_out.follow_instruction_list)
        total_inst += len(s_out.follow_instruction_list)
        per_item.append(
            {
                "id": rec["id"],
                "strict_pass": bool(s_out.follow_all_instructions),
                "loose_pass": bool(l_out.follow_all_instructions),
                "inst_ids": raw_row["instruction_id_list"],
                "strict_list": [bool(x) for x in s_out.follow_instruction_list],
                "loose_list": [bool(x) for x in l_out.follow_instruction_list],
                "gen_tokens": rec["gen_tokens"],
            }
        )

    n = max(1, len(records))
    return {
        "n": len(records),
        "prompt_level_strict_acc": round(100.0 * strict_prompt_pass / n, 2),
        "prompt_level_loose_acc": round(100.0 * loose_prompt_pass / n, 2),
        "inst_level_strict_acc": round(100.0 * strict_inst_pass / max(1, total_inst), 2),
        "inst_level_loose_acc": round(100.0 * loose_inst_pass / max(1, total_inst), 2),
        "strict_passed": strict_prompt_pass,
        "loose_passed": loose_prompt_pass,
        "meta_official_baseline": META_OFFICIAL_BASELINES["ifbench"],
        "delta_strict_vs_meta_pp": round(100.0 * strict_prompt_pass / n - META_OFFICIAL_BASELINES["ifbench"], 2),
        "delta_loose_vs_meta_pp": round(100.0 * loose_prompt_pass / n - META_OFFICIAL_BASELINES["ifbench"], 2),
        "items": per_item,
    }


def score_suite_records(suite: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if suite == "ifbench":
        return evaluate_ifbench_records(records)

    passed = 0
    by_sub = defaultdict(lambda: [0, 0])
    total_gen = 0
    capped = 0
    for rec in records:
        ans = rec["answer"]
        gold = rec["gold"]
        total_gen += rec.get("gen_tokens", 0)
        if rec.get("capped"):
            capped += 1
        if suite == "gpqa_diamond":
            pred = extract_mcq_letter(ans, "ABCD")
            ok = pred == gold
            sub = rec.get("subdomain", "all")
        elif suite == "aime_2026":
            pred = extract_aime_int(ans)
            ok = pred == gold
            sub = "aime_2026"
        elif suite == "mmmu_pro":
            pred = extract_mcq_letter(ans, rec.get("valid_letters", "ABCDEFGHIJ"))
            ok = pred == gold
            sub = rec.get("subject", "all")
        else:
            pred, ok, sub = "", False, "all"
        rec["pred"] = pred
        rec["correct"] = bool(ok)
        passed += int(ok)
        by_sub[sub][0] += int(ok)
        by_sub[sub][1] += 1

    n = max(1, len(records))
    acc = 100.0 * passed / n
    base = META_OFFICIAL_BASELINES[suite]
    return {
        "suite": suite,
        "n": len(records),
        "passed": passed,
        "accuracy_pct": round(acc, 2),
        "meta_official_baseline_pct": base,
        "delta_vs_meta_pp": round(acc - base, 2),
        "mean_gen_tokens": round(total_gen / n, 1),
        "cap_rate_pct": round(100.0 * capped / n, 2),
        "by_subgroup": {
            k: {"passed": v[0], "total": v[1], "acc_pct": round(100.0 * v[0] / max(1, v[1]), 2)}
            for k, v in sorted(by_sub.items())
        },
    }


def merge_shards_main(args: argparse.Namespace) -> None:
    records = []
    seen = set()
    for p_str in sorted(args.merge_shards):
        p = pathlib.Path(p_str)
        if not p.exists():
            print(f"[warn] missing shard file: {p}", flush=True)
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec["idx"] not in seen:
                    seen.add(rec["idx"])
                    records.append(rec)
    records.sort(key=lambda r: r["idx"])
    summary = score_suite_records(args.suite, records)
    summary["mode"] = "13L_NoPE_SWA_Dropped_Splice"
    summary["model_tag"] = args.model_tag
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== MERGED {args.suite.upper()} SUMMARY ({args.model_tag}) ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("items", "by_subgroup")}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=["ifbench", "gpqa_diamond", "aime_2026", "mmmu_pro"])
    ap.add_argument("--model-path", type=str, default="")
    ap.add_argument("--model-tag", type=str, default="v12_gold_c250")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    ap.add_argument("--reasoning-effort", type=str, default="high")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--smoke-n", type=int, default=0, help="If >0, run only first N items of this shard")
    ap.add_argument("--out-jsonl", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--merge-shards", nargs="+", default=None)
    args = ap.parse_args()

    if args.merge_shards:
        merge_shards_main(args)
        return

    device = torch.device("cuda:0")
    print(
        f"[{args.suite} shard {args.shard_idx}/{args.num_shards}] Loading {args.model_path} on {torch.cuda.get_device_name(0)}...",
        flush=True,
    )
    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    processor = None
    if args.suite == "mmmu_pro":
        processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    lm = model.model.language_model
    lm_cfg = lm.config
    n_layers = int(lm_cfg.num_hidden_layers)
    global_layers = [i for i, lt in enumerate(lm_cfg.layer_types) if lt == "full_attention"]
    global_set = set(global_layers)
    print(
        f"[{args.suite} s{args.shard_idx}] Model loaded in {time.perf_counter()-t_load:.1f}s | "
        f"layers={n_layers} global={len(global_layers)} ({global_layers[:4]}..) sw={lm_cfg.sliding_window}",
        flush=True,
    )

    # Compute exact prefix cache ONCE for `<|begin_of_text|><|start|>system...<|eot|><|start|>user<|message|>`
    sys_text = f"You are a helpful AI assistant.\nReasoning strength: {args.reasoning_effort}."
    probe_text = tok.apply_chat_template(
        [{"role": "system", "content": sys_text}, {"role": "user", "content": "X_PROBE_X"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prefix_str = probe_text.split("X_PROBE_X")[0]
    prefix_ids = tok(prefix_str, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    prefix_len = int(prefix_ids.shape[1])
    with torch.no_grad():
        prefix_cache = lm(
            input_ids=prefix_ids,
            past_key_values=DynamicCache(config=lm.config),
            use_cache=True,
        ).past_key_values
    start_id = tok.convert_tokens_to_ids("<|start|>")
    msg_id = tok.convert_tokens_to_ids("<|message|>")
    eot_id = tok.convert_tokens_to_ids("<|eot|>")
    stop_ids = {tok.eos_token_id}
    for s in ("<|eot|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)
    print(f"[{args.suite} s{args.shard_idx}] Exact prefix_len={prefix_len} stop_ids={stop_ids}", flush=True)

    all_items = load_suite_items(args.suite)
    shard_items = [it for it in all_items if (it["idx"] % args.num_shards) == args.shard_idx]
    if args.smoke_n > 0:
        shard_items = shard_items[: args.smoke_n]

    out_jsonl = pathlib.Path(args.out_jsonl or (args.out + ".jsonl"))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_records: Dict[int, Dict[str, Any]] = {}
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_records[rec["idx"]] = rec
    todo = [it for it in shard_items if it["idx"] not in done_records]
    print(
        f"[{args.suite} s{args.shard_idx}] Total shard={len(shard_items)} already_done={len(done_records)} todo={len(todo)} "
        f"B={args.batch_size} max_new={args.max_new_tokens}",
        flush=True,
    )

    # Sort todo by approximate prompt length to minimize global-KV left-padding waste
    todo.sort(key=lambda it: len(it["prompt"]) + 4000 * len(it.get("images", [])))

    total_new_toks = 0
    t_run0 = time.perf_counter()

    for b_start in range(0, len(todo), args.batch_size):
        batch = todo[b_start : b_start + args.batch_size]
        tb0 = time.perf_counter()
        prefilled = []
        valid_batch = []
        for it in batch:
            gen_p = torch.Generator(device=device)
            gen_p.manual_seed(args.seed + it["idx"] * 31)
            try:
                pf = prefill_item_splice13(
                    model=model,
                    lm=lm,
                    processor=processor,
                    tokenizer=tok,
                    item=it,
                    reasoning_effort=args.reasoning_effort,
                    prefix_ids=prefix_ids,
                    prefix_cache=prefix_cache,
                    global_set=global_set,
                    n_layers=n_layers,
                    start_id=start_id,
                    msg_id=msg_id,
                    eot_id=eot_id,
                    device=device,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    generator=gen_p,
                )
                prefilled.append(pf)
                valid_batch.append(it)
            except Exception as e:
                print(f"[ERR prefill idx={it['idx']} id={it['id']}]: {e}", flush=True)
                if args.smoke_n > 0:
                    raise
                rec = {
                    "idx": it["idx"],
                    "id": it["id"],
                    "raw_completion": "",
                    "reasoning": "",
                    "answer": "",
                    "gen_tokens": 0,
                    "capped": False,
                    "error": str(e),
                }
                for extra_k in ("gold", "subdomain", "subject", "valid_letters", "raw_row"):
                    if extra_k in it:
                        rec[extra_k] = it[extra_k]
                done_records[it["idx"]] = rec
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

        if not valid_batch:
            continue

        t_dec0 = time.perf_counter()
        gen_lists = run_batched_splice_decode(
            model=model,
            lm=lm,
            prefilled=prefilled,
            global_set=global_set,
            n_layers=n_layers,
            max_new_tokens=args.max_new_tokens,
            stop_ids=stop_ids,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=device,
            seed_base=args.seed + b_start * 1009 + args.shard_idx * 17,
        )
        torch.cuda.synchronize()
        dt_batch = time.perf_counter() - tb0
        dt_dec = time.perf_counter() - t_dec0
        batch_toks = sum(len(g) for g in gen_lists)
        total_new_toks += batch_toks

        with out_jsonl.open("a", encoding="utf-8") as f:
            for it, pf, gids in zip(valid_batch, prefilled, gen_lists):
                raw_text = tok.decode(gids, skip_special_tokens=False)
                reasoning, answer = parse_glimmer_completion(raw_text)
                rec = {
                    "idx": it["idx"],
                    "id": it["id"],
                    "prompt_tokens": pf["prompt_tokens"],
                    "spliced_user_tokens": pf["spliced_user_tokens"],
                    "gen_tokens": len(gids),
                    "capped": len(gids) >= args.max_new_tokens and (gids[-1] not in stop_ids),
                    "reasoning_chars": len(reasoning),
                    "answer": answer,
                    "raw_tail": raw_text[-300:],
                }
                for extra_k in ("gold", "subdomain", "subject", "valid_letters", "raw_row"):
                    if extra_k in it:
                        rec[extra_k] = it[extra_k]
                done_records[it["idx"]] = rec
                f.write(json.dumps(rec) + "\n")

        torch.cuda.empty_cache()
        done_n = len(done_records)
        tok_s = batch_toks / max(1e-6, dt_dec)
        avg_tok = batch_toks / max(1, len(valid_batch))
        elapsed = time.perf_counter() - t_run0
        print(
            f"[{args.suite} s{args.shard_idx}] {done_n}/{len(shard_items)} done | "
            f"batch B={len(valid_batch)} avg_gen={avg_tok:.0f} tok | decode={tok_s:.1f} tok/s | "
            f"batch_t={dt_batch:.1f}s | total_t={elapsed/60:.1f}m",
            flush=True,
        )

    # Write shard summary
    ordered = [done_records[it["idx"]] for it in shard_items if it["idx"] in done_records]
    summary = score_suite_records(args.suite, ordered)
    summary["shard_idx"] = args.shard_idx
    summary["num_shards"] = args.num_shards
    summary["mode"] = "13L_NoPE_SWA_Dropped_Splice"
    summary["model_tag"] = args.model_tag
    summary["elapsed_min"] = round((time.perf_counter() - t_run0) / 60.0, 2)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.suite} s{args.shard_idx}] FINISHED! Summary -> {out_path}", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("items", "by_subgroup")}, indent=2), flush=True)


if __name__ == "__main__":
    main()

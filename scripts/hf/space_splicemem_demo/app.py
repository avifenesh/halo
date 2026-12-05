#!/usr/bin/env python3
"""
Hugging Face Space Live Interactive Playground for #3 SpliceMem (White Circle Halo Post-Training Competition).

Identical FastAPI + zero-dependency HTML/JS interactive observatory as scripts/modal/demo_splicemem_app.py,
adapted to run directly on a Hugging Face Space GPU (e.g., L40S / A100 / RTX PRO 6000) from the public
merged SpliceMem-v12-Gold checkpoint (or Base + LoRA fallback).

Features LIVE on GPU:
  1. 3-Way Live Comparison: Full 52L Prefill vs SpliceMem 13L-NoPE (Order A) vs Reversed (Order B, 0 re-encode)
  2. Live 4.0x Block KV Cache Compression telemetry (13 literal NoPE global layers {3,7,...,51}; 39 SWA layers dropped)
  3. Live O(1) Single-Block KV Hot-Swap: edit any single block and re-encode ONLY that 1 block in GPU memory
"""
from __future__ import annotations

import os
import pathlib
import re
import time
import uuid
from typing import Any, Dict, List, Tuple

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_ID = os.environ.get("SPLICEMEM_MODEL_ID", "meta-models/Muse-Glimmer-30B")
LORA_ID = os.environ.get("SPLICEMEM_LORA_ID", "")
LORA_SUBDIR = os.environ.get("SPLICEMEM_LORA_SUBDIR", "")
MODEL_TAG = os.environ.get("SPLICEMEM_MODEL_TAG", "SpliceMem-v12-Gold (Muse-Glimmer-30B)")

SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "Answer the question based strictly on the provided memory blocks. "
    "Be concise and exact.<|eot|><|start|>user<|message|>Here are the archived memory blocks:\n\n"
)

PRESETS: List[Dict[str, Any]] = [
    {
        "id": "multihop_wiki",
        "title": "2-Hop Cross-Block Bridge",
        "question": "What is the exact vault clearance code assigned to the chief architect of Project Solaria?",
        "blocks": [
            "=== MEMORY BLOCK 1 ===\nProject Solaria (est. 2024) is an orbital solar concentrator managed by Meridian Spaceworks. Its chief architect is Dr. Helena Vance, appointed following the Zurich Thermal Symposium.",
            "=== MEMORY BLOCK 2 ===\nProject Borealis is a deep-sea geothermal array led by Dr. Marcus Sterling. Its clearance vault uses code BL-4091-K8 under Maritime Directive 19.",
            "=== MEMORY BLOCK 3 ===\nSecurity Personnel Ledger (Q4 Revision): Dr. Marcus Sterling holds clearance code BL-4091-K8 (Sector 4). Dr. Helena Vance holds clearance code SL-8842-Q9 (Sector 9). Dr. Nadia Okafor holds clearance code NX-1120-R3 (Sector 2).",
            "=== MEMORY BLOCK 4 ===\nFacility Compliance Log: Meridian Spaceworks completed quarterly thermal calibration on 2025-09-14 with zero drift alerts across redundant mirror nodes.",
            "=== MEMORY BLOCK 5 ===\nProject Helios is a terrestrial fusion testbed overseen by Dr. Nadia Okafor. Routine coolant diagnostics verified stable plasma containment across all 12 coils.",
            "=== MEMORY BLOCK 6 ===\nArchive Checksum Report: Backup tapes #441 through #489 passed parity verification at the Geneva cold-storage annex without exception.",
        ],
    },
    {
        "id": "hamming1_verbatim",
        "title": "1-Char Hamming Verbatim Binding",
        "question": "Return ONLY the exact case-sensitive verification token assigned to Unit Kestrel-7.",
        "blocks": [
            "=== MEMORY BLOCK 1 ===\nTelemetry Credential — Unit Kestrel-6: verification token = 9aF4cE21bD8073eA (Primary relay, North Ridge).",
            "=== MEMORY BLOCK 2 ===\nTelemetry Credential — Unit Kestrel-7: verification token = 9aF4cE21BD8073eA (Primary relay, South Ridge).",
            "=== MEMORY BLOCK 3 ===\nTelemetry Credential — Unit Kestrel-8: verification token = 9aF4ce21BD8073eA (Standby relay, East Ridge).",
            "=== MEMORY BLOCK 4 ===\nTelemetry Credential — Unit Falcon-7: verification token = 9aF4cE21bD8073EA (Auxiliary relay, West Ridge).",
            "=== MEMORY BLOCK 5 ===\nAudit Note: All telemetry credentials are case-sensitive 16-character hexadecimal keys rotated every 90 days.",
        ],
    },
    {
        "id": "temporal_ledger",
        "title": "Order-Free Temporal Revision",
        "question": "What is the latest active monthly maintenance budget (in USD) for Observatory Gamma?",
        "blocks": [
            "=== MEMORY BLOCK 1 ===\n[Timestamp: 2025-03-10] Budget Bulletin: Observatory Gamma monthly maintenance allocation set to $42,500 following optical bench upgrade.",
            "=== MEMORY BLOCK 2 ===\n[Timestamp: 2025-11-02] Budget Bulletin: Observatory Gamma monthly maintenance allocation revised to $58,900 due to cryogenic sensor expansion.",
            "=== MEMORY BLOCK 3 ===\n[Timestamp: 2025-07-18] Budget Bulletin: Observatory Gamma monthly maintenance allocation adjusted to $49,200 after dome motor replacement.",
            "=== MEMORY BLOCK 4 ===\n[Timestamp: 2025-12-01] Budget Bulletin: Observatory Delta monthly maintenance allocation revised to $71,400 for radio array recalibration.",
            "=== MEMORY BLOCK 5 ===\n[Timestamp: 2025-01-15] Budget Bulletin: Observatory Gamma initial annual kickoff allocation set to $38,000 per month.",
        ],
    },
]

# Reuse identical self-contained HTML UI
HTML_PAGE = (
    pathlib.Path(__file__).resolve().parents[2] / "modal" / "demo_splicemem_app.py"
).read_text(encoding="utf-8") if (pathlib.Path(__file__).resolve().parents[2] / "modal" / "demo_splicemem_app.py").exists() else ""


def _cache_kv(cache: DynamicCache, li: int) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = cache.layers[li]
    return layer.keys, layer.values


@torch.no_grad()
def encode_blocks_13l(lm, prefix_ids, blk_ids_list, global_layers, batch_size=8):
    device = prefix_ids.device
    p_len = prefix_ids.shape[1]
    prefix_cache = lm(input_ids=prefix_ids, use_cache=True).past_key_values
    n_layers = len(prefix_cache.layers)
    per_blk = []
    for start in range(0, len(blk_ids_list), batch_size):
        chunk = blk_ids_list[start : start + batch_size]
        bs = len(chunk)
        max_b = max(t.shape[1] for t in chunk)
        padded = torch.zeros((bs, max_b), device=device, dtype=torch.long)
        lens = []
        for i, t in enumerate(chunk):
            L = t.shape[1]
            padded[i, :L] = t[0]
            lens.append(L)
        b_cache = DynamicCache()
        for li in range(n_layers):
            kp, vp = _cache_kv(prefix_cache, li)
            b_cache.update(kp.expand(bs, -1, -1, -1).contiguous(), vp.expand(bs, -1, -1, -1).contiguous(), li)
        pos_b = torch.arange(p_len, p_len + max_b, device=device).unsqueeze(0).expand(bs, -1)
        out_cache = lm(input_ids=padded, position_ids=pos_b, past_key_values=b_cache, use_cache=True).past_key_values
        for i, L in enumerate(lens):
            d = {}
            for li in global_layers:
                ka, va = _cache_kv(out_cache, li)
                d[li] = (ka[i : i + 1, :, p_len : p_len + L, :].clone(), va[i : i + 1, :, p_len : p_len + L, :].clone())
            per_blk.append(d)
    return prefix_cache, per_blk


def splice_blocks_13l(prefix_cache, per_blk, global_layers, order):
    spliced = DynamicCache()
    gset = set(global_layers)
    for li in range(len(prefix_cache.layers)):
        kp, vp = _cache_kv(prefix_cache, li)
        if li in gset:
            ks = [kp] + [per_blk[idx][li][0] for idx in order]
            vs = [vp] + [per_blk[idx][li][1] for idx in order]
            spliced.update(torch.cat(ks, dim=2).contiguous(), torch.cat(vs, dim=2).contiguous(), li)
        else:
            spliced.update(kp.clone(), vp.clone(), li)
    return spliced


@torch.no_grad()
def greedy_decode(model, lm, q_ids, cache, pos_offset, max_new_tokens, stop_ids):
    device = q_ids.device
    q_len = q_ids.shape[1]
    dtype = next(lm.parameters()).dtype
    neg_inf = torch.finfo(dtype).min
    sw = int(lm.config.sliding_window)

    g_past = _cache_kv(cache, 3)[0].shape[2]
    l_past = _cache_kv(cache, 0)[0].shape[2]
    q_idx = torch.arange(q_len, device=device).unsqueeze(1)
    k_g = torch.arange(g_past + q_len, device=device).unsqueeze(0)
    mg = torch.full((1, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
    mg[0, 0].masked_fill_((k_g < g_past) | (k_g - g_past <= q_idx), 0.0)
    k_l = torch.arange(l_past + q_len, device=device).unsqueeze(0)
    ml = torch.full((1, 1, q_len, l_past + q_len), neg_inf, device=device, dtype=dtype)
    ml[0, 0].masked_fill_(
        ((k_l < l_past) & ((q_idx + l_past - k_l) < sw)) | ((k_l >= l_past) & (k_l - l_past <= q_idx)),
        0.0,
    )
    pos_q = torch.arange(pos_offset, pos_offset + q_len, device=device).unsqueeze(0)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = lm(input_ids=q_ids, position_ids=pos_q, attention_mask={"full_attention": mg, "sliding_attention": ml}, past_key_values=cache, use_cache=True)
    h = out.last_hidden_state[:, -1:, :]
    lg = lm.config.final_logit_softcapping * torch.tanh((model.lm_head(h) * lm.config.output_multiplier) / lm.config.final_logit_softcapping)
    tok_id = int(lg[0, 0].argmax(dim=-1).item())
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    cache = out.past_key_values
    gen_ids: List[int] = []
    next_pos = pos_offset + q_len
    for _ in range(max_new_tokens):
        gen_ids.append(tok_id)
        if tok_id in stop_ids:
            break
        g_len = _cache_kv(cache, 3)[0].shape[2] + 1
        l_len = min(_cache_kv(cache, 0)[0].shape[2] + 1, sw)
        out_s = lm(
            input_ids=torch.tensor([[tok_id]], device=device),
            position_ids=torch.tensor([[next_pos]], device=device),
            attention_mask={
                "full_attention": torch.zeros((1, 1, 1, g_len), device=device, dtype=dtype),
                "sliding_attention": torch.zeros((1, 1, 1, l_len), device=device, dtype=dtype),
            },
            past_key_values=cache,
            use_cache=True,
        )
        hs = out_s.last_hidden_state[:, -1:, :]
        lg = lm.config.final_logit_softcapping * torch.tanh((model.lm_head(hs) * lm.config.output_multiplier) / lm.config.final_logit_softcapping)
        tok_id = int(lg[0, 0].argmax(dim=-1).item())
        cache = out_s.past_key_values
        next_pos += 1
    return gen_ids, ttft_ms


class Engine:
    def __init__(self) -> None:
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0"
        )
        if LORA_ID:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, LORA_ID, subfolder=LORA_SUBDIR or None)
            self.model = self.model.merge_and_unload()
        self.model.eval()
        self.lm = self.model.model.language_model
        self.global_layers = [i for i, lt in enumerate(self.lm.config.layer_types) if lt == "full_attention"]
        self.local_layers = [i for i, lt in enumerate(self.lm.config.layer_types) if lt != "full_attention"]
        self.stop_ids = {self.tok.eos_token_id}
        for s in ("<|eot|>", "<|end_of_text|>"):
            tid = self.tok.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0:
                self.stop_ids.add(tid)
        self.prefix_ids = self.tok(SYSTEM_PREFIX, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        self.p_len = int(self.prefix_ids.shape[1])
        self.sessions: Dict[str, Dict[str, Any]] = {}
        with torch.no_grad():
            _ = self.lm(input_ids=self.prefix_ids, use_cache=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    @staticmethod
    def extract_answer(raw: str) -> str:
        m = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw, re.S)
        seg = (m.group(1) if m else raw).replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()
        return seg or raw.strip()

    def run_full_52l(self, blocks: List[str], q_ids) -> Tuple[str, float, float]:
        blk_ids = [self.tok(b + "\n\n", return_tensors="pt", add_special_tokens=False).input_ids.to(self.device) for b in blocks]
        full_ctx = torch.cat([self.prefix_ids] + blk_ids, dim=1)
        blk_toks = sum(int(t.shape[1]) for t in blk_ids)
        kv_52l_mb = (52 * 2 * int(self.lm.config.num_key_value_heads) * blk_toks * int(self.lm.config.head_dim) * 2) / (1024.0 ** 2)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            f_cache = self.lm(input_ids=full_ctx, use_cache=True).past_key_values
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids, q_ms = greedy_decode(self.model, self.lm, q_ids, f_cache, int(full_ctx.shape[1]), 160, self.stop_ids)
        del f_cache
        return self.extract_answer(self.tok.decode(gen_ids, skip_special_tokens=False)), round(prefill_ms + q_ms, 1), round(kv_52l_mb, 2)

    def run_splice(self, prefix_cache, per_blk, order, q_ids) -> Tuple[str, float]:
        sp_cache = splice_blocks_13l(prefix_cache, per_blk, self.global_layers, order)
        gen_ids, q_ms = greedy_decode(self.model, self.lm, q_ids, sp_cache, self.p_len, 160, self.stop_ids)
        del sp_cache
        return self.extract_answer(self.tok.decode(gen_ids, skip_special_tokens=False)), round(q_ms, 1)


def create_app() -> FastAPI:
    api = FastAPI(title="SpliceMem Live Interactive Playground")
    eng_box: Dict[str, Engine] = {}

    def get_eng() -> Engine:
        if "e" not in eng_box:
            eng_box["e"] = Engine()
        return eng_box["e"]

    class RunReq(BaseModel):
        question: str
        blocks: List[str]

    class HotSwapReq(BaseModel):
        session_id: str
        block_idx: int
        new_text: str
        question: str

    @api.get("/", response_class=HTMLResponse)
    def index():
        html_path = pathlib.Path(__file__).resolve().parent / "index.html"
        return html_path.read_text(encoding="utf-8")

    @api.get("/api/health")
    def health():
        eng = get_eng()
        return {
            "status": "ok",
            "gpu_name": eng.gpu_name,
            "model_tag": MODEL_TAG,
            "global_nope_layers": eng.global_layers,
            "n_global_layers": len(eng.global_layers),
            "n_local_swa_dropped": len(eng.local_layers),
            "kv_compression_x": round(52.0 / max(1, len(eng.global_layers)), 2),
            "presets": PRESETS,
        }

    @api.post("/api/run")
    def run_compare(req: RunReq):
        eng = get_eng()
        blocks = [b.strip() for b in req.blocks if b.strip()]
        if not blocks or len(blocks) > 16:
            raise HTTPException(400, "Provide 1..16 non-empty blocks.")
        q_ids = eng.tok(f"\nQuestion: {req.question.strip()}\nAnswer:<|eot|><|start|>assistant", return_tensors="pt", add_special_tokens=False).input_ids.to(eng.device)
        ans_full, full_ttft_ms, kv_52l_mb = eng.run_full_52l(blocks, q_ids)

        blk_ids = [eng.tok(b + "\n\n", return_tensors="pt", add_special_tokens=False).input_ids.to(eng.device) for b in blocks]
        blk_toks = sum(int(t.shape[1]) for t in blk_ids)
        kv_13l_mb = round((len(eng.global_layers) * 2 * int(eng.lm.config.num_key_value_heads) * blk_toks * int(eng.lm.config.head_dim) * 2) / (1024.0 ** 2), 2)

        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        prefix_cache, per_blk = encode_blocks_13l(eng.lm, eng.prefix_ids, blk_ids, eng.global_layers, batch_size=8)
        torch.cuda.synchronize()
        cold_encode_ms = round((time.perf_counter() - tc0) * 1000.0, 1)

        order_a = list(range(len(blocks)))
        ans_a, ttft_a = eng.run_splice(prefix_cache, per_blk, order_a, q_ids)
        ans_b, ttft_b = eng.run_splice(prefix_cache, per_blk, list(reversed(order_a)), q_ids)

        if len(eng.sessions) >= 4:
            del eng.sessions[next(iter(eng.sessions))]
            torch.cuda.empty_cache()
        sid = uuid.uuid4().hex
        eng.sessions[sid] = {"blocks": blocks, "prefix_cache": prefix_cache, "per_blk": per_blk}
        return {
            "session_id": sid, "n_blocks": len(blocks), "ans_full": ans_full, "ans_splice_a": ans_a, "ans_splice_b": ans_b,
            "perm_exact_match": (ans_a.strip() == ans_b.strip()), "full_ttft_ms": full_ttft_ms, "cold_encode_ms": cold_encode_ms,
            "splice_a_ttft_ms": ttft_a, "splice_b_ttft_ms": ttft_b, "ttft_speedup_x": round(full_ttft_ms / max(0.1, ttft_a), 2),
            "kv_52l_mb": kv_52l_mb, "kv_13l_mb": kv_13l_mb, "kv_compression_x": round(kv_52l_mb / max(0.01, kv_13l_mb), 2),
        }

    @api.post("/api/hotswap")
    def hotswap(req: HotSwapReq):
        eng = get_eng()
        sess = eng.sessions.get(req.session_id)
        if not sess:
            raise HTTPException(404, "Session expired — click Run first.")
        idx = req.block_idx
        blocks = list(sess["blocks"])
        if idx < 0 or idx >= len(blocks):
            raise HTTPException(400, "Invalid block index.")
        blocks[idx] = req.new_text.strip()
        sess["blocks"] = blocks
        q_ids = eng.tok(f"\nQuestion: {req.question.strip()}\nAnswer:<|eot|><|start|>assistant", return_tensors="pt", add_special_tokens=False).input_ids.to(eng.device)
        one_ids = [eng.tok(blocks[idx] + "\n\n", return_tensors="pt", add_special_tokens=False).input_ids.to(eng.device)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _, new_one = encode_blocks_13l(eng.lm, eng.prefix_ids, one_ids, eng.global_layers, batch_size=1)
        torch.cuda.synchronize()
        swap_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        sess["per_blk"][idx] = new_one[0]
        ans_sp, sp_ttft = eng.run_splice(sess["prefix_cache"], sess["per_blk"], list(range(len(blocks))), q_ids)
        ans_full, full_ms, kv_52l_mb = eng.run_full_52l(blocks, q_ids)
        return {
            "n_blocks": len(blocks), "block_idx": idx, "hotswap_encode_ms": swap_ms, "splice_ttft_ms": sp_ttft,
            "full_reprefill_ms": full_ms, "hotswap_speedup_x": round(full_ms / max(0.1, swap_ms + sp_ttft), 2),
            "kv_52l_mb": kv_52l_mb, "ans_splice": ans_sp, "ans_full": ans_full,
        }

    return api


app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))

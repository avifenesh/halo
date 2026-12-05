#!/usr/bin/env python3
"""
Production 13L-NoPE Multi-Turn Splice OpenAI-Compatible Server for Muse-Glimmer-30B (#3 SpliceMem).

Serves POST /v1/chat/completions (with native Muse-Glimmer ATEM tool calling!) strictly in
13L-NoPE SWA-Dropped Splice mode:
  - Keeps system header (up to 512 tokens) in all 52 layers.
  - Physically DROPS all 39 local SWA KV layers across the ENTIRE prior multi-turn agent history
    (all prior assistant turns, bash outputs, repo files, MCP tool outputs), retaining ONLY the
    13 global NoPE layers ({3,7,...,51}) = 4.0x history KV reduction!
  - Runs the latest turn (newest tool output / user message) + assistant generation with fresh
    local SWA attending to all prior trajectory memory strictly through the 13 global NoPE layers.

Architecture:
  - Worker mode (--role worker --gpu <g> --port <p>): holds 1 BF16 copy of v12-Gold on 1x H200.
  - Router mode (--role router --port 8000 --workers ...): async least-busy load balancer across
    all 4 H200 GPU workers (4 concurrent live agent trajectories simultaneously!).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import re
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import httpx
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
from eval_provider_benchmarks_splice import project_glimmer_logits, sample_top_k_top_p


def normalize_messages_for_atem(messages: List[Dict[str, Any]], reasoning_effort: str = "high") -> List[Dict[str, Any]]:
    """
    Normalize OpenAI ChatCompletion messages for Muse-Glimmer's ATEM Jinja template:
      - Ensures Reasoning strength directive is present in system message.
      - Converts assistant tool_calls[*].function.arguments from JSON str -> dict (required by Jinja!).
      - Normalizes tool role messages so `name` is always populated.
    """
    id_to_name: Dict[str, str] = {}
    out: List[Dict[str, Any]] = []
    has_sys = False
    for m in messages:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        item: Dict[str, Any] = {"role": role}
        content = m.get("content")
        if isinstance(content, list):
            # Flatten text blocks
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text", "")))
                elif isinstance(p, str):
                    parts.append(p)
            content = "\n".join(parts)
        elif content is None:
            content = ""
        else:
            content = str(content)

        if role == "system":
            has_sys = True
            if "reasoning strength" not in content.lower() and "reasoning effort" not in content.lower():
                content = f"{content}\n\nReasoning strength: {reasoning_effort}."
            item["content"] = content
        elif role == "assistant":
            if m.get("reasoning_content"):
                item["reasoning_content"] = str(m["reasoning_content"])
            tcs = m.get("tool_calls")
            if tcs:
                norm_tcs = []
                for tc in tcs:
                    fn = tc.get("function", {})
                    tname = str(fn.get("name", ""))
                    tcid = str(tc.get("id", ""))
                    if tcid:
                        id_to_name[tcid] = tname
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args)
                            args_dict = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            args_dict = {"raw": raw_args}
                    elif isinstance(raw_args, dict):
                        args_dict = raw_args
                    else:
                        args_dict = {}
                    norm_tcs.append({"id": tcid, "type": "function", "function": {"name": tname, "arguments": args_dict}})
                item["tool_calls"] = norm_tcs
                if content:
                    item["content"] = content
            else:
                item["content"] = content
        elif role == "tool":
            tcid = str(m.get("tool_call_id", ""))
            tname = str(m.get("name") or id_to_name.get(tcid, "") or "tool")
            item["name"] = tname
            item["tool_call_id"] = tcid
            item["content"] = content
        else:
            item["content"] = content
        out.append(item)

    if not has_sys:
        out.insert(0, {"role": "system", "content": f"You are a helpful AI assistant.\nReasoning strength: {reasoning_effort}."})
    return out


def coerce_atem_param_value(raw_val: str, schema_type: Optional[str] = None) -> Any:
    s = raw_val.strip()
    if schema_type == "string":
        # Preserve raw string unless obviously quoted? Wait: ATEM emits unquoted strings directly!
        return raw_val
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if schema_type in ("integer", "number", "boolean", "array", "object") or (
        (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))
    ):
        try:
            return json.loads(s)
        except Exception:
            pass
    if schema_type is None:
        # Try int/float only if strictly numeric without leading zeros (avoid corrupting IDs like "0012")
        if re.fullmatch(r"-?(?:0|[1-9]\d*)", s):
            try:
                return int(s)
            except Exception:
                pass
        if re.fullmatch(r"-?(?:0|[1-9]\d*)\.\d+", s):
            try:
                return float(s)
            except Exception:
                pass
    return raw_val


def parse_atem_completion(raw: str, tools: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, str, List[Dict[str, Any]]]:
    """Parse Muse-Glimmer ATEM raw output into (reasoning_content, user_content, openai_tool_calls)."""
    tool_param_types: Dict[str, Dict[str, str]] = {}
    if tools:
        for t in tools:
            fn = t.get("function", t)
            tname = fn.get("name", "")
            props = fn.get("parameters", {}).get("properties", {}) if isinstance(fn.get("parameters"), dict) else {}
            tool_param_types[tname] = {k: str(v.get("type", "")) for k, v in props.items() if isinstance(v, dict)}

    reasoning_parts: List[str] = []
    user_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    # Split into `<|start|>assistant ...` or leading ` to=...` segments
    # Note: generation starts right after `<|start|>assistant`, so prepend `<|start|>assistant` if missing
    full = raw if raw.startswith("<|start|>assistant") else ("<|start|>assistant" + raw)
    seg_pat = re.compile(
        r"<\|start\|>assistant(?:\s+to=([^\s<]+))?<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|end_of_text\|>|$)",
        re.S,
    )
    inv_pat = re.compile(r'<atem:invoke\s+name="([^"]+)">(.*?)</atem:invoke>', re.S)
    param_pat = re.compile(r'<atem:parameter\s+name="([^"]+)">(.*?)</atem:parameter>', re.S)

    for m in seg_pat.finditer(full):
        recipient = (m.group(1) or "user").strip()
        body = m.group(2)
        if recipient == "self":
            reasoning_parts.append(body.strip())
            continue
        invokes = list(inv_pat.finditer(body))
        if invokes:
            for inv in invokes:
                fn_name = inv.group(1).strip()
                inner = inv.group(2)
                ptypes = tool_param_types.get(fn_name, {})
                args_dict: Dict[str, Any] = {}
                for pm in param_pat.finditer(inner):
                    pk = pm.group(1).strip()
                    pv = pm.group(2)
                    args_dict[pk] = coerce_atem_param_value(pv, ptypes.get(pk))
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(args_dict, ensure_ascii=False),
                        },
                    }
                )
        elif recipient == "user":
            user_parts.append(body.strip())

    # Fallback if model emitted plain text without recipient tags
    if not reasoning_parts and not user_parts and not tool_calls:
        cleaned = raw.replace("<|eot|>", "").replace("<|end_of_text|>", "").replace("<|eom|>", "").strip()
        user_parts.append(cleaned)

    return "\n\n".join(reasoning_parts), "\n\n".join(user_parts), tool_calls


class SpliceMemGPUWorker:
    def __init__(self, model_path: str, max_ctx_tokens: int = 118000):
        self.device = torch.device("cuda:0")
        self.max_ctx_tokens = max_ctx_tokens
        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
            local_files_only=True,
        )
        self.model.eval()
        self.lm = self.model.model.language_model
        self.n_layers = int(self.lm.config.num_hidden_layers)
        self.global_layers = [i for i, lt in enumerate(self.lm.config.layer_types) if lt == "full_attention"]
        self.global_set = set(self.global_layers)
        self.sw = int(self.lm.config.sliding_window)
        self.start_id = self.tok.convert_tokens_to_ids("<|start|>")
        self.eot_id = self.tok.convert_tokens_to_ids("<|eot|>")
        self.stop_ids = {self.tok.eos_token_id}
        for s in ("<|eot|>", "<|end_of_text|>"):
            tid = self.tok.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0:
                self.stop_ids.add(tid)
        self.lock = asyncio.Lock()
        print(
            f"[worker] Loaded {model_path} on {torch.cuda.get_device_name(0)} in {time.perf_counter()-t0:.1f}s "
            f"(layers={self.n_layers}, global={len(self.global_layers)}, sw={self.sw})",
            flush=True,
        )

    @torch.no_grad()
    def _chunked_prefill_global13(self, ids: torch.Tensor, chunk_size: int = 4096) -> Tuple[DynamicCache, DynamicCache]:
        """
        Chunked OOM-free prefill returning:
          - prefix_cache_52l for the first <=512 tokens (system header, clean SWA KV)
          - global13_cache with ONLY the 13 global NoPE layers across all `ids` (39 SWA layers DROPPED!)
        """
        total_len = int(ids.shape[1])
        keep_swa = min(256, total_len)
        full_cache = DynamicCache(config=self.lm.config)
        prefix_swa: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        # Run chunk 0 of size keep_swa first so prefix SWA KV is 100% immune to >2048 eviction!
        first_ids = ids[:, :keep_swa]
        pos0 = torch.arange(0, keep_swa, device=self.device, dtype=torch.long).unsqueeze(0)
        full_cache = self.lm(
            input_ids=first_ids, position_ids=pos0, past_key_values=full_cache, use_cache=True
        ).past_key_values
        for li in range(self.n_layers):
            if li not in self.global_set:
                prefix_swa[li] = (
                    full_cache.layers[li].keys.clone(),
                    full_cache.layers[li].values.clone(),
                )

        # Prefill remaining history in chunks
        cur = keep_swa
        while cur < total_len:
            nxt = min(total_len, cur + chunk_size)
            pos_c = torch.arange(cur, nxt, device=self.device, dtype=torch.long).unsqueeze(0)
            full_cache = self.lm(
                input_ids=ids[:, cur:nxt],
                position_ids=pos_c,
                past_key_values=full_cache,
                use_cache=True,
            ).past_key_values
            cur = nxt

        # Build true 13L-NoPE spliced cache: 13 global layers over ALL history, 39 SWA truncated to keep_swa!
        spliced = DynamicCache(config=self.lm.config)
        for li in range(self.n_layers):
            if li in self.global_set:
                spliced.update(full_cache.layers[li].keys.contiguous(), full_cache.layers[li].values.contiguous(), li)
            else:
                kp, vp = prefix_swa[li]
                spliced.update(kp, vp, li)
        del full_cache, prefix_swa
        return spliced, keep_swa

    @torch.no_grad()
    def generate_sync(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        reasoning_effort: str,
        seed: Optional[int],
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        norm_msgs = normalize_messages_for_atem(messages, reasoning_effort=reasoning_effort)
        rendered = self.tok.apply_chat_template(
            norm_msgs,
            tools=tools if tools else None,
            tokenize=False,
            add_generation_prompt=True,
        )
        input_ids = self.tok(rendered, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        total_prompt = int(input_ids.shape[1])

        # Safety context cap if trajectory ever exceeds 118K tokens (preserve system + tail)
        if total_prompt > self.max_ctx_tokens:
            keep_head = min(4096, self.max_ctx_tokens // 4)
            keep_tail = self.max_ctx_tokens - keep_head
            input_ids = torch.cat([input_ids[:, :keep_head], input_ids[:, -keep_tail:]], dim=1)
            total_prompt = int(input_ids.shape[1])

        # Find exact boundary of the LAST message turn so:
        #   - On multi-turn trajectories (len >= 3): ALL prior turns/tool outputs are 13L-NoPE spliced
        #     (39 SWA layers dropped!) and the latest tool output + assistant trigger runs fresh SWA.
        #   - On single-turn prompts: entire user prompt is 13L-NoPE spliced, only <|eot|><|start|>assistant runs fresh.
        ids_list = input_ids[0].tolist()
        start_positions = [i for i, tid in enumerate(ids_list) if tid == self.start_id]
        # Last `<|start|>` is `<|start|>assistant`; second-to-last `<|start|>` is the latest user/tool turn!
        if len(norm_msgs) >= 3 and len(start_positions) >= 3:
            split_idx = start_positions[-2]
            # Cap live suffix at 1800 tokens so it always stays inside SWA-2048
            if (total_prompt - split_idx) > 1800:
                split_idx = total_prompt - 1800
        else:
            # Single-turn: drop 39 SWA layers across the entire prompt before `<|eot|><|start|>assistant`
            split_idx = total_prompt - 3
            for i in range(total_prompt - 1, 0, -1):
                if ids_list[i] == self.eot_id:
                    split_idx = i
                    break

        hist_ids = input_ids[:, :split_idx]
        suffix_ids = input_ids[:, split_idx:]
        suffix_len = int(suffix_ids.shape[1])

        # Step 1: 13L-NoPE Splice of history (drops 39 local SWA layers across hist_ids!)
        spliced_cache, p_len = self._chunked_prefill_global13(hist_ids, chunk_size=4096)
        spliced_tokens = max(0, split_idx - p_len)

        # Step 2: Run latest turn / trigger suffix against 13L-NoPE spliced history
        dtype = next(self.lm.parameters()).dtype
        neg_inf = torch.finfo(dtype).min
        g_past = spliced_cache.layers[3].keys.shape[2]
        l_past = spliced_cache.layers[0].keys.shape[2]
        tri = torch.tril(torch.ones((suffix_len, suffix_len), device=self.device, dtype=torch.bool))
        mg = torch.full((1, 1, suffix_len, g_past + suffix_len), neg_inf, device=self.device, dtype=dtype)
        mg[0, 0, :, :g_past] = 0.0
        mg[0, 0, :, g_past:].masked_fill_(tri, 0.0)
        ml = torch.full((1, 1, suffix_len, l_past + suffix_len), neg_inf, device=self.device, dtype=dtype)
        ml[0, 0, :, :l_past] = 0.0
        ml[0, 0, :, l_past:].masked_fill_(tri, 0.0)
        pos_q = torch.arange(p_len, p_len + suffix_len, device=self.device, dtype=torch.long).unsqueeze(0)

        out_q = self.lm(
            input_ids=suffix_ids,
            position_ids=pos_q,
            attention_mask={"full_attention": mg, "sliding_attention": ml},
            past_key_values=spliced_cache,
            use_cache=True,
        )
        cache = out_q.past_key_values
        gen_rng = torch.Generator(device=self.device)
        gen_rng.manual_seed(seed if seed is not None else int(time.time_ns() & 0x7FFFFFFF))

        lg0 = project_glimmer_logits(out_q.last_hidden_state[:, -1:, :], self.model.lm_head, self.lm.config)[:, 0, :]
        tok_t = sample_top_k_top_p(lg0, temperature, top_k, top_p, gen_rng)
        next_pos = p_len + suffix_len

        t_dec0 = time.perf_counter()
        gen_ids: List[int] = []
        for _ in range(max_tokens):
            tid = int(tok_t[0, 0].item())
            gen_ids.append(tid)
            if tid in self.stop_ids:
                break
            pos_t = torch.tensor([[next_pos]], device=self.device, dtype=torch.long)
            g_cur = cache.layers[3].keys.shape[2] + 1
            l_cur = min(cache.layers[0].keys.shape[2] + 1, self.sw)
            mg1 = torch.zeros((1, 1, 1, g_cur), device=self.device, dtype=dtype)
            ml1 = torch.zeros((1, 1, 1, l_cur), device=self.device, dtype=dtype)
            out_s = self.lm(
                input_ids=tok_t,
                position_ids=pos_t,
                attention_mask={"full_attention": mg1, "sliding_attention": ml1},
                past_key_values=cache,
                use_cache=True,
            )
            cache = out_s.past_key_values
            lg = project_glimmer_logits(out_s.last_hidden_state[:, -1:, :], self.model.lm_head, self.lm.config)[:, 0, :]
            tok_t = sample_top_k_top_p(lg, temperature, top_k, top_p, gen_rng)
            next_pos += 1

        del cache, spliced_cache
        torch.cuda.empty_cache()

        dt_total = time.perf_counter() - t0
        dt_dec = max(1e-6, time.perf_counter() - t_dec0)
        raw_text = self.tok.decode(gen_ids, skip_special_tokens=False)
        reasoning, content, tool_calls = parse_atem_completion(raw_text, tools=tools)

        msg_obj: Dict[str, Any] = {"role": "assistant", "content": content if content else None}
        if reasoning:
            msg_obj["reasoning_content"] = reasoning
        if tool_calls:
            msg_obj["tool_calls"] = tool_calls
            finish_reason = "tool_calls"
        else:
            if msg_obj["content"] is None:
                msg_obj["content"] = ""
            finish_reason = "length" if (len(gen_ids) >= max_tokens and gen_ids[-1] not in self.stop_ids) else "stop"

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "splicemem-v12-gold-c250",
            "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": total_prompt,
                "completion_tokens": len(gen_ids),
                "total_tokens": total_prompt + len(gen_ids),
            },
            "splicemem_stats": {
                "mode": "13L_NoPE_SWA_Dropped_MultiTurn_Splice",
                "spliced_13l_tokens": spliced_tokens,
                "live_swa_suffix_tokens": suffix_len,
                "elapsed_s": round(dt_total, 2),
                "decode_tok_s": round(len(gen_ids) / dt_dec, 1),
            },
        }


def build_worker_app(model_path: str) -> FastAPI:
    app = FastAPI()
    worker = SpliceMemGPUWorker(model_path)

    @app.get("/health")
    async def health():
        return {"status": "ok", "mode": "13L_NoPE_Splice", "busy": worker.lock.locked()}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: Request):
        body = await req.json()
        messages = body.get("messages", [])
        tools = body.get("tools")
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        max_tokens = min(max_tokens, 8192)
        temperature = float(body.get("temperature", 1.0))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 64))
        reasoning_effort = str(body.get("reasoning_effort") or "high")
        seed = body.get("seed")
        async with worker.lock:
            res = await asyncio.to_thread(
                worker.generate_sync,
                messages,
                tools,
                max_tokens,
                temperature,
                top_p,
                top_k,
                reasoning_effort,
                seed,
            )
        return JSONResponse(res)

    return app


def build_router_app(worker_urls: List[str]) -> FastAPI:
    app = FastAPI()
    sem_locks = [asyncio.Semaphore(1) for _ in worker_urls]
    in_flight = [0 for _ in worker_urls]
    client = httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))

    @app.get("/health")
    async def health():
        return {"status": "ok", "workers": len(worker_urls), "in_flight": in_flight, "mode": "13L_NoPE_Splice"}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{"id": "splicemem-v12-gold-c250", "object": "model", "owned_by": "splicemem"}],
        }

    @app.post("/v1/chat/completions")
    async def proxy_chat(req: Request):
        body = await req.json()
        # Pick least-loaded worker
        idx = min(range(len(worker_urls)), key=lambda i: in_flight[i])
        in_flight[idx] += 1
        try:
            async with sem_locks[idx]:
                r = await client.post(f"{worker_urls[idx]}/v1/chat/completions", json=body)
                if r.status_code != 200:
                    raise HTTPException(status_code=r.status_code, detail=r.text)
                return JSONResponse(r.json())
        finally:
            in_flight[idx] -= 1

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True, choices=["worker", "router"])
    ap.add_argument("--model-path", type=str, default="/tmp/cand")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=str, default="http://127.0.0.1:8100,http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103")
    args = ap.parse_args()

    if args.role == "worker":
        app = build_worker_app(args.model_path)
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    else:
        wlist = [u.strip() for u in args.workers.split(",") if u.strip()]
        app = build_router_app(wlist)
        uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")


if __name__ == "__main__":
    main()

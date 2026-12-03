#!/usr/bin/env python3
"""
Systems Pareto Benchmark for #3 SpliceMem on Muse-Glimmer-30B (RTX PRO 6000 Blackwell).

Directly compares across context lengths {4096, 8192, 16384, 32768, 65536, 98304, 131072}:
  1. Full Re-Prefill (no KV cache reuse)
  2. 52-Layer Full-KV Cache (traditional Block-Attention / TurboRAG caching all 52 layers)
  3. SpliceMem 13-Layer SWA-Dropped Global-NoPE (caching ONLY 13 global NoPE layers = 75% / 4.0x reduction)

Measures:
  - Exact KV cache footprint (MB and KB/tok)
  - Pinned CPU -> GPU PCIe H2D transfer latency (ms, median of 10 runs)
  - Measured GPU TTFT (ms & speedup x) for query prefill + first decode token
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time
from typing import Any, Dict, List

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL_ID = "meta-models/Muse-Glimmer-30B"
REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def bench_h2d_ms(n_layers: int, n_kv_heads: int, seq_len: int, head_dim: int, iters: int = 10) -> Dict[str, float]:
    """Measure pinned-host -> GPU H2D transfer time for [n_layers, 2, 1, n_kv_heads, seq_len, head_dim] BF16 KV."""
    shape = (n_layers, 2, 1, n_kv_heads, seq_len, head_dim)
    cpu_kv = torch.empty(shape, dtype=torch.bfloat16, pin_memory=True)
    cpu_kv.zero_()
    n_bytes = cpu_kv.numel() * cpu_kv.element_size()

    # Warmup
    for _ in range(2):
        g = cpu_kv.to("cuda:0", non_blocking=False)
        torch.cuda.synchronize()
        del g

    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g = cpu_kv.to("cuda:0", non_blocking=False)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
        del g

    del cpu_kv
    torch.cuda.empty_cache()
    return {
        "kv_mb": round(n_bytes / (1024 ** 2), 2),
        "kb_per_tok": round((n_bytes / max(1, seq_len)) / 1024.0, 3),
        "h2d_ms_median": round(statistics.median(times), 3),
        "h2d_gb_s": round((n_bytes / (1024 ** 3)) / (statistics.median(times) / 1000.0), 2),
    }


def make_synthetic_splice_cache(
    lm_cfg: Any,
    global_layers: List[int],
    p_len: int,
    ctx_len: int,
    device: torch.device,
) -> DynamicCache:
    """Construct a valid DynamicCache with ctx_len on global NoPE layers and p_len on local SWA layers."""
    cache = DynamicCache(config=lm_cfg)
    n_kv = lm_cfg.num_key_value_heads
    hd = lm_cfg.head_dim
    n_layers = lm_cfg.num_hidden_layers
    for l_idx in range(n_layers):
        t_len = ctx_len if l_idx in global_layers else p_len
        k = torch.zeros((1, n_kv, t_len, hd), dtype=torch.bfloat16, device=device)
        v = torch.zeros((1, n_kv, t_len, hd), dtype=torch.bfloat16, device=device)
        cache.update(k, v, l_idx)
    return cache


@torch.no_grad()
def chunked_full_prefill(lm, lm_head, full_ids: torch.Tensor, chunk_size: int = 8192):
    """Exact production chunked prefill (matches vLLM/SGLang) so 96K-128K Full 52L never falsely OOMs."""
    total_len = full_ids.shape[1]
    cache = DynamicCache(config=lm.config)
    last_h = None
    for start in range(0, total_len, chunk_size):
        end = min(total_len, start + chunk_size)
        chunk = full_ids[:, start:end]
        pos = torch.arange(start, end, device=full_ids.device).unsqueeze(0)
        cpos = torch.arange(start, end, device=full_ids.device)
        out = lm(input_ids=chunk, position_ids=pos, cache_position=cpos, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        if end == total_len:
            last_h = out.last_hidden_state[:, -1:, :]
        del out
    tok = lm_head(last_h).argmax(dim=-1)
    return tok, cache


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default=MODEL_ID)
    parser.add_argument("--revision", type=str, default=REV)
    parser.add_argument("--lengths", type=str, default="4096,8192,16384,32768,65536,98304,131072")
    parser.add_argument("--query-len", type=int, default=64)
    parser.add_argument("--prefix-len", type=int, default=64)
    parser.add_argument("--prefill-chunk-size", type=int, default=8192, help="Chunk size for OOM-free Full 52L prefill")
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    rev = args.revision if args.revision else None
    print(f"Loading {args.model_path} for SpliceMem 13L vs 52L Pareto benchmark...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, revision=rev, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        revision=rev,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    lm = model.model.language_model
    lm_cfg = lm.config
    n_layers = lm_cfg.num_hidden_layers
    n_kv = lm_cfg.num_key_value_heads
    hd = lm_cfg.head_dim
    global_layers = [i for i, lt in enumerate(lm_cfg.layer_types) if lt == "full_attention"]
    print(f"Architecture: {n_layers} layers ({len(global_layers)} global NoPE, {n_layers - len(global_layers)} local SWA), kv_heads={n_kv}, head_dim={hd}", flush=True)

    device = torch.device("cuda:0")
    q_ids = torch.randint(100, 10000, (1, args.query_len), device=device)

    rows = []
    for ctx_len in lengths:
        print(f"\n--- Context length = {ctx_len} tokens ---", flush=True)
        h2d_52 = bench_h2d_ms(n_layers, n_kv, ctx_len, hd, iters=10)
        h2d_13 = bench_h2d_ms(len(global_layers), n_kv, ctx_len, hd, iters=10)

        # 1. Measure Full 52-Layer Chunked Re-Prefill TTFT (ctx_len + query_len, OOM-free up to 128K!)
        full_ids = torch.randint(100, 10000, (1, ctx_len + args.query_len), device=device)
        full_times = []
        full_oom = False
        n_full_iters = 2 if ctx_len >= 65536 else 3
        try:
            for it in range(n_full_iters):
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, f_cache = chunked_full_prefill(lm, model.lm_head, full_ids, chunk_size=args.prefill_chunk_size)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                if it > 0:
                    full_times.append(dt)
                del f_cache
        except torch.cuda.OutOfMemoryError:
            full_oom = True
            print(f"  [OOM] Full 52-layer chunked prefill OOMed at ctx={ctx_len}; continuing with 13L SpliceMem!", flush=True)
        del full_ids
        torch.cuda.empty_cache()
        full_ttft_ms = round(statistics.median(full_times), 2) if (full_times and not full_oom) else None

        # 2. Measure SpliceMem Query-Only TTFT (13 global NoPE cached at ctx_len, 39 local SWA at prefix_len)
        splice_times = []
        pos_q = torch.arange(args.prefix_len, args.prefix_len + args.query_len, device=device).unsqueeze(0)
        for it in range(5):
            cache = make_synthetic_splice_cache(lm_cfg, global_layers, args.prefix_len, ctx_len, device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = lm(input_ids=q_ids, past_key_values=cache, position_ids=pos_q, use_cache=True)
            last_h = out.last_hidden_state[:, -1:, :]
            _ = model.lm_head(last_h).argmax(dim=-1)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if it > 0:
                splice_times.append(dt)
            del out, last_h, cache
        torch.cuda.empty_cache()
        splice_ttft_ms = round(statistics.median(splice_times), 2)

        # End-to-end TTFT when loading KV from host RAM over PCIe
        e2e_13_ms = round(splice_ttft_ms + h2d_13["h2d_ms_median"], 2)
        e2e_52_ms = round(splice_ttft_ms + h2d_52["h2d_ms_median"], 2)

        gpu_speedup = round(full_ttft_ms / max(0.1, splice_ttft_ms), 2) if full_ttft_ms is not None else None
        e2e_speedup = round(full_ttft_ms / max(0.1, e2e_13_ms), 2) if full_ttft_ms is not None else None

        rec = {
            "ctx_len": ctx_len,
            "query_len": args.query_len,
            "full_prefill_ttft_ms": full_ttft_ms,
            "full_prefill_oom": full_oom,
            "splice_gpu_ttft_ms": splice_ttft_ms,
            "splice_gpu_speedup_x": gpu_speedup,
            "kv_52L_mb": h2d_52["kv_mb"],
            "kv_13L_mb": h2d_13["kv_mb"],
            "kv_reduction_x": round(h2d_52["kv_mb"] / max(0.01, h2d_13["kv_mb"]), 2),
            "kv_52L_kb_per_tok": h2d_52["kb_per_tok"],
            "kv_13L_kb_per_tok": h2d_13["kb_per_tok"],
            "h2d_52L_ms": h2d_52["h2d_ms_median"],
            "h2d_13L_ms": h2d_13["h2d_ms_median"],
            "e2e_pcie_52L_ms": e2e_52_ms,
            "e2e_pcie_13L_ms": e2e_13_ms,
            "e2e_pcie_13L_speedup_x": e2e_speedup,
        }
        rows.append(rec)
        full_str = f"{full_ttft_ms:8.1f}ms" if full_ttft_ms is not None else "     OOM"
        sp_str = f"{gpu_speedup:6.1f}x" if gpu_speedup is not None else "   OOM"
        e2e_str = f"{e2e_speedup:6.1f}x" if e2e_speedup is not None else "   OOM"
        print(
            f"  ctx={ctx_len:6d} | Full={full_str} | Splice(GPU)={splice_ttft_ms:5.1f}ms ({sp_str}) | "
            f"KV 52L={rec['kv_52L_mb']:6.1f}MB vs 13L={rec['kv_13L_mb']:6.1f}MB (4.0x) | "
            f"H2D 52L={rec['h2d_52L_ms']:5.1f}ms vs 13L={rec['h2d_13L_ms']:4.1f}ms | E2E(PCIe 13L)={e2e_13_ms:5.1f}ms ({e2e_str})",
            flush=True,
        )

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model_path,
        "n_layers": n_layers,
        "n_global_nope_layers": len(global_layers),
        "global_layer_indices": global_layers,
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Pareto benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

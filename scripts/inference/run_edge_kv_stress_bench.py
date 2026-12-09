"""Edge & KV-Stressed Hardware Benchmark Runner (Desktop RTX 5090 32 GB & DGX Spark GB10 128 GB).

Uses the exact same vLLM Model Runner V2 + `VLLM_ENABLE_V1_MULTIPROCESSING=0` + `ngram_gpu` hook swap and
CUDA-graph dynamic Mamba builder patch as `run_vllm_tuned_matrix_sweep.py`, while recording:
1. Exact KV-cache block & token capacity (`kv_cache_num_blocks`) and clean OOM / init-failure telemetry when
   competing drafters (`1.30B` Release MTP, `DSpark`, `DFlash`) exceed tight VRAM budgets (e.g. `30B-NVFP4` on `32 GB` RTX 5090).
2. 34 representative multi-domain (`prose`, `code`, `agentic`, `structured`), multi-concurrency (`C=1..32`),
   long-context (`P=2048, 4096`), and multi-turn (`Turn 3 @ 2048`) cells per arm.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from halo.env import env_pinned
from scripts.inference.run_vllm_tuned_matrix_sweep import (
    _parse_dynamic_schedule,
    build_multiturn_prompt_tokens,
    build_prompt_tokens_with_agentic,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument(
        "--mode",
        required=True,
        choices=(
            "plain",
            "release_mtp",
            "dspark",
            "dflash",
            "dual_state_dynamic",
            "dual_state_fixed",
        ),
    )
    ap.add_argument("--drafter-path", default="")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--num-spec-tokens", type=int, default=3)
    ap.add_argument("--dynamic-schedule", default="")
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--concurrencies", default="1,2,4,8,16,32")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    ap.add_argument("--language-model-only", action="store_true")
    ap.add_argument("--zero-mm-limits", action="store_true")
    ap.add_argument("--kv-cache-dtype", default="auto")
    ap.add_argument("--distributed-executor-backend", default="")
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    sf_path: str | None = None
    if args.mode.startswith("dual_state"):
        from scripts.inference.vllm_zero_kv_dual_state_proposer import (  # noqa: PLC0415
            install_vllm_zero_kv_dual_state_hooks,
            resolve_dual_state_safetensors,
        )

        sf_path = str(resolve_dual_state_safetensors(args.drafter_path or None, model_name_or_path=args.model_path))
        install_vllm_zero_kv_dual_state_hooks(
            safetensors_path=sf_path,
            paired_layers=None,
            ssm_pairing="kv_blind_tail",
            enable_cudagraph=True,
        )

    import vllm.v1.worker.gpu.spec_decode as v2_sd  # noqa: PLC0415
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.config.speculative import SpeculativeConfig  # noqa: PLC0415
    from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadataBuilder  # noqa: PLC0415

    orig_repr = SpeculativeConfig.__repr__

    def _safe_repr(self: Any) -> str:
        try:
            return orig_repr(self)
        except AttributeError:
            return f"SpeculativeConfig(method={self.method!r}, num_spec_tokens={self.num_speculative_tokens})"

    SpeculativeConfig.__repr__ = _safe_repr  # type: ignore[method-assign]

    def _dynamic_mamba_cg_capture(self: Any, common_attn_metadata: Any) -> Any:
        m = common_attn_metadata
        assert m.max_query_len <= 1 + self.num_spec_tokens and m.num_reqs <= self.decode_cudagraph_max_bs
        num_accepted_tokens = torch.diff(m.query_start_loc) if self.num_spec_tokens > 0 else None
        return self.build(0, m, num_accepted_tokens=num_accepted_tokens)

    BaseMambaAttentionMetadataBuilder.build_for_cudagraph_capture = _dynamic_mamba_cg_capture  # type: ignore[method-assign]

    dyn_sched = _parse_dynamic_schedule(args.dynamic_schedule) if args.dynamic_schedule else None

    spec_cfg: dict[str, Any] | None = None
    if args.mode == "plain":
        spec_cfg = None
    elif args.mode == "release_mtp":
        spec_cfg = {"method": "mtp", "num_speculative_tokens": 1}
        if dyn_sched:
            spec_cfg["num_speculative_tokens_per_batch_size"] = dyn_sched
    elif args.mode == "dspark":
        spec_cfg = {
            "method": "dspark",
            "model": args.drafter_path or "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-DSpark-bf16",
            "num_speculative_tokens": args.num_spec_tokens,
        }
        if dyn_sched:
            spec_cfg["num_speculative_tokens_per_batch_size"] = dyn_sched
    elif args.mode == "dflash":
        spec_cfg = {
            "method": "dflash",
            "model": args.drafter_path or "SergiioB/Nemotron-3.5-Lightning-30B-A3B-DFlash-BF16",
            "num_speculative_tokens": args.num_spec_tokens,
        }
        if dyn_sched:
            spec_cfg["num_speculative_tokens_per_batch_size"] = dyn_sched
    elif args.mode.startswith("dual_state"):
        spec_cfg = {
            "method": "ngram_gpu",
            "num_speculative_tokens": args.num_spec_tokens,
            "prompt_lookup_min": 2,
            "prompt_lookup_max": 4,
        }
        if dyn_sched:
            spec_cfg["num_speculative_tokens_per_batch_size"] = dyn_sched

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_init0 = time.perf_counter()
    tp_hook_pythonpath: str | None = None
    if args.tensor_parallel_size > 1 and args.mode.startswith("dual_state") and sf_path is not None:
        import os  # noqa: PLC0415
        import tempfile  # noqa: PLC0415

        repo_root = str(Path(__file__).resolve().parents[2])
        hook_dir = Path(tempfile.mkdtemp(prefix="halo_edge_tp_hook_"))
        (hook_dir / "sitecustomize.py").write_text(
            f"import sys; sys.path.insert(0, {repo_root!r})\n"
            "import vllm.config.speculative as _sc\n"
            "from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadataBuilder as _MB\n"
            "import torch as _t\n"
            "_orig_r = _sc.SpeculativeConfig.__repr__\n"
            "def _sr(self):\n"
            "    try: return _orig_r(self)\n"
            "    except AttributeError: return f'SpeculativeConfig({self.method})'\n"
            "_sc.SpeculativeConfig.__repr__ = _sr\n"
            "def _dm(self, m):\n"
            "    assert m.max_query_len <= 1 + self.num_spec_tokens and m.num_reqs <= self.decode_cudagraph_max_bs\n"
            "    na = _t.diff(m.query_start_loc) if self.num_spec_tokens > 0 else None\n"
            "    return self.build(0, m, num_accepted_tokens=na)\n"
            "_MB.build_for_cudagraph_capture = _dm\n"
            "from scripts.inference.vllm_zero_kv_dual_state_proposer import install_vllm_zero_kv_dual_state_hooks\n"
            f"install_vllm_zero_kv_dual_state_hooks(safetensors_path={sf_path!r}, "
            "paired_layers=None, ssm_pairing='kv_blind_tail', enable_cudagraph=True)\n",
            encoding="utf-8",
        )
        cur_pp = os.environ.get("PYTHONPATH", "")
        tp_hook_pythonpath = f"{hook_dir}:{repo_root}:{cur_pp}" if cur_pp else f"{hook_dir}:{repo_root}"

    mp_flag = "0" if args.tensor_parallel_size == 1 else "1"
    pp_ctx = (
        env_pinned("PYTHONPATH", tp_hook_pythonpath)
        if tp_hook_pythonpath is not None
        else env_pinned("VLLM_ENABLE_V1_MULTIPROCESSING", mp_flag)
    )
    extra_llm_kwargs: dict[str, Any] = {}
    if args.language_model_only:
        extra_llm_kwargs["language_model_only"] = True
    if args.zero_mm_limits:
        extra_llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0, "audio": 0}
    if args.kv_cache_dtype and args.kv_cache_dtype != "auto":
        extra_llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if args.distributed_executor_backend:
        extra_llm_kwargs["distributed_executor_backend"] = args.distributed_executor_backend

    try:
        with env_pinned("VLLM_ENABLE_V1_MULTIPROCESSING", mp_flag), pp_ctx:
            llm = LLM(
                model=args.model_path,
                trust_remote_code=True,
                dtype=args.dtype,
                tensor_parallel_size=args.tensor_parallel_size,
                max_model_len=args.max_model_len,
                max_num_seqs=args.max_num_seqs,
                gpu_memory_utilization=args.gpu_memory_utilization,
                enforce_eager=False,
                enable_prefix_caching=False,
                disable_log_stats=False,
                speculative_config=spec_cfg,
                **extra_llm_kwargs,
            )
    except Exception as exc:
        err_payload = {
            "status": "oom_or_init_error",
            "mode": args.mode,
            "model_path": args.model_path,
            "drafter_path": args.drafter_path,
            "max_model_len": args.max_model_len,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "hardware_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
            "total_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:1500],
        }
        out_path.write_text(json.dumps(err_payload, indent=2))
        print("ENGINE_INIT_FAILED:", json.dumps(err_payload), flush=True)
        return

    init_s = round(time.perf_counter() - t_init0, 2)

    kv_cache_num_blocks = 0
    try:
        engine_core = llm.llm_engine.engine_core.engine_core
        kv_cfg = engine_core.model_executor.driver_worker.worker.model_runner.kv_cache_config
        kv_cache_num_blocks = int(getattr(kv_cfg, "num_blocks", 0))
    except Exception:
        with contextlib.suppress(Exception):
            kv_cache_num_blocks = int(getattr(llm.llm_engine.vllm_config.cache_config, "num_gpu_blocks", 0) or 0)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    concs = [int(x) for x in args.concurrencies.split(",") if x.strip()]

    cells_spec: list[tuple[str, int, int, int]] = []
    for c in concs:
        for dom in ("prose", "code", "agentic", "structured"):
            cells_spec.append((dom, 512, c, 1))
    for dom in ("prose", "agentic"):
        cells_spec.append((dom, 2048, 1, 1))
        cells_spec.append((dom, 2048, min(8, max(concs)), 1))
        if args.max_model_len >= 4608:
            cells_spec.append((dom, 4096, 1, 1))
            cells_spec.append((dom, 4096, min(4, max(concs)), 1))
        cells_spec.append((dom, 2048, min(4, max(concs)), 3))

    sp_warm = SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=True)
    sp_eval = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, ignore_eos=True)

    warm_p = build_prompt_tokens_with_agentic(tokenizer, domain="prose", target_tokens=128, concurrency=max(concs))
    for wc in concs:
        llm.generate([{"prompt_token_ids": p} for p in warm_p[:wc]], sp_warm, use_tqdm=False)

    results: list[dict[str, Any]] = []
    for dom, p_len, c, turn_no in cells_spec:
        if turn_no > 1:
            p_lists = build_multiturn_prompt_tokens(
                tokenizer, domain=dom, turn_number=turn_no, target_tokens=p_len, concurrency=c
            )
        else:
            p_lists = build_prompt_tokens_with_agentic(tokenizer, domain=dom, target_tokens=p_len, concurrency=c)
        prompts = [{"prompt_token_ids": p} for p in p_lists]

        llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)
        spec_obj = getattr(v2_sd, "_halo_last_speculator", None)
        if spec_obj is not None and hasattr(spec_obj, "reset_telemetry"):
            spec_obj.reset_telemetry()

        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp_eval, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        gen_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        agg_tps = round(gen_tok / max(1e-6, elapsed), 2)
        stream_tps = round(agg_tps / max(1, c), 2)

        tau_val = None
        if spec_obj is not None and hasattr(spec_obj, "get_telemetry"):
            tel = spec_obj.get_telemetry()
            tau_val = tel.get("mean_acceptance_tau")

        row = {
            "mode": args.mode,
            "domain": dom,
            "turn_number": turn_no,
            "target_prompt_tokens": p_len,
            "concurrency": c,
            "generated_tokens_total": gen_tok,
            "elapsed_s": round(elapsed, 4),
            "aggregate_tok_per_s": agg_tps,
            "per_stream_tok_per_s": stream_tps,
            "kv_cache_num_blocks": kv_cache_num_blocks,
            "mean_acceptance_tau": round(float(tau_val), 3) if tau_val else None,
        }
        results.append(row)
        print(
            f"[{args.mode}] {dom} T={turn_no} P={p_len} C={c} -> {agg_tps:.2f} tok/s (blocks={kv_cache_num_blocks})",
            flush=True,
        )

    payload = {
        "status": "ok",
        "mode": args.mode,
        "model_path": args.model_path,
        "drafter_path": args.drafter_path,
        "hardware_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
        "total_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "max_model_len": args.max_model_len,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "engine_init_s": init_s,
        "kv_cache_num_blocks": kv_cache_num_blocks,
        "num_cells": len(results),
        "cells": results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"SAVED {out_path} ({len(results)} cells, blocks={kv_cache_num_blocks})", flush=True)
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

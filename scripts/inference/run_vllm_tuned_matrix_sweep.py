"""Production-grade, tuned-against-tuned speculative decoding benchmark inside `halo:vllm-0.32.0` (Model Runner V2,
`VLLM_COMPILE`, `FULL_AND_PIECEWISE` CUDA graphs, FlashInfer/FlashAttention, Triton Mamba-2 SSD/SSU) on
`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

Evaluates across:
  - Concurrency: `C in {1, 2, 4, 8, 16, 32, 64, 96, 128}`
  - Prompt sizes: `P in {64, 512, 2048, 8192}` tokens
  - Domains: `prose`, `code` (software), `agentic` (tool/function calling), and `structured` (JSON/YAML/SQL)

Supported tuned engine modes (`--mode`):
  - `plain`              : Tuned Plain `vLLM` (single-token decode CUDA graphs, zero spec overhead)
  - `release_mtp`        : Tuned Shipped `1.30B` MoE Release MTP (`method="mtp"`, `K=1` + optional dynamic batch cutoff)
  - `shipped_dflash`     : Tuned Shipped NVIDIA 6-layer `DFlash` (`SergiioB/Nemotron-3.5-Lightning-30B-A3B-DFlash-BF16`)
  - `shipped_dspark`     : Tuned Shipped NVIDIA 6-layer `DSpark` (`mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-DSpark-bf16`)
  - `trained_dflash2`    : Tuned Native `DFlash2DraftModel` (`method="dflash"`, trained on our 16K multi-domain corpus)
  - `dual_state_fixed`   : Tuned Halo `Zero-KV Dual-State` (`0.00 B` extra KV/SSM cache, fixed `K`)
  - `dual_state_dynamic` : Tuned Halo `Zero-KV Dual-State` (`0.00 B` extra KV/SSM cache, dynamic `num_speculative_tokens_per_batch_size`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from halo.env import env_pinned
from scripts.inference.domain_prompt_builder import build_domain_prompt_token_lists

_AGENTIC_CORPUS: tuple[str, ...] = (
    '{"tools":[{"name":"query_metrics","description":"Execute PromQL range query","parameters":{"type":"object","properties":{"expr":{"type":"string"},"step_s":{"type":"integer"},"cluster":{"type":"string"}},"required":["expr","cluster"]}},{"name":"scale_deployment","description":"Adjust replica count with PDB check","parameters":{"type":"object","properties":{"namespace":{"type":"string"},"deployment":{"type":"string"},"replicas":{"type":"integer"}},"required":["namespace","deployment","replicas"]}},{"name":"create_incident_note","description":"Append timeline entry to PagerDuty incident","parameters":{"type":"object","properties":{"incident_id":{"type":"string"},"severity":{"type":"string"},"summary":{"type":"string"}},"required":["incident_id","summary"]}}]}\n',
    "Observation [step=1, tool=query_metrics]: p99_latency_ms=412.6, cpu_throttled_pct=84.2, active_pods=6, pending_queue=1480 on cluster=prod-eu-west-1 namespace=payments.\n"
    "Observation [step=2, tool=check_pdb]: deployment=payment-authorizer minAvailable=5 maxTotalReplicas=24 currentHealthy=6.\n",
)

_AGENTIC_TASKS: tuple[str, ...] = (
    "Act as an autonomous SRE agent: diagnose the bottleneck from the tool schemas and observations above, emit the exact sequence of JSON tool calls required to remediate and log the incident, and verify safety invariants.",
    "Given the available tool definitions and telemetry observations above, plan a safe multi-step remediation workflow and output the next structured JSON function call with exact validated arguments.",
    "Evaluate whether scaling or circuit-breaking should execute first under the PodDisruptionBudget above, then emit a JSON `tool_calls` array followed by a concise verification rubric.",
    "Synthesize an agentic ReAct execution trace (`Thought`, `Action`, `Action Input` JSON) that resolves the queue backlog above without violating quorum or max-replica constraints.",
)


def build_prompt_tokens_with_agentic(
    tokenizer: Any,
    *,
    domain: str,
    target_tokens: int,
    concurrency: int,
) -> list[list[int]]:
    if domain != "agentic":
        return build_domain_prompt_token_lists(
            tokenizer, domain=domain, target_tokens=target_tokens, concurrency=concurrency
        )
    rows: list[list[int]] = []
    for idx in range(concurrency):
        task = _AGENTIC_TASKS[idx % len(_AGENTIC_TASKS)] + f" (Session #{idx + 1})"
        base_rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": task}], tokenize=False, add_generation_prompt=True
        )
        base_ids = list(tokenizer(base_rendered, add_special_tokens=False).input_ids)
        if len(base_ids) >= target_tokens:
            short_task = _AGENTIC_TASKS[idx % len(_AGENTIC_TASKS)][:120] + f" (#{idx + 1})"
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": short_task}], tokenize=False, add_generation_prompt=True
            )
            rows.append(list(tokenizer(rendered, add_special_tokens=False).input_ids))
            continue
        chunks: list[str] = []
        step = 0
        while True:
            chunks.append(_AGENTIC_CORPUS[(idx + step) % len(_AGENTIC_CORPUS)])
            step += 1
            body = "".join(chunks) + "\n\nAgent Instruction: " + task
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True
            )
            cand_ids = list(tokenizer(rendered, add_special_tokens=False).input_ids)
            if len(cand_ids) >= target_tokens:
                overshoot = len(cand_ids) - target_tokens
                if overshoot > 4:
                    prefix_ids = list(tokenizer("".join(chunks), add_special_tokens=False).input_ids)
                    keep_n = max(8, len(prefix_ids) - overshoot)
                    trimmed = tokenizer.decode(prefix_ids[:keep_n], skip_special_tokens=True)
                    body = trimmed + "\n\nAgent Instruction: " + task
                    rendered = tokenizer.apply_chat_template(
                        [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True
                    )
                    cand_ids = list(tokenizer(rendered, add_special_tokens=False).input_ids)
                rows.append(cand_ids)
                break
    return rows


def build_multiturn_prompt_tokens(
    tokenizer: Any,
    *,
    domain: str,
    turn_number: int,
    target_tokens: int,
    concurrency: int,
) -> list[list[int]]:
    """Build `concurrency` rendered prompts at the 2nd, 3rd, or 4th user turn (`turn_number in {2, 3, 4}`) inside a realistic
    ongoing `domain` conversation calibrated to `target_tokens` total context tokens."""
    prior_exchanges: dict[str, tuple[tuple[str, str], ...]] = {
        "prose": (
            (
                "Explain how Raft and Multi-Paxos decouple leader leases from quorum replication on NVMe storage.",
                "Raft ties log commitment to monotonically increasing leader terms so a stale leader cannot overwrite quorum-replicated entries, whereas lease-based reads avoid round-trip quorum checks at the cost of bounded clock-drift vulnerability.",
            ),
            (
                "How does background SSD garbage collection interact with those leader lease timeouts?",
                "NVMe FTL compaction stalls local fsync and heartbeat threads for tens of milliseconds; if lease timers are tighter than p99.9 IO tail latency, followers trigger spurious elections and amplify read-modify-write traffic.",
            ),
            (
                "Propose concrete admission-control and hedged-read guardrails to bound that tail amplification.",
                "Token-bucket IO admission caps compaction bandwidth during peak quorum traffic, while hedged quorum reads issue a secondary replica probe after p95 latency and cancel redundant work on first quorum response.",
            ),
        ),
        "code": (
            (
                "Implement a bounded lock-free Chase-Lev work-stealing deque skeleton in Python.",
                "class ChaseLevDeque:\n    def __init__(self, cap: int = 1024) -> None:\n        self.cap = cap\n        self.buf = [None] * cap\n        self.top = 0\n        self.bottom = 0\n",
            ),
            (
                "Add `push_bottom` and `steal_top` methods handling wrap-around indexing and empty-queue races.",
                "    def push_bottom(self, item: object) -> bool:\n        if self.bottom - self.top >= self.cap:\n            return False\n        self.buf[self.bottom % self.cap] = item\n        self.bottom += 1\n        return True\n",
            ),
            (
                "Add per-worker steal-contention counters and backpressure watermarks.",
                "    def contention_ratio(self) -> float:\n        total = max(1, self.steals_ok + self.steals_aborted)\n        return self.steals_aborted / total\n",
            ),
        ),
        "agentic": (
            (
                'Available tools: `[{"name":"query_metrics"},{"name":"scale_deployment"},{"name":"check_pdb"}]`. Latency spiked on `payments`; begin diagnosis.',
                '{"tool_calls":[{"name":"query_metrics","arguments":{"cluster":"prod-eu-west-1","expr":"histogram_quantile(0.99, rate(http_request_duration_seconds_bucket[2m]))"}}]}',
            ),
            (
                'Observation: `{"p99_ms": 418.2, "cpu_throttled_pct": 86.5, "active_pods": 6}`. Check PodDisruptionBudget before scaling.',
                '{"tool_calls":[{"name":"check_pdb","arguments":{"namespace":"payments","deployment":"payment-authorizer"}}]}',
            ),
            (
                'Observation: `{"minAvailable": 5, "maxReplicas": 24, "healthy": 6, "shard_5_lease_locked": true}`. Scale safely around shard 5.',
                '{"tool_calls":[{"name":"scale_deployment","arguments":{"namespace":"payments","deployment":"payment-authorizer","replicas":12}}]}',
            ),
        ),
        "structured": (
            (
                "Design a v1 PostgreSQL DDL table for immutable double-entry ledger postings.",
                "CREATE TABLE ledger_postings_v1 (posting_id BIGINT PRIMARY KEY, account_id UUID NOT NULL, amount_minor BIGINT NOT NULL, currency CHAR(3) NOT NULL);",
            ),
            (
                "Extend to v2 with multi-tenant composite partitioning and idempotency keys in JSON Schema.",
                '{"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","required":["tenant_id","posting_id","idempotency_key","amount_minor"]}',
            ),
            (
                "Add a Kubernetes CronJob YAML manifest for hourly partition maintenance and reconciliation.",
                "apiVersion: batch/v1\nkind: CronJob\nmetadata:\n  name: ledger-partition-reconciler\nspec:\n  schedule: \"0 * * * *\"\n",
            ),
        ),
    }
    final_tasks = {
        "prose": "Synthesize every prior turn in our conversation above into a final verified operational architecture checklist and failure-mode matrix.",
        "code": "Integrate and extend all prior turns in our conversation above with a complete async worker pool, deterministic unit tests, and complexity bounds.",
        "agentic": "Given every tool call and observation across the turns above, verify all post-conditions and emit the next JSON `tool_calls` payload plus final incident state.",
        "structured": "Unify all schemas and manifests from our prior turns above into a single consistent transactional SQL migration + validated JSON configuration bundle.",
    }
    n_prior = max(1, min(3, turn_number - 1))
    exch = prior_exchanges[domain][:n_prior]
    rows: list[list[int]] = []
    # Seed context filler from single-turn builder if target_tokens exceeds base multi-turn history
    base_fillers = build_prompt_tokens_with_agentic(tokenizer, domain=domain, target_tokens=max(128, target_tokens), concurrency=concurrency)
    for idx in range(concurrency):
        msgs: list[dict[str, str]] = []
        for t_i, (u_txt, a_txt) in enumerate(exch):
            msgs.append({"role": "user", "content": f"{u_txt} (Turn {t_i + 1}, Req #{idx + 1})"})
            msgs.append({"role": "assistant", "content": a_txt})
        last_u = f"{final_tasks[domain]} (Turn {turn_number}, Req #{idx + 1})"
        msgs.append({"role": "user", "content": last_u})
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = list(tokenizer(rendered, add_special_tokens=False).input_ids)
        if len(ids) < target_tokens:
            need = target_tokens - len(ids)
            extra_txt = tokenizer.decode(base_fillers[idx][: max(16, need)], skip_special_tokens=True)
            msgs[0]["content"] = extra_txt + "\n\n" + msgs[0]["content"]
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = list(tokenizer(rendered, add_special_tokens=False).input_ids)
        rows.append(ids)
    return rows


def _parse_dynamic_schedule(spec_str: str) -> list[tuple[int, int, int]]:
    """Parse batch-range schedule string such as `1-1:3,2-16:2,17-48:1,49-128:0`."""
    out: list[tuple[int, int, int]] = []
    for item in spec_str.split(","):
        item = item.strip()
        if not item:
            continue
        rng, k_s = item.split(":")
        lo_s, hi_s = rng.split("-")
        out.append((int(lo_s), int(hi_s), int(k_s)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--dual-state-safetensors", default="")
    parser.add_argument(
        "--dual-state-pairs",
        default="",
        help="Optional comma-separated mamba:attn pairs such as '18:19,25:26,32:33,41:42'; auto-detected if omitted.",
    )
    parser.add_argument(
        "--ssm-pairing",
        default="kv_blind_tail",
        choices=("kv_blind_tail", "preceding"),
        help="Mamba-to-GQA layer pairing policy when --dual-state-pairs is omitted.",
    )
    parser.add_argument("--dflash2-model-dir", default="")
    parser.add_argument("--num-spec-tokens", type=int, default=3)
    parser.add_argument("--dynamic-schedule", default="")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--language-model-only", action="store_true")
    parser.add_argument("--zero-mm-limits", action="store_true")
    parser.add_argument("--mamba-ssm-cache-dtype", default="")
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--cells-json",
        default="",
        help="Optional JSON list of [domain, prompt_tokens, concurrency] cells; otherwise runs full grid.",
    )
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    if args.mode.startswith("dual_state"):
        from scripts.inference.vllm_zero_kv_dual_state_proposer import (  # noqa: PLC0415
            install_vllm_zero_kv_dual_state_hooks,
            resolve_dual_state_safetensors,
        )

        resolved_dual_state_sf = resolve_dual_state_safetensors(
            args.dual_state_safetensors,
            model_name_or_path=args.model_path,
        )
        args.dual_state_safetensors = resolved_dual_state_sf

        paired_override: tuple[tuple[int, int], ...] | None = None
        if args.dual_state_pairs.strip():
            paired_override = tuple(
                (int(item.split(":")[0]), int(item.split(":")[1]))
                for item in args.dual_state_pairs.split(",")
                if item.strip()
            )
        install_vllm_zero_kv_dual_state_hooks(
            safetensors_path=resolved_dual_state_sf,
            paired_layers=paired_override,
            ssm_pairing=args.ssm_pairing,
            enable_cudagraph=True,
        )

    import torch  # noqa: PLC0415 — optional vLLM-image dependency
    import vllm.v1.worker.gpu.spec_decode as v2_sd  # noqa: PLC0415 — optional vLLM-image dependency
    from vllm import LLM, SamplingParams  # noqa: PLC0415 — optional vLLM-image dependency
    from vllm.config.speculative import SpeculativeConfig  # noqa: PLC0415 — optional vLLM-image dependency
    from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadataBuilder  # noqa: PLC0415

    # Fix two upstream vLLM 0.32.0 bugs with `num_speculative_tokens_per_batch_size` on hybrid Mamba models:
    # 1) SpeculativeConfig.__repr__ assumes draft_model_config is non-None.
    # 2) BaseMambaAttentionMetadataBuilder.build_for_cudagraph_capture asserts `m.max_query_len == 1 + self.num_spec_tokens`,
    #    right after asserting `m.max_query_len <= 1 + self.num_spec_tokens`, breaking FULL CUDA graph capture for dynamic
    #    batch-size schedules where `1 <= m.max_query_len <= 1 + self.num_spec_tokens`.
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
    elif args.mode.startswith("release_mtp"):
        spec_cfg = {"method": "mtp", "num_speculative_tokens": 1}
        if dyn_sched:
            spec_cfg["num_speculative_tokens_per_batch_size"] = dyn_sched
    elif args.mode.startswith("shipped_dflash"):
        spec_cfg = {
            "method": "dflash",
            "model": "SergiioB/Nemotron-3.5-Lightning-30B-A3B-DFlash-BF16",
            "num_speculative_tokens": args.num_spec_tokens,
        }
        if dyn_sched:
            spec_cfg["num_speculative_tokens_per_batch_size"] = dyn_sched
    elif args.mode.startswith("shipped_dspark"):
        spec_cfg = {
            "method": "dspark",
            "model": "mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-DSpark-bf16",
            "num_speculative_tokens": args.num_spec_tokens,
        }
        if dyn_sched:
            spec_cfg["num_speculative_tokens_per_batch_size"] = dyn_sched
    elif args.mode.startswith("trained_dflash2"):
        assert args.dflash2_model_dir, "--dflash2-model-dir required for trained_dflash2"
        spec_cfg = {
            "method": "dflash",
            "model": args.dflash2_model_dir,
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
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    t_init0 = time.perf_counter()
    tp_hook_pythonpath: str | None = None
    if args.tensor_parallel_size > 1 and args.mode.startswith("dual_state"):
        import tempfile  # noqa: PLC0415

        hook_dir = Path(tempfile.mkdtemp(prefix="halo_vllm_tp_hook_"))
        pairs_repr = repr(paired_override)
        (hook_dir / "sitecustomize.py").write_text(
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
            f"install_vllm_zero_kv_dual_state_hooks(safetensors_path={args.dual_state_safetensors!r}, "
            f"paired_layers={pairs_repr}, ssm_pairing={args.ssm_pairing!r}, enable_cudagraph=True)\n",
            encoding="utf-8",
        )
        cur_pp = os.environ.get("PYTHONPATH", "")
        tp_hook_pythonpath = f"{hook_dir}:{cur_pp}" if cur_pp else str(hook_dir)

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
    if args.mamba_ssm_cache_dtype:
        extra_llm_kwargs["mamba_ssm_cache_dtype"] = args.mamba_ssm_cache_dtype
    with env_pinned("VLLM_ENABLE_V1_MULTIPROCESSING", mp_flag), pp_ctx:
        llm = LLM(
            model=args.model_path,
            trust_remote_code=True,
            dtype="bfloat16",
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
    init_s = time.perf_counter() - t_init0

    # Extract KV cache token capacity & peak memory from vLLM engine
    kv_cache_tokens = 0
    try:
        engine_core = llm.llm_engine.engine_core.engine_core
        kv_cfg = engine_core.model_executor.driver_worker.worker.model_runner.kv_cache_config
        kv_cache_tokens = int(getattr(kv_cfg, "num_blocks", 0))
    except Exception:
        pass

    if args.cells_json:
        cells_raw = (
            Path(args.cells_json).read_text(encoding="utf-8")
            if Path(args.cells_json).is_file()
            else args.cells_json
        )
        cells = json.loads(cells_raw)
    else:
        cells = []
        # Full Concurrency x Prompt Size x Multi-Domain x Multi-Turn Grid
        # 1. Concurrency scaling C=1..128 at P=512 (Turn 1) across all 4 domains (prose, code, agentic, structured)
        for dom in ("prose", "code", "agentic", "structured"):
            for c in (1, 2, 4, 8, 16, 32, 64, 96, 128):
                cells.append([dom, 512, c, 1])
        # 2. Prompt-size scaling P in {64, 2048, 8192} (Turn 1) across low, medium, and high concurrency across domains
        for dom in ("prose", "code", "agentic", "structured"):
            for p_len, c_list in ((64, (1, 8, 32, 96)), (2048, (1, 4, 16, 48)), (8192, (1, 4, 16))):
                for c in c_list:
                    cells.append([dom, p_len, c, 1])
        # 3. Multi-turn context evolution (2nd, 3rd, and 4th prompt in the same conversation across lengths & concurrencies)
        for dom in ("prose", "code", "agentic", "structured"):
            for turn_no, p_len in ((2, 1024), (3, 2048), (4, 4096)):
                for c in (1, 4, 16):
                    cells.append([dom, p_len, c, turn_no])

    sp_warm = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    sp_eval = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, ignore_eos=True)

    # Warmup kernels & CUDA graphs across representative batch sizes
    warm_p = build_prompt_tokens_with_agentic(tokenizer, domain="prose", target_tokens=128, concurrency=32)
    for wc in (1, 2, 4, 8, 16, 32):
        llm.generate([{"prompt_token_ids": p} for p in warm_p[:wc]], sp_warm, use_tqdm=False)

    results: list[dict[str, Any]] = []
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for cell in cells:
        dom, p_len, c = cell[0], int(cell[1]), int(cell[2])
        turn_no = int(cell[3]) if len(cell) >= 4 else 1
        if turn_no > 1:
            p_lists = build_multiturn_prompt_tokens(
                tokenizer, domain=dom, turn_number=turn_no, target_tokens=p_len, concurrency=c
            )
        else:
            p_lists = build_prompt_tokens_with_agentic(tokenizer, domain=dom, target_tokens=p_len, concurrency=c)
        prompts = [{"prompt_token_ids": p} for p in p_lists]
        actual_p_mean = sum(len(p) for p in p_lists) / max(1, len(p_lists))

        # Short shape warmup for exact CUDA graph bucket
        llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True), use_tqdm=False)

        spec_obj = getattr(v2_sd, "_halo_last_speculator", None)
        if spec_obj is not None:
            spec_obj.reset_telemetry()

        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp_eval, use_tqdm=False)
        elapsed = time.perf_counter() - t0

        gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
        first_ids = list(outs[0].outputs[0].token_ids[:64])
        first_sha = hashlib.sha256(json.dumps(first_ids).encode("utf-8")).hexdigest()[:16]
        telem = spec_obj.get_telemetry() if spec_obj is not None else {}

        rec = {
            "mode": args.mode,
            "num_spec_tokens": args.num_spec_tokens,
            "dynamic_schedule": args.dynamic_schedule,
            "domain": dom,
            "turn_number": turn_no,
            "target_prompt_tokens": p_len,
            "actual_prompt_tokens_mean": round(actual_p_mean, 1),
            "concurrency": c,
            "max_new_tokens": args.max_new_tokens,
            "generated_tokens_total": gen_tokens,
            "elapsed_s": round(elapsed, 4),
            "aggregate_tok_per_s": round(gen_tokens / elapsed, 2),
            "per_stream_tok_per_s": round((gen_tokens / c) / elapsed, 2),
            "kv_cache_num_blocks": kv_cache_tokens,
            "engine_init_s": round(init_s, 2),
            "first_stream_prefix64_sha256": first_sha,
            **telem,
        }
        results.append(rec)
        print(json.dumps(rec), flush=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Launch an OpenAI-compatible `vllm serve` HTTP endpoint accelerated by Halo's Zero-KV Dual-State block drafter
(`mtp.dual_state.*`), automatically resolving public HuggingFace drafter checkpoints and hardware-roofline dynamic
batch schedules across single-GPU and multi-GPU (`TP >= 1`) workers."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from halo.env import env_pinned, env_str
from scripts.inference.vllm_zero_kv_dual_state_proposer import (
    DEFAULT_ROOFLINE_SCHEDULES,
    resolve_dual_state_safetensors,
)


def _parse_schedule(spec: str) -> dict[str, int]:
    table: dict[str, int] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        lhs, rhs = item.split(":")
        k_val = int(rhs)
        if "-" in lhs:
            lo, hi = (int(x) for x in lhs.split("-", 1))
            for bs in range(lo, hi + 1):
                table[str(bs)] = k_val
        else:
            table[str(int(lhs))] = k_val
    return table


def build_vllm_serve_spec_config(
    *,
    num_spec_tokens: int,
    dynamic_schedule: str,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "method": "ngram_gpu",
        "num_speculative_tokens": num_spec_tokens,
        "prompt_lookup_min": 2,
        "prompt_lookup_max": 4,
    }
    if dynamic_schedule.strip():
        cfg["num_speculative_tokens_per_batch_size"] = _parse_schedule(dynamic_schedule)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Extra unrecognized flags (e.g. --max-num-seqs 128) are forwarded directly to `vllm serve`.",
    )
    parser.add_argument("--model", required=True, help="Target trunk Hub ID or local directory.")
    parser.add_argument(
        "--drafter",
        default="",
        help="HuggingFace Hub ID (e.g. Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether) or local .safetensors.",
    )
    parser.add_argument(
        "--num-spec-tokens", type=int, default=0, help="Override K_max (0 = hardware-roofline default)."
    )
    parser.add_argument(
        "--dynamic-schedule", default="auto", help="Dynamic batch schedule ('auto', '' for static, or '1-16:3,...')."
    )
    parser.add_argument("--ssm-pairing", default="kv_blind_tail", choices=("kv_blind_tail", "preceding"))
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=12288)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dry-run", action="store_true", help="Print resolved command and hook without launching.")
    args, extra_vllm_args = parser.parse_known_args()

    resolved_sf = resolve_dual_state_safetensors(args.drafter, model_name_or_path=args.model)
    base_name = Path(args.model.rstrip("/")).name
    default_k, default_sched = DEFAULT_ROOFLINE_SCHEDULES.get(base_name, (3, "1-16:3,17-128:2"))
    k_max = args.num_spec_tokens if args.num_spec_tokens > 0 else default_k
    dyn_sched = default_sched if args.dynamic_schedule == "auto" else args.dynamic_schedule
    spec_cfg = build_vllm_serve_spec_config(num_spec_tokens=k_max, dynamic_schedule=dyn_sched)

    repo_root = str(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory(prefix="halo_vllm_serve_hook_") as hook_dir:
        sitecustomize = Path(hook_dir) / "sitecustomize.py"
        sitecustomize.write_text(
            "import sys\n"
            f"if {repo_root!r} not in sys.path:\n"
            f"    sys.path.insert(0, {repo_root!r})\n"
            "try:\n"
            "    import torch as _t\n"
            "    import vllm.config.speculative as _sc\n"
            "    from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadataBuilder as _MB\n"
            "    _orig_r = _sc.SpeculativeConfig.__repr__\n"
            "    def _sr(self):\n"
            "        try: return _orig_r(self)\n"
            "        except AttributeError: return f'SpeculativeConfig({self.method})'\n"
            "    _sc.SpeculativeConfig.__repr__ = _sr\n"
            "    def _dm(self, m):\n"
            "        assert m.max_query_len <= 1 + self.num_spec_tokens and m.num_reqs <= self.decode_cudagraph_max_bs\n"
            "        na = _t.diff(m.query_start_loc) if self.num_spec_tokens > 0 else None\n"
            "        return self.build(0, m, num_accepted_tokens=na)\n"
            "    _MB.build_for_cudagraph_capture = _dm\n"
            "    from scripts.inference.vllm_zero_kv_dual_state_proposer import install_vllm_zero_kv_dual_state_hooks\n"
            f"    install_vllm_zero_kv_dual_state_hooks(safetensors_path={resolved_sf!r}, "
            f"ssm_pairing={args.ssm_pairing!r}, enable_cudagraph=True)\n"
            "except Exception:\n"
            "    pass\n",
            encoding="utf-8",
        )

        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            args.model,
            "--dtype",
            "bfloat16",
            "--trust-remote-code",
            "--tensor-parallel-size",
            str(args.tensor_parallel_size),
            "--max-model-len",
            str(args.max_model_len),
            "--gpu-memory-utilization",
            str(args.gpu_memory_utilization),
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--speculative-config",
            json.dumps(spec_cfg),
            *extra_vllm_args,
        ]
        if args.dry_run:
            print(
                json.dumps({"resolved_safetensors": resolved_sf, "speculative_config": spec_cfg, "cmd": cmd}, indent=2)
            )
            return

        cur_pp = env_str("PYTHONPATH", "")
        parts = [hook_dir, repo_root] + ([cur_pp] if cur_pp else [])
        with env_pinned("PYTHONPATH", ":".join(parts)):
            raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

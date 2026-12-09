"""Export a clean, `git apply`-ready upstream `vllm-project/vllm` pull-request patch adding native
`method="zero_kv_dual_state"` support to vLLM Model Runner V2 (`vllm/v1/worker/gpu/spec_decode/`) plus fixing
dynamic-batch speculative CUDA graph capture on hybrid Mamba-Attention trunks."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
from pathlib import Path


def _require_replaced(src: str, target: str, replacement: str, label: str) -> str:
    if target not in src:
        raise RuntimeError(f"Expected anchor {label!r} not found while building upstream vLLM patch.")
    return src.replace(target, replacement, 1)


def export_patch(output_dir: Path) -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "`vllm` must be importable (run inside `halo:vllm-0.32.0`) to export an exact upstream patch."
        )

    vllm_pkg = Path(next(iter(spec.submodule_search_locations))).resolve()
    proposer_src = Path(__file__).resolve().with_name("vllm_zero_kv_dual_state_proposer.py")

    work_repo = output_dir / "vllm_tree"
    if work_repo.exists():
        shutil.rmtree(work_repo)
    work_repo.mkdir(parents=True, exist_ok=True)

    rel_files = (
        "config/speculative.py",
        "v1/attention/backends/mamba_attn.py",
        "v1/worker/gpu/model_runner.py",
        "v1/worker/gpu/spec_decode/__init__.py",
    )
    for rel in rel_files:
        src_f = vllm_pkg / rel
        dst_f = work_repo / "vllm" / rel
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f)

    subprocess.run(["git", "init", "-q"], cwd=work_repo, check=True)
    subprocess.run(["git", "add", "."], cwd=work_repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=upstream", "-c", "user.email=upstream@local", "commit", "-q", "-m", "base"],
        cwd=work_repo,
        check=True,
    )

    # 1. Install native speculator module under vllm/v1/worker/gpu/spec_decode/zero_kv_dual_state.py
    dst_mod = work_repo / "vllm/v1/worker/gpu/spec_decode/zero_kv_dual_state.py"
    shutil.copy2(proposer_src, dst_mod)

    # 2. Patch vllm/v1/attention/backends/mamba_attn.py for dynamic batch-size speculative CUDA graph capture
    mamba_f = work_repo / "vllm/v1/attention/backends/mamba_attn.py"
    mamba_txt = mamba_f.read_text(encoding="utf-8")
    if "m.max_query_len == 1 + self.num_spec_tokens" in mamba_txt:
        mamba_txt = mamba_txt.replace(
            "m.max_query_len == 1 + self.num_spec_tokens",
            "m.max_query_len <= 1 + self.num_spec_tokens",
        )
        mamba_f.write_text(mamba_txt, encoding="utf-8")

    # 3. Patch vllm/config/speculative.py to accept method="zero_kv_dual_state" and safe __repr__ without draft_model_config
    spec_f = work_repo / "vllm/config/speculative.py"
    spec_txt = spec_f.read_text(encoding="utf-8")
    if '"ngram_gpu"' in spec_txt and '"zero_kv_dual_state"' not in spec_txt:
        spec_txt = _require_replaced(
            spec_txt,
            '"ngram_gpu"',
            '"ngram_gpu", "zero_kv_dual_state"',
            "SpeculativeMethod literal",
        )
    if "self.draft_model_config.model" in spec_txt:
        spec_txt = spec_txt.replace(
            "self.draft_model_config.model",
            "(self.draft_model_config.model if self.draft_model_config is not None else self.model)",
        )
    spec_f.write_text(spec_txt, encoding="utf-8")

    # 4. Wire init_speculator in vllm/v1/worker/gpu/spec_decode/__init__.py
    sd_init_f = work_repo / "vllm/v1/worker/gpu/spec_decode/__init__.py"
    sd_txt = sd_init_f.read_text(encoding="utf-8")
    if "zero_kv_dual_state" not in sd_txt:
        sd_txt += (
            "\n# Zero-KV Dual-State parallel block speculator registration\n"
            "from vllm.v1.worker.gpu.spec_decode.zero_kv_dual_state import install_vllm_zero_kv_dual_state_hooks as _install_zkv\n"
            "_install_zkv(safetensors_path='', enable_cudagraph=True)\n"
        )
        sd_init_f.write_text(sd_txt, encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=work_repo, check=True)
    diff_bytes = subprocess.check_output(["git", "diff", "--cached"], cwd=work_repo)
    patch_path = output_dir / "vllm_zero_kv_dual_state.patch"
    patch_path.write_bytes(diff_bytes)
    shutil.rmtree(work_repo)
    return patch_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patch_file = export_patch(out_dir)
    print(f"Exported upstream vLLM patch -> {patch_file} ({patch_file.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

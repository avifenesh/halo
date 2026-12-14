#!/usr/bin/env python3
"""Replay the two Halo 1.3.0 FSDP2 self-distillation stages for SpliceMem-v12-Gold."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIGS = ROOT / "competition" / "configs"
CHECKSUMS = json.loads((HERE / "data_checksums.json").read_text(encoding="utf-8"))


def _emit(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_training_files(data_dir: Path, local_dir: Path | None) -> dict[str, Path]:
    """Download or read both Stage 1 and Stage 2 training files and verify compressed and raw SHA-256 digests."""
    data_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    for hub_rel in (
        "train/train_v10_wonder_halo.jsonl.gz",
        "train/train_v11_hidden_align_halo.jsonl.gz",
    ):
        spec = CHECKSUMS["train"][hub_rel]
        gz_name = Path(hub_rel).name
        if local_dir is not None:
            cand_gz = local_dir / gz_name
            cand_sub = local_dir / hub_rel
            gz_src = cand_gz if cand_gz.is_file() else cand_sub
            if not gz_src.is_file():
                raise FileNotFoundError(f"Missing {gz_name} under {local_dir}")
        else:
            gz_src = Path(
                hf_hub_download(
                    CHECKSUMS["dataset_repo"],
                    repo_type="dataset",
                    revision=CHECKSUMS["dataset_revision"],
                    filename=hub_rel,
                    token=False,
                )
            )
        if sha256_file(gz_src) != spec["gz_sha256"]:
            raise ValueError(f"Compressed SHA-256 mismatch for {gz_src}")

        out_jsonl = data_dir / spec["raw_filename"]
        with gzip.open(gz_src, "rb") as fin, out_jsonl.open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        if sha256_file(out_jsonl) != spec["raw_sha256"]:
            raise ValueError(f"Decompressed SHA-256 mismatch for {out_jsonl}")
        rows = sum(1 for line in out_jsonl.open("r", encoding="utf-8") if line.strip())
        if rows != spec["rows"]:
            raise ValueError(f"Row count mismatch for {out_jsonl}: expected {spec['rows']}, got {rows}")
        resolved[spec["raw_filename"]] = out_jsonl
    return resolved


def render_stage_config(
    template_name: str,
    work_dir: Path,
    model_path: str,
    dataset_path: Path,
    output_dir: Path,
) -> Path:
    """Render a stage YAML config pointing to verified scratch inputs and outputs."""
    cfg = yaml.safe_load((CONFIGS / template_name).read_text(encoding="utf-8"))
    if cfg.get("model_revision") != CHECKSUMS["base_revision"]:
        raise ValueError(f"Unexpected base model revision in {template_name}")
    cfg["model_name_or_path"] = model_path
    cfg["dataset"] = str(dataset_path)
    cfg["output_dir"] = str(output_dir)
    cfg["report_to"] = "none"
    rendered = work_dir / template_name
    rendered.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return rendered


def main() -> None:
    """CLI entrypoint for two-stage SpliceMem Halo 1.3.0 training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-data", type=Path, help="Optional local folder containing the .jsonl.gz training files")
    parser.add_argument("--nproc-per-node", type=int, default=4, help="GPUs per node for torchrun (default: 4)")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify dataset SHA-256 digests and render configs on CPU",
    )
    args = parser.parse_args()

    base = Path(os.environ.get("SPLICEMEM_WORK_DIR", tempfile.gettempdir())).resolve()
    if base == ROOT or ROOT in base.parents:
        raise ValueError("Choose a SPLICEMEM_WORK_DIR outside the checkout")
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=base, prefix="splicemem-30b-"))
    _emit(f"Training workspace: {work}")

    datasets = prepare_training_files(work / "data", args.local_data.resolve() if args.local_data else None)
    if args.prepare_only:
        model_path = CHECKSUMS["base_model"]
    else:
        model_path = snapshot_download(
            CHECKSUMS["base_model"],
            revision=CHECKSUMS["base_revision"],
            token=False,
        )

    stage1_out = work / "runs" / "splicemem_v10_wonder_fsdp2"
    stage2_out = work / "runs" / "splicemem_v12_gold_fsdp2"
    cfg1 = render_stage_config(
        "splicemem_v10_wonder_fsdp2.yaml",
        work,
        model_path,
        datasets["train_v10_wonder_halo.jsonl"],
        stage1_out,
    )
    cfg2 = render_stage_config(
        "splicemem_v12_gold_fsdp2.yaml",
        work,
        model_path,
        datasets["train_v11_hidden_align_halo.jsonl"],
        stage2_out,
    )

    stages = [
        (
            "Stage 1 (v10-Wonder, 350 steps)",
            cfg1,
            {
                "HALO_SPLICEMEM": "1",
                "HALO_SPLICEMEM_PERM_AUG": "1",
                "HALO_SPLICEMEM_ADAPTER_REF_KL": "1",
            },
        ),
        (
            "Stage 2 (v12-Gold, 250 steps + L15/27/39/51 hidden alignment)",
            cfg2,
            {
                "HALO_SPLICEMEM": "1",
                "HALO_SPLICEMEM_PERM_AUG": "1",
                "HALO_SPLICEMEM_ADAPTER_REF_KL": "1",
                "HALO_SPLICEMEM_HIDDEN_ALIGN_COEF": "1.0",
                "HALO_SPLICEMEM_HIDDEN_ALIGN_LAYERS": "15,27,39,51",
                "HALO_SPLICEMEM_INIT_ADAPTER": str(stage1_out / "checkpoint-350"),
            },
        ),
    ]

    for label, cfg_path, stage_env in stages:
        cmd = [
            "torchrun",
            f"--nproc_per_node={args.nproc_per_node}",
            "scripts/training/distillation/self_distill.py",
            str(cfg_path),
        ]
        _emit(f"[{label}] {' '.join(cmd)}")
        if args.prepare_only:
            continue
        if "HALO_SPLICEMEM_INIT_ADAPTER" in stage_env and not Path(stage_env["HALO_SPLICEMEM_INIT_ADAPTER"]).is_dir():
            raise FileNotFoundError(stage_env["HALO_SPLICEMEM_INIT_ADAPTER"])
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT),
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            **stage_env,
        )
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)

    if args.prepare_only:
        _emit("Prepared and verified both Stage 1 and Stage 2 training datasets and configs.")
    else:
        _emit(f"Completed Stage 2 adapter: {stage2_out / 'checkpoint-250'}")


if __name__ == "__main__":
    main()

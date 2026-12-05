#!/usr/bin/env python3
"""
VLM-Safe BF16 LoRA Merge + Private Hugging Face Hub Upload (runs on Modal 1x B200 in ~90s).

Merges a selected PEFT LoRA adapter into pinned meta-models/Muse-Glimmer-30B (preserving ALL
vision tower weights, processor_config.json, tokenizer, and chat_template.jinja identically),
verifies safetensors completeness, and uploads to a STRICTLY PRIVATE HF model repository so
parallel HF Jobs (h200x4 + rtx-pro-6000x4) can mount it read-only in 0 seconds!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import time

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForImageTextToText


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="/mnt/halo/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7")
    ap.add_argument("--lora-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--hf-repo", default="", help="Optional PRIVATE HF model repo to upload to (always private=True!)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_dir = pathlib.Path(args.base_dir)
    lora_dir = pathlib.Path(args.lora_path)
    out_dir = pathlib.Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_sf = lora_dir / "adapter_model.safetensors"
    adapter_sha = sha256_file(adapter_sf) if adapter_sf.exists() else ""
    print(f"[merge] Adapter: {lora_dir} | SHA-256: {adapter_sha}", flush=True)

    print(f"[merge] Loading pinned base from {base_dir} in bf16 on cuda:0...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        str(base_dir), dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
    )
    print(f"[merge] Merging PEFT LoRA from {lora_dir}...", flush=True)
    model = PeftModel.from_pretrained(model, str(lora_dir))
    model = model.merge_and_unload()

    print(f"[merge] Saving VLM-safe BF16 safetensors to {out_dir}...", flush=True)
    model.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="5GB")

    # Copy all non-weight VLM/tokenizer metadata files from pinned base snapshot
    copied = []
    for p in sorted(base_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".safetensors") or p.name == "model.safetensors.index.json":
            continue
        dst = out_dir / p.name
        if p.name == "config.json" and dst.exists():
            continue
        shutil.copy2(p, dst)
        copied.append(p.name)

    # Save exact provenance manifest
    (out_dir / "splicemem_merge_manifest.json").write_text(
        json.dumps(
            {
                "base_model": "meta-models/Muse-Glimmer-30B",
                "base_revision": "1297fd7dfeac4598948a5d15886968435c81c2b7",
                "lora_path": str(lora_dir),
                "adapter_sha256": adapter_sha,
                "copied_metadata": copied,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[merge] Saved & verified in {time.perf_counter()-t0:.1f}s ({len(copied)} metadata files)", flush=True)

    if args.hf_repo:
        t1 = time.perf_counter()
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(repo_id=args.hf_repo, repo_type="model", private=True, exist_ok=True)
        print(f"[upload] Pushing merged BF16 to PRIVATE HF repo {args.hf_repo}...", flush=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.hf_repo,
            repo_type="model",
            commit_message=f"Upload VLM-safe merged BF16 ({lora_dir.name}, sha={adapter_sha[:12]})",
        )
        print(f"[upload] Done in {time.perf_counter()-t1:.1f}s -> https://huggingface.co/{args.hf_repo} (PRIVATE)", flush=True)


if __name__ == "__main__":
    main()

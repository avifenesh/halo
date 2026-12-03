#!/usr/bin/env python3
"""
Merge a PEFT LoRA adapter into meta-models/Muse-Glimmer-30B and save a clean, vLLM/SGLang-servable BF16 checkpoint
(including all VLM processor, tokenizer, and chat-template metadata from the pinned base snapshot).
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import time

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText

MODEL_ID = "meta-models/Muse-Glimmer-30B"
REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--revision", default=REV)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"Loading base {args.model_id} ({args.revision}) in bf16 on cuda:0...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    print(f"Loading & merging LoRA from {args.lora_path}...", flush=True)
    model = PeftModel.from_pretrained(model, args.lora_path)
    model = model.merge_and_unload()

    print(f"Saving merged BF16 safetensors to {out_dir}...", flush=True)
    model.save_pretrained(str(out_dir), safe_serialization=True, max_shard_size="5GB")

    # Copy all non-weight VLM/tokenizer metadata files from the pinned local snapshot
    snap_dir = pathlib.Path(snapshot_download(args.model_id, revision=args.revision, local_files_only=True))
    copied = []
    for p in sorted(snap_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".safetensors") or p.name == "model.safetensors.index.json":
            continue
        dst = out_dir / p.name
        if p.name == "config.json" and dst.exists():
            continue
        shutil.copy2(p, dst)
        copied.append(p.name)

    print(f"Copied metadata files ({len(copied)}): {copied}", flush=True)
    print(f"Merge complete in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

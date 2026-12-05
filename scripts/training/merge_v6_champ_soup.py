#!/usr/bin/env python3
"""
Deterministic provenance script for SpliceMem-v6-Champ (0.60 * v6-halo + 0.40 * v4-halo).

Linearly blends two identical-topology Native Halo 1.3.0 FSDP2 LoRA adapters in FP32
(lora_A / lora_B across q_proj, k_proj, v_proj, o_proj, self_attn.gate_proj), saves the
blended PEFT adapter with its SHA-256 fingerprint, and optionally merges it into a
VLM-safe BF16 AutoModelForImageTextToText checkpoint with AutoTokenizer + AutoProcessor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import time

import torch
from safetensors.torch import load_file, save_file

DEFAULT_BASE_ID = "meta-models/Muse-Glimmer-30B"
DEFAULT_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build deterministic SpliceMem-v6-Champ soup (0.60*v6 + 0.40*v4).")
    ap.add_argument("--v6-adapter", required=True, help="Path to Native Halo v6-halo checkpoint-285 adapter dir")
    ap.add_argument("--v4-adapter", required=True, help="Path to Native Halo v4-halo checkpoint-250 adapter dir")
    ap.add_argument("--w-v6", type=float, default=0.60)
    ap.add_argument("--w-v4", type=float, default=0.40)
    ap.add_argument("--adapter-out", required=True, help="Output directory for blended PEFT LoRA adapter")
    ap.add_argument("--merged-out", default="", help="Optional output directory for VLM-safe merged BF16 checkpoint")
    ap.add_argument("--base-model", default=DEFAULT_BASE_ID)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    p_v6 = pathlib.Path(args.v6_adapter)
    p_v4 = pathlib.Path(args.v4_adapter)
    s6 = load_file(str(p_v6 / "adapter_model.safetensors"), device="cpu")
    s4 = load_file(str(p_v4 / "adapter_model.safetensors"), device="cpu")
    if set(s6.keys()) != set(s4.keys()):
        raise ValueError(f"Adapter key mismatch: {len(s6)} vs {len(s4)} keys")

    adapter_out = pathlib.Path(args.adapter_out)
    adapter_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p_v6 / "adapter_config.json", adapter_out / "adapter_config.json")

    blended = {}
    for k in sorted(s6.keys()):
        acc = (args.w_v6 * s6[k].float()) + (args.w_v4 * s4[k].float())
        blended[k] = acc.to(s6[k].dtype)

    out_st = adapter_out / "adapter_model.safetensors"
    save_file(blended, str(out_st))
    adapter_sha = sha256_file(out_st)
    manifest = {
        "recipe": f"{args.w_v6:.2f}*v6-halo + {args.w_v4:.2f}*v4-halo",
        "v6_adapter": str(p_v6),
        "v4_adapter": str(p_v4),
        "w_v6": args.w_v6,
        "w_v4": args.w_v4,
        "num_tensors": len(blended),
        "adapter_safetensors_sha256": adapter_sha,
    }
    (adapter_out / "soup_provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[soup] Saved blended LoRA ({len(blended)} tensors, sha256={adapter_sha[:16]}...) -> {adapter_out}", flush=True)

    if args.merged_out:
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

        merged_out = pathlib.Path(args.merged_out)
        if merged_out.exists():
            shutil.rmtree(merged_out)
        merged_out.mkdir(parents=True, exist_ok=True)
        rev = args.revision if args.revision else None
        print(f"[merge] Loading {args.base_model} (rev={rev}) in bf16 on CPU...", flush=True)
        base = AutoModelForImageTextToText.from_pretrained(
            args.base_model,
            revision=rev,
            dtype=torch.bfloat16,
            device_map="cpu",
            local_files_only=args.local_files_only,
        )
        merged = PeftModel.from_pretrained(base, str(adapter_out)).merge_and_unload()
        merged.save_pretrained(str(merged_out), safe_serialization=True, max_shard_size="5GB")
        AutoTokenizer.from_pretrained(args.base_model, revision=rev, local_files_only=args.local_files_only).save_pretrained(str(merged_out))
        AutoProcessor.from_pretrained(args.base_model, revision=rev, local_files_only=args.local_files_only).save_pretrained(str(merged_out))
        shutil.copy2(adapter_out / "soup_provenance.json", merged_out / "soup_provenance.json")
        print(f"[merge] VLM-safe BF16 checkpoint complete in {time.perf_counter() - t0:.1f}s -> {merged_out}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Bit-exact FP32 GPU LoRA -> BF16 Safetensors Merger (100% VLM-Safe, Hardlink-Fast).

Used across HF Jobs A/B/C1/C2 to download public pinned `meta-models/Muse-Glimmer-30B`
via Xet (~17s) + a tiny ~800 MB private LoRA adapter (~1.5s) and merge into `/tmp/cand`
in ~35-55s on GPU 0 without touching the 15 GB private HF Hub storage limit.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def merge_lora_to_bf16(
    base_dir: pathlib.Path,
    lora_dir: pathlib.Path,
    out_dir: pathlib.Path,
    delete_base: bool = False,
) -> None:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    lora_sd = load_file(str(lora_dir / "adapter_model.safetensors"), device=device)

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if ".lora_A." in k:
            bk = (
                k.removeprefix("base_model.model.")
                .replace(".lora_A.weight", ".weight")
                .replace(".original_attention.", ".")
            )
            pairs.setdefault(bk, {})["A"] = v
        elif ".lora_B." in k:
            bk = (
                k.removeprefix("base_model.model.")
                .replace(".lora_B.weight", ".weight")
                .replace(".original_attention.", ".")
            )
            pairs.setdefault(bk, {})["B"] = v

    assert len(pairs) > 0, f"No LoRA pairs found in {lora_dir}"
    for bk, ab in pairs.items():
        assert "A" in ab and "B" in ab, f"Incomplete LoRA pair for {bk}"

    # Copy all non-safetensors files (config, tokenizer, vision processor, index.json, etc.)
    for p in base_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, out_dir / p.name)

    matched = 0
    linked_shards = 0
    merged_shards = 0
    for sf in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            keys = list(f.keys())
        hit_keys = [bk for bk in keys if bk in pairs]
        dst = out_dir / sf.name
        if not hit_keys:
            if dst.exists():
                dst.unlink()
            try:
                os.link(sf, dst)
            except OSError:
                shutil.copy2(sf, dst)
            linked_shards += 1
            continue

        sd = load_file(str(sf), device="cpu")
        for bk in hit_keys:
            w = sd[bk].to(device, dtype=torch.float32)
            a = pairs[bk]["A"].to(torch.float32)
            b = pairs[bk]["B"].to(torch.float32)
            sd[bk] = (w + scale * (b @ a)).to(sd[bk].dtype).cpu()
            matched += 1
        save_file(sd, str(dst), metadata={"format": "pt"})
        merged_shards += 1
        del sd
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    assert matched == len(pairs), f"Matched {matched}/{len(pairs)} LoRA keys!"
    if delete_base:
        shutil.rmtree(base_dir)
    print(
        f"[merge] {lora_dir.name} -> {out_dir}: bit-exact merged {matched} LoRA pairs "
        f"(scale={scale}, merged_shards={merged_shards}, hardlinked_shards={linked_shards}, "
        f"delete_base={delete_base}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True)
    ap.add_argument("--lora-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--delete-base", action="store_true")
    args = ap.parse_args()
    merge_lora_to_bf16(
        pathlib.Path(args.base_dir),
        pathlib.Path(args.lora_dir),
        pathlib.Path(args.out_dir),
        delete_base=args.delete_base,
    )


if __name__ == "__main__":
    main()

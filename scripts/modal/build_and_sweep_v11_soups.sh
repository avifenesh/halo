#!/usr/bin/env bash
# Build 4 Mode-Connected FP32 LoRA Soups (v11-HiddenAlign + v10-Wonder, identical r=64 basis),
# upload to private HF repo for parallel HF Jobs (DSH-60 + MF80 + Dev-9), and sweep Dev-80 on Modal B200:4!
set -euo pipefail

export HF_HOME=/mnt/halo/hf
export PYTHONPATH=/work:/work/scripts/eval

BASE="/mnt/halo/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
SOUP_ROOT="/mnt/halo/runs/splicemem_v11_soups"
OUT_DIR="/mnt/halo/evals/v11_soup_sweep"
mkdir -p "$SOUP_ROOT" "$OUT_DIR"

python3 -u - << 'PY'
import os, pathlib, shutil, time
import torch
from huggingface_hub import HfApi
from safetensors.torch import load_file, save_file

t0 = time.perf_counter()
v10 = pathlib.Path("/mnt/halo/runs/splicemem_v10_wonder_fsdp2")
v11 = pathlib.Path("/mnt/halo/runs/splicemem_v11_hidden_align_fsdp2")
out_root = pathlib.Path("/mnt/halo/runs/splicemem_v11_soups")

# Load base tensors once
sd_v10_200 = load_file(str(v10 / "checkpoint-200" / "adapter_model.safetensors"))
sd_v10_350 = load_file(str(v10 / "checkpoint-350" / "adapter_model.safetensors"))
sd_v11_250 = load_file(str(v11 / "checkpoint-250" / "adapter_model.safetensors"))
sd_v11_300 = load_file(str(v11 / "checkpoint-300" / "adapter_model.safetensors"))
assert set(sd_v10_200) == set(sd_v10_350) == set(sd_v11_250) == set(sd_v11_300), "Adapter key mismatch!"

recipes = {
    "soup_v11c250_50_v10c350_50": [(0.50, sd_v11_250), (0.50, sd_v10_350)],
    "soup_v11c250_65_v10c350_35": [(0.65, sd_v11_250), (0.35, sd_v10_350)],
    "soup_v11c300_50_v10c200_50": [(0.50, sd_v11_300), (0.50, sd_v10_200)],
    "soup_v11c250_40_v10c200_30_v10c350_30": [(0.40, sd_v11_250), (0.30, sd_v10_200), (0.30, sd_v10_350)],
}

meta_src = v11 / "checkpoint-300"
api = HfApi(token=os.environ["HF_TOKEN"])
repo = "Avifenesh/splicemem-v11-soups-private"
api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)

for name, terms in recipes.items():
    dst = out_root / name
    dst.mkdir(parents=True, exist_ok=True)
    for fn in ("adapter_config.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
        if (meta_src / fn).exists():
            shutil.copy2(meta_src / fn, dst / fn)
    merged = {}
    for k in sd_v11_300:
        acc = sum(w * sd[k].float() for w, sd in terms)
        merged[k] = acc.to(sd_v11_300[k].dtype)
    save_file(merged, str(dst / "adapter_model.safetensors"))
    print(f"[soup] Built {name} ({len(merged)} tensors); uploading to {repo}...", flush=True)
    api.upload_folder(folder_path=str(dst), path_in_repo=name, repo_id=repo, repo_type="model", allow_patterns=["*.safetensors", "*.json", "*.jinja"])

print(f"SOUPS_READY_AND_UPLOADED in {time.perf_counter()-t0:.1f}s", flush=True)
PY

export HF_HUB_OFFLINE=1

SOUPS=(
  "soup_v11c250_50_v10c350_50"
  "soup_v11c250_65_v10c350_35"
  "soup_v11c300_50_v10c200_50"
  "soup_v11c250_40_v10c200_30_v10c350_30"
)

PIDS=()
for g in 0 1 2 3; do
  name="${SOUPS[$g]}"
  (
    echo "[GPU $g] Running Dev-80 for ${name}..."
    CUDA_VISIBLE_DEVICES=$g python3 -u /work/scripts/eval/eval_splicemem_benchmark.py \
      --data /mnt/halo/data/dev_fast.jsonl \
      --model-path "$BASE" --revision "" --lora-path "${SOUP_ROOT}/${name}" \
      --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed 17 \
      --out "${OUT_DIR}/dev80_${name}.json" > "${OUT_DIR}/dev80_${name}.log" 2>&1
    echo "[GPU $g] DONE Dev-80 ${name}"
  ) &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done

python3 - << 'PY'
import json, pathlib
out_dir = pathlib.Path("/mnt/halo/evals/v11_soup_sweep")
print("\n=== MODE-CONNECTED SOUP SWEEP (Dev-80) ===")
print("Ref v6-Champ: Full=86.25% SplA=86.25% SplB=90.00% Perm=93.8% | v10 soup: Full=87.50% SplA=85.00% | v11 c250: Full=75.00% SplA=72.50%")
hdr = f"{'Soup':38s} | {'Full':>7s} | {'SplA':>7s} | {'SplB':>7s} | {'Gap':>6s} | {'Perm':>6s} | {'Ledg':>6s} | {'Temp':>6s} | {'Hot':>6s} | {'Mus':>6s} | {'8Blk':>6s}"
print(hdr)
print("-" * len(hdr))
for p in sorted(out_dir.glob("dev80_soup_*.json")):
    name = p.stem.replace("dev80_", "")
    s = json.loads(p.read_text())["summary"]
    bp = s["by_pillar"]
    b8 = s["by_num_blocks"]["8"]["splice_acc"]
    gap = s["splice_acc"] - s["full_acc"]
    print(
        f"{name:38s} | {s['full_acc']:6.2f}% | {s['splice_acc']:6.2f}% | {s['splice_rev_acc']:6.2f}% | "
        f"{gap:+6.2f} | {s['perm_agree_pct']:5.1f}% | "
        f"{bp['multi_hop_ledger_agg']['splice_acc']:5.1f}% | {bp['order_free_temporal_conflict']['splice_acc']:5.1f}% | "
        f"{bp['real_hotpot_multihop']['splice_acc']:5.1f}% | {bp['real_musique_multihop']['splice_acc']:5.1f}% | {b8:5.1f}%"
    )
PY

#!/usr/bin/env bash
# Wave 12 Fast 1-Batch Dev Sweep on Modal B200:4 (ckpt-150, ckpt-200, ckpt-250, soup_200_250).
# Runs Dev-MF80 (WITH --include-full!) + Dev-80 in parallel on 4 GPUs (~35 min total) while
# HF Jobs runs Dev-Splice-Hard-60 (ckpt-100..250 + soup_200_250) and Dev-9 (incl. VLM) in parallel!
set -euo pipefail

export HF_HOME=/mnt/halo/hf
export PYTHONPATH=/work:/work/scripts/eval

BASE="/mnt/halo/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
RUN_DIR="/mnt/halo/runs/splicemem_v12_gold_fsdp2"
OUT_DIR="/mnt/halo/evals/v12_dev_sweep"
mkdir -p "$OUT_DIR"

# Build same-run same-subspace trajectory soup (0.50*ckpt-200 + 0.50*ckpt-250) & upload ckpt-100..250 + soup to private HF repo!
python3 -u - << 'PY'
import os, pathlib, shutil, time
import torch
from huggingface_hub import HfApi
from safetensors.torch import load_file, save_file

t0 = time.perf_counter()
run_dir = pathlib.Path("/mnt/halo/runs/splicemem_v12_gold_fsdp2")
a, b = run_dir / "checkpoint-200", run_dir / "checkpoint-250"
out = run_dir / "soup_200_250"
out.mkdir(parents=True, exist_ok=True)
for fn in ("adapter_config.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
    if (b / fn).exists():
        shutil.copy2(b / fn, out / fn)
wa = load_file(str(a / "adapter_model.safetensors"))
wb = load_file(str(b / "adapter_model.safetensors"))
ws = {k: (0.5 * wa[k].float() + 0.5 * wb[k].float()).to(wb[k].dtype) for k in wa}
save_file(ws, str(out / "adapter_model.safetensors"))
print(f"Built same-subspace trajectory soup: {out}", flush=True)

api = HfApi(token=os.environ["HF_TOKEN"])
repo = "Avifenesh/splicemem-v12-gold-loras-private"
api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
for ck in ("checkpoint-150", "checkpoint-200", "checkpoint-250", "soup_200_250"):
    p = run_dir / ck
    print(f"Uploading {ck} -> {repo}...", flush=True)
    api.upload_folder(folder_path=str(p), path_in_repo=ck, repo_id=repo, repo_type="model", allow_patterns=["*.safetensors", "*.json", "*.jinja"])
print(f"V12_LORAS_UPLOADED in {time.perf_counter()-t0:.1f}s", flush=True)
PY

export HF_HUB_OFFLINE=1

run_one() {
  local gpu="$1"
  local ckpt_dir="$2"
  local name
  name="$(basename "$ckpt_dir")"
  echo "[GPU ${gpu}] START ${name} (MF80 Full-vs-Splice + Dev-80)..."
  CUDA_VISIBLE_DEVICES="${gpu}" python3 -u /work/scripts/eval/eval_dev_multiformat.py \
    --data /mnt/halo/data/dev_multiformat_80.jsonl \
    --model-path "$BASE" --lora-path "$ckpt_dir" --max-new-tokens 192 --include-full \
    --out "${OUT_DIR}/devmf80_${name}.json" > "${OUT_DIR}/devmf80_${name}.log" 2>&1
  echo "[GPU ${gpu}] DONE MF80 ${name}; starting Dev-80..."
  CUDA_VISIBLE_DEVICES="${gpu}" python3 -u /work/scripts/eval/eval_splicemem_benchmark.py \
    --data /mnt/halo/data/dev_fast.jsonl \
    --model-path "$BASE" --revision "" --lora-path "$ckpt_dir" \
    --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed 17 \
    --out "${OUT_DIR}/dev80_${name}.json" > "${OUT_DIR}/dev80_${name}.log" 2>&1
  echo "[GPU ${gpu}] DONE ALL ${name}"
}

run_one 0 "${RUN_DIR}/checkpoint-150" & p0=$!
run_one 1 "${RUN_DIR}/checkpoint-200" & p1=$!
run_one 2 "${RUN_DIR}/checkpoint-250" & p2=$!
run_one 3 "${RUN_DIR}/soup_200_250" & p3=$!
wait "$p0" "$p1" "$p2" "$p3"

python3 - << 'PY'
import json, pathlib
out_dir = pathlib.Path("/mnt/halo/evals/v12_dev_sweep")
order = ["checkpoint-150", "checkpoint-200", "checkpoint-250", "soup_200_250"]
print("\n=== WAVE 12 (v12-GOLD) DEV SWEEP — FULL VS SPLICE PARITY CHECK ===")
print("Ref v11 c250: D80 75.0/72.5% (Ledg 62.5% Temp 75%) | MF80 Full 82.14% SplA 84.78% | v10 c350: D80 85.0/81.25% | MF80 85.95/79.60%")
hdr = (
    f"{'Checkpoint':15s} | {'D80 Full':>8s} | {'D80 SplA':>8s} | {'D80 SplB':>8s} | {'Gap':>6s} | {'Perm':>6s} | "
    f"{'Ledg':>6s} | {'Temp':>6s} | {'8Blk':>6s} | {'MF Full':>8s} | {'MF SplA':>8s} | {'MFGap':>6s} | {'Cap%':>5s}"
)
print(hdr)
print("-" * len(hdr))
for name in order:
    s80 = json.loads((out_dir / f"dev80_{name}.json").read_text())["summary"]
    smf = json.loads((out_dir / f"devmf80_{name}.json").read_text())["summary"]
    bp = s80["by_pillar"]
    b8 = s80["by_num_blocks"]["8"]["splice_acc"]
    d80_gap = s80["splice_acc"] - s80["full_acc"]
    mf_gap = smf["splice_f1_a"] - smf["full_f1"]
    print(
        f"{name:15s} | {s80['full_acc']:7.2f}% | {s80['splice_acc']:7.2f}% | {s80['splice_rev_acc']:7.2f}% | "
        f"{d80_gap:+6.2f} | {s80['perm_agree_pct']:5.1f}% | "
        f"{bp['multi_hop_ledger_agg']['splice_acc']:5.1f}% | {bp['order_free_temporal_conflict']['splice_acc']:5.1f}% | {b8:5.1f}% | "
        f"{smf['full_f1']:7.2f}% | {smf['splice_f1_a']:7.2f}% | {mf_gap:+6.2f} | {smf['hit_cap_pct_a']:4.1f}%"
    )
PY

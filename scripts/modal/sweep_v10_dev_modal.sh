#!/usr/bin/env bash
# Wave 10 Dense Intermediate Dev-Checkpoint Sweep on Modal B200:4 (ZERO test peeking!).
# Evaluates ckpt-50, 100, 150, 200, 250, 300, 350 + soup_200_350 across:
#   1. Dev-80 (dev_fast.jsonl — 5-pillar SpliceMem + OOD 8-block)
#   2. Dev-MultiFormat-80 (dev_multiformat_80.jsonl — Passage 1: plain concise QA, 192-tok cap)
set -euo pipefail

export HF_HOME=/mnt/halo/hf
export HF_HUB_OFFLINE=1
export PYTHONPATH=/work:/work/scripts/eval

BASE="/mnt/halo/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
RUN_DIR="/mnt/halo/runs/splicemem_v10_wonder_fsdp2"
OUT_DIR="/mnt/halo/evals/v10_dev_sweep"
mkdir -p "$OUT_DIR"

# Build 50/50 trajectory soup (ckpt-200 + ckpt-350) in FP32 to fill slot #8 at zero extra wall time
python3 - << 'PY'
import pathlib, shutil
from safetensors.torch import load_file, save_file
import torch

run_dir = pathlib.Path("/mnt/halo/runs/splicemem_v10_wonder_fsdp2")
a = run_dir / "checkpoint-200"
b = run_dir / "checkpoint-350"
out = run_dir / "soup_200_350"
out.mkdir(parents=True, exist_ok=True)
for fn in ("adapter_config.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"):
    if (b / fn).exists():
        shutil.copy2(b / fn, out / fn)
wa = load_file(str(a / "adapter_model.safetensors"))
wb = load_file(str(b / "adapter_model.safetensors"))
assert set(wa.keys()) == set(wb.keys()), "Adapter key mismatch!"
ws = {k: (0.5 * wa[k].float() + 0.5 * wb[k].float()).to(wb[k].dtype) for k in wa}
save_file(ws, str(out / "adapter_model.safetensors"))
print(f"Built trajectory soup: {out} ({len(ws)} tensors)", flush=True)
PY

run_one() {
  local gpu="$1"
  local ckpt_dir="$2"
  local inc_full="$3"
  local name
  name="$(basename "$ckpt_dir")"
  echo "[GPU ${gpu}] START ${name} (include_full=${inc_full})..."
  CUDA_VISIBLE_DEVICES="${gpu}" python3 -u /work/scripts/eval/eval_splicemem_benchmark.py \
    --data /mnt/halo/data/dev_fast.jsonl \
    --model-path "$BASE" --revision "" --lora-path "$ckpt_dir" \
    --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed 17 \
    --out "${OUT_DIR}/dev80_${name}.json" > "${OUT_DIR}/dev80_${name}.log" 2>&1

  local extra_flag=""
  if [[ "$inc_full" == "1" ]]; then
    extra_flag="--include-full"
  fi
  CUDA_VISIBLE_DEVICES="${gpu}" python3 -u /work/scripts/eval/eval_dev_multiformat.py \
    --data /mnt/halo/data/dev_multiformat_80.jsonl \
    --model-path "$BASE" --lora-path "$ckpt_dir" --max-new-tokens 192 ${extra_flag} \
    --out "${OUT_DIR}/devmf80_${name}.json" > "${OUT_DIR}/devmf80_${name}.log" 2>&1
  echo "[GPU ${gpu}] DONE ${name}"
}

echo "=== Batch 1/2 (ckpt-50, ckpt-100, ckpt-150, ckpt-200) ==="
run_one 0 "${RUN_DIR}/checkpoint-50" 0 & p0=$!
run_one 1 "${RUN_DIR}/checkpoint-100" 0 & p1=$!
run_one 2 "${RUN_DIR}/checkpoint-150" 0 & p2=$!
run_one 3 "${RUN_DIR}/checkpoint-200" 0 & p3=$!
wait "$p0" "$p1" "$p2" "$p3"

echo "=== Batch 2/2 (ckpt-250, ckpt-300, ckpt-350, soup_200_350 — with --include-full on MF80) ==="
run_one 0 "${RUN_DIR}/checkpoint-250" 1 & p0=$!
run_one 1 "${RUN_DIR}/checkpoint-300" 1 & p1=$!
run_one 2 "${RUN_DIR}/checkpoint-350" 1 & p2=$!
run_one 3 "${RUN_DIR}/soup_200_350" 1 & p3=$!
wait "$p0" "$p1" "$p2" "$p3"

python3 - << 'PY'
import json, pathlib
out_dir = pathlib.Path("/mnt/halo/evals/v10_dev_sweep")
order = [
    "checkpoint-50", "checkpoint-100", "checkpoint-150", "checkpoint-200",
    "checkpoint-250", "checkpoint-300", "checkpoint-350", "soup_200_350",
]
print("\n=== WAVE 10 DENSE DEV-CHECKPOINT SWEEP (ZERO TEST PEEKING) ===")
print("References: Base MF80 Full=59.94% F1 (Cap 35.0%) / Base MF80 Splice=16.23% (Cap 77.5%) | v6-Champ Dev80 Full=86.25% SplA=86.25% SplB=90.00% Perm=93.8%")
hdr = (
    f"{'Checkpoint':15s} | {'D80 Full':>8s} | {'D80 SplA':>8s} | {'D80 SplB':>8s} | {'Perm':>6s} | "
    f"{'8BlkA':>6s} | {'MusA':>6s} | {'MF80 F1A':>8s} | {'MF80 F1B':>8s} | {'MF80 Full':>9s} | {'MF Cap%':>7s} | {'MF Tok':>6s}"
)
print(hdr)
print("-" * len(hdr))
for name in order:
    p80 = out_dir / f"dev80_{name}.json"
    pmf = out_dir / f"devmf80_{name}.json"
    if not p80.exists():
        continue
    s80 = json.loads(p80.read_text())["summary"]
    smf = json.loads(pmf.read_text())["summary"] if pmf.exists() else {}
    b8 = s80.get("by_num_blocks", {}).get("8", {}).get("splice_acc", 0.0)
    mus = s80.get("by_pillar", {}).get("real_musique_multihop", {}).get("splice_acc", 0.0)
    mf_full = f"{smf['full_f1']:8.2f}%" if "full_f1" in smf else "      n/a"
    print(
        f"{name:15s} | {s80['full_acc']:7.2f}% | {s80['splice_acc']:7.2f}% | {s80['splice_rev_acc']:7.2f}% | "
        f"{s80['perm_agree_pct']:5.1f}% | {b8:5.1f}% | {mus:5.1f}% | "
        f"{smf.get('splice_f1_a', 0):7.2f}% | {smf.get('splice_f1_b', 0):7.2f}% | {mf_full} | "
        f"{smf.get('hit_cap_pct_a', 0):6.1f}% | {smf.get('avg_tok_a', 0):6.1f}"
    )
PY

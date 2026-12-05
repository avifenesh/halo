#!/usr/bin/env bash
# Wave 10 Dense Intermediate Dev-Checkpoint Sweep (ZERO test peeking!).
# Evaluates intermediate Native Halo 1.3.0 FSDP2 checkpoints across:
#   1. Dev-80 (dev_fast.jsonl — 5-pillar SpliceMem + OOD 8-block)
#   2. Dev-MultiFormat-80 (dev_multiformat_80.jsonl — Passage 1: plain concise QA, 192-tok cap)
# Runs 4 checkpoints in parallel across 4 GPUs on wrx.

set -euo pipefail
export HF_HOME=/mnt/Data/hf
export PYTHONPATH=/work:/work/scripts/eval

BASE="/mnt/Data/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
RUN_DIR="${1:-/mnt/Data/runs/splicemem_v10_wonder_fsdp2}"
OUT_DIR="/mnt/Data/evals/v10_dev_sweep"
mkdir -p "$OUT_DIR"

# Discover all saved checkpoints cleanly
CKPTS=($(ls -d "${RUN_DIR}"/checkpoint-* 2>/dev/null | sort -V))
if [[ ${#CKPTS[@]} -eq 0 ]]; then
  echo "No checkpoints found in ${RUN_DIR}" >&2
  exit 1
fi
echo "Found ${#CKPTS[@]} checkpoints: ${CKPTS[*]}"

# Run batches of 4 checkpoints across GPUs 0..3
idx=0
while [[ $idx -lt ${#CKPTS[@]} ]]; do
  PIDS=()
  BATCH_NAMES=()
  for g in 0 1 2 3; do
    if [[ $((idx + g)) -ge ${#CKPTS[@]} ]]; then
      break
    fi
    C="${CKPTS[$((idx + g))]}"
    NAME="$(basename "$C")"
    BATCH_NAMES+=("$NAME")
    (
      echo "[GPU $g] Evaluating ${NAME} on Dev-80 + Dev-MultiFormat-80..."
      CUDA_VISIBLE_DEVICES=$g python3 -u /work/scripts/eval/eval_splicemem_benchmark.py \
        --data /mnt/Data/splicemem_data/dev_fast.jsonl \
        --model-path "$BASE" --revision "" --lora-path "$C" \
        --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed 17 \
        --out "${OUT_DIR}/dev80_${NAME}.json" > "${OUT_DIR}/dev80_${NAME}.log" 2>&1
      CUDA_VISIBLE_DEVICES=$g python3 -u /work/scripts/eval/eval_dev_multiformat.py \
        --data /mnt/Data/splicemem_data/dev_multiformat_80.jsonl \
        --model-path "$BASE" --lora-path "$C" --max-new-tokens 192 \
        --out "${OUT_DIR}/devmf80_${NAME}.json" > "${OUT_DIR}/devmf80_${NAME}.log" 2>&1
      echo "[GPU $g] DONE ${NAME}"
    ) &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  idx=$((idx + 4))
done

python3 - << 'PY'
import json, pathlib
out_dir = pathlib.Path("/mnt/Data/evals/v10_dev_sweep")
print("\n=== WAVE 10 DENSE DEV-CHECKPOINT SWEEP (ZERO TEST PEEKING) ===")
print(f"{'Checkpoint':16s} | {'Dev80 Full':>10s} | {'Dev80 SplA':>10s} | {'Dev80 SplB':>10s} | {'Gap':>7s} | {'Perm':>6s} | {'MF80 F1':>8s} | {'MF80 EM':>8s} | {'MF80 Cap%':>9s} | {'MF80 Tok':>8s}")
print("-" * 116)
for p80 in sorted(out_dir.glob("dev80_checkpoint-*.json"), key=lambda p: int(p.stem.split("-")[-1])):
    name = p80.stem.replace("dev80_", "")
    s80 = json.loads(p80.read_text())["summary"]
    pmf = out_dir / f"devmf80_{name}.json"
    smf = json.loads(pmf.read_text())["summary"] if pmf.exists() else {}
    print(
        f"{name:16s} | {s80['full_acc']:9.2f}% | {s80['splice_acc']:9.2f}% | {s80['splice_rev_acc']:9.2f}% | "
        f"{s80['gap_pp']:+6.2f} | {s80['perm_agree_pct']:5.1f}% | "
        f"{smf.get('splice_f1_a', 0):7.2f}% | {smf.get('splice_em_a', 0):7.2f}% | "
        f"{smf.get('hit_cap_pct_a', 0):8.1f}% | {smf.get('avg_tok_a', 0):8.1f}"
    )
PY

#!/usr/bin/env bash
# Wave 11 Fast 1-Batch Dev Sweep on Modal B200:4 (ckpt-150, 200, 250, 300 in parallel on 4 GPUs!).
# Runs Dev-MultiFormat-80 (WITH --include-full!) + Dev-80 in ~25 min wall time while HF Jobs
# runs Dev-Splice-Hard-60 (ckpt-50..300) and Dev-9 (ckpt-150..300) in parallel!
set -euo pipefail

export HF_HOME=/mnt/halo/hf
export HF_HUB_OFFLINE=1
export PYTHONPATH=/work:/work/scripts/eval

BASE="/mnt/halo/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
RUN_DIR="/mnt/halo/runs/splicemem_v11_hidden_align_fsdp2"
OUT_DIR="/mnt/halo/evals/v11_dev_sweep"
mkdir -p "$OUT_DIR"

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
run_one 3 "${RUN_DIR}/checkpoint-300" & p3=$!
wait "$p0" "$p1" "$p2" "$p3"

python3 - << 'PY'
import json, pathlib
out_dir = pathlib.Path("/mnt/halo/evals/v11_dev_sweep")
order = ["checkpoint-150", "checkpoint-200", "checkpoint-250", "checkpoint-300"]
print("\n=== WAVE 11 (HIDDEN-ALIGN) DEV SWEEP — FULL VS SPLICE PARITY CHECK ===")
print("Ref v10 ckpt-350: D80 Full=85.00% SplA=81.25% SplB=82.50% Perm=97.5% | MF80 Full=85.95% SplA=79.60% SplB=80.27%")
hdr = (
    f"{'Checkpoint':15s} | {'D80 Full':>8s} | {'D80 SplA':>8s} | {'D80 SplB':>8s} | {'D80 Gap':>7s} | {'Perm':>6s} | "
    f"{'8BlkA':>6s} | {'MusA':>6s} | {'MF Full':>8s} | {'MF SplA':>8s} | {'MF SplB':>8s} | {'MF Gap':>7s} | {'Cap%':>5s}"
)
print(hdr)
print("-" * len(hdr))
for name in order:
    s80 = json.loads((out_dir / f"dev80_{name}.json").read_text())["summary"]
    smf = json.loads((out_dir / f"devmf80_{name}.json").read_text())["summary"]
    b8 = s80["by_num_blocks"]["8"]["splice_acc"]
    mus = s80["by_pillar"]["real_musique_multihop"]["splice_acc"]
    mf_gap = smf["full_f1"] - smf["splice_f1_a"]
    print(
        f"{name:15s} | {s80['full_acc']:7.2f}% | {s80['splice_acc']:7.2f}% | {s80['splice_rev_acc']:7.2f}% | "
        f"{s80['gap_pp']:+6.2f} | {s80['perm_agree_pct']:5.1f}% | {b8:5.1f}% | {mus:5.1f}% | "
        f"{smf['full_f1']:7.2f}% | {smf['splice_f1_a']:7.2f}% | {smf['splice_f1_b']:7.2f}% | "
        f"{mf_gap:+6.2f} | {smf['hit_cap_pct_a']:4.1f}%"
    )
PY

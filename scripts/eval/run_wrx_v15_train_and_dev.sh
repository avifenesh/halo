#!/usr/bin/env bash
# WRX Wave 15 (`SpliceMem-v15-Gold`, 4x RTX PRO 6000 Blackwell 96GB, halo:blackwell-1.3.0, $0/hr):
#   1. Blackwell SM120 CPU + CUDA Unit Tests (`test_env_var_catalogue.py` + `test_splicemem_halo.py`, mode=0/1/2!)
#   2. Mandatory 5-Step Pre-Flight Efficiency & VRAM Gate at `max_length: 16384` (Rule #6)
#   3. Full Native Halo 1.3.0 FSDP2 Training (warm-started from UNCONTAMINATED v12-Gold ckpt-250,
#      anchored to pinned Base via Ref-KL=0.75, Mixed-Tier Residual-L2 prob=0.35, Hidden-Align L15,27,39,51)
#   4. 4-GPU Parallel Zero-Leak Dev Checkpoint Sweep (`Dev-80`, `Dev-MF80`, `Dev-Splice-Hard-60`, `Dev-Omni-60`)
# Strictly isolated inside /mnt/Data/halo_v14/ & /mnt/Data/halo_v15/ (never touches any other workspace!).
set -euo pipefail

REPO_DIR="${1:-/mnt/Data/halo_v14/repo}"
V14_DIR="${2:-/mnt/Data/halo_v14}"
V15_DIR="${3:-/mnt/Data/halo_v15}"
MODE="${4:-full}" # "preflight" | "train" | "dev" | "train_and_dev" | "full"

export HF_HOME=/mnt/Data/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="${V14_DIR}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${V14_DIR}/cache/inductor"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export NCCL_DEBUG=WARN

mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "${V15_DIR}/runs" "${V15_DIR}/out/v15_dev_sweep" "${V15_DIR}/logs"

BASE_DIR="/mnt/Data/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
INIT_ADAPTER="${V14_DIR}/init_adapter/v12_gold_c250"
CFG="${REPO_DIR}/competition/configs/splicemem_v15_gold_fsdp2.yaml"
RUN_DIR="${V15_DIR}/runs/splicemem_v15_gold_fsdp2"

cd "$REPO_DIR"

if [[ "$MODE" == "preflight" || "$MODE" == "full" ]]; then
  echo "=== [1/4] Blackwell SM120 CPU + CUDA Unit Tests (mode=0/1/2 Residual-L2 FlexAttention) ==="
  python -m pytest -v tests/cpu/conventions/test_env_var_catalogue.py tests/test_splicemem_halo.py
fi

export HALO_SPLICEMEM=1
export HALO_SPLICEMEM_PERM_AUG=1
export HALO_SPLICEMEM_ADAPTER_REF_KL=1
export HALO_SPLICEMEM_HIDDEN_ALIGN_COEF=1.0
export HALO_SPLICEMEM_HIDDEN_ALIGN_LAYERS="15,27,39,51"
export HALO_SPLICEMEM_RESIDUAL_L2_PROB=0.35
export HALO_SPLICEMEM_INIT_ADAPTER="$INIT_ADAPTER"

if [[ "$MODE" == "preflight" || "$MODE" == "full" ]]; then
  echo "=== [2/4] Mandatory 5-Step Pre-Flight Efficiency & VRAM Gate (max_length=16384) ==="
  rm -rf /tmp/v15_preflight
  torchrun --nproc_per_node=4 --master_port=29624 \
    scripts/training/distillation/self_distill.py \
    "$CFG" \
    --max_steps=5 \
    --save_strategy=no \
    --output_dir=/tmp/v15_preflight \
    2>&1 | tee "${V15_DIR}/logs/v15_preflight.log"

  python3 - "${V15_DIR}/logs/v15_preflight.log" << 'PY'
import re, sys, pathlib
txt = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore")
losses = re.findall(r"'loss':\s*['\"]?([0-9eE.+\-naninf]+)['\"]?", txt)
print("[v15-preflight] Observed losses:", losses)
assert len(losses) >= 3, f"Expected >=3 logged steps, got {len(losses)}"
for lv in losses:
    f = float(lv)
    assert f == f and f < 100.0, f"Non-finite or exploded loss: {lv}"
print("[v15-preflight] PASS: all losses finite & clean at max_length=16384!")
PY
  rm -rf /tmp/v15_preflight
fi

if [[ "$MODE" == "train" || "$MODE" == "train_and_dev" || "$MODE" == "full" ]]; then
  echo "=== [3/4] Full Native Halo 1.3.0 FSDP2 Training: SpliceMem-v15-Gold ==="
  torchrun --nproc_per_node=4 --master_port=29625 \
    scripts/training/distillation/self_distill.py \
    "$CFG" \
    2>&1 | tee "${V15_DIR}/logs/v15_train.log"
  echo "=== FULL WAVE 15 TRAINING COMPLETE! ==="
  ls -ld "${RUN_DIR}"/checkpoint-*
fi

if [[ "$MODE" == "dev" || "$MODE" == "train_and_dev" || "$MODE" == "full" ]]; then
  echo "=== [4/4] Zero-Leak 4-GPU Parallel Dev Checkpoint Selection (ZERO test peeking!) ==="
  OUT_DEV="${V15_DIR}/out/v15_dev_sweep"
  DEV_DATA="${V14_DIR}/data/dev"
  CKPTS=()
  for C in $(ls -d "${RUN_DIR}"/checkpoint-* 2>/dev/null | sort -V); do
    step=$(basename "$C" | awk -F- '{print $NF}')
    if [[ "$step" -ge 150 ]]; then
      CKPTS+=("$C")
    fi
  done
  if [[ ${#CKPTS[@]} -eq 0 ]]; then
    CKPTS=($(ls -d "${RUN_DIR}"/checkpoint-* 2>/dev/null | sort -V))
  fi
  echo "Evaluating ${#CKPTS[@]} checkpoints: ${CKPTS[*]}"

  idx=0
  while [[ $idx -lt ${#CKPTS[@]} ]]; do
    PIDS=()
    for g in 0 1 2 3; do
      if [[ $((idx + g)) -ge ${#CKPTS[@]} ]]; then break; fi
      C="${CKPTS[$((idx + g))]}"
      NAME="$(basename "$C")"
      (
        echo "[GPU $g] Dev sweep for ${NAME}..."
        if [[ -f "${DEV_DATA}/dev_fast.jsonl" ]]; then
          CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_splicemem_benchmark.py" \
            --data "${DEV_DATA}/dev_fast.jsonl" \
            --model-path "$BASE_DIR" --revision "" --lora-path "$C" \
            --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed 17 \
            --out "${OUT_DEV}/dev80_${NAME}.json" > "${OUT_DEV}/dev80_${NAME}.log" 2>&1
        fi
        if [[ -f "${DEV_DATA}/dev_multiformat_80.jsonl" ]]; then
          CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_dev_multiformat.py" \
            --data "${DEV_DATA}/dev_multiformat_80.jsonl" \
            --model-path "$BASE_DIR" --lora-path "$C" --max-new-tokens 192 \
            --out "${OUT_DEV}/devmf80_${NAME}.json" > "${OUT_DEV}/devmf80_${NAME}.log" 2>&1
        fi
        if [[ -f "${DEV_DATA}/dev_splice_hard_60.jsonl" ]]; then
          CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_splicemem_benchmark.py" \
            --data "${DEV_DATA}/dev_splice_hard_60.jsonl" \
            --model-path "$BASE_DIR" --revision "" --lora-path "$C" \
            --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed 17 \
            --out "${OUT_DEV}/devhard60_${NAME}.json" > "${OUT_DEV}/devhard60_${NAME}.log" 2>&1
        fi
        OMNI_JSONL="${DEV_DATA}/dev_omni_60.jsonl"
        [[ -f "$OMNI_JSONL" ]] || OMNI_JSONL="${REPO_DIR}/artifacts/splicemem/dev_omni_60.jsonl"
        if [[ -f "$OMNI_JSONL" ]]; then
          CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_dev_omni_60.py" \
            --data "$OMNI_JSONL" \
            --model-path "$BASE_DIR" --adapter-path "$C" \
            --out-json "${OUT_DEV}/devomni60_${NAME}.json" > "${OUT_DEV}/devomni60_${NAME}.log" 2>&1
        fi
        echo "[GPU $g] DONE ${NAME}"
      ) &
      PIDS+=($!)
    done
    for p in "${PIDS[@]}"; do wait "$p"; done
    idx=$((idx + 4))
  done

  python3 - "${OUT_DEV}" <<'PY'
import json, pathlib, sys
out_dir = pathlib.Path(sys.argv[1])
print("\n=== WAVE 15 ZERO-LEAK DEV CHECKPOINT SWEEP ===")
print(f"{'Ckpt':14s} | {'D80 Full':>8s} | {'D80 Spl':>8s} | {'D80 Gap':>7s} | {'MF80 F1':>8s} | {'MF80 Gap':>8s} | {'Hard60':>8s} | {'Omni60':>8s}")
print("-" * 92)
for p80 in sorted(out_dir.glob("dev80_checkpoint-*.json"), key=lambda p: int(p.stem.split("-")[-1])):
    name = p80.stem.replace("dev80_", "")
    s80 = json.loads(p80.read_text())["summary"]
    pmf = out_dir / f"devmf80_{name}.json"
    smf = json.loads(pmf.read_text())["summary"] if pmf.exists() else {}
    ph = out_dir / f"devhard60_{name}.json"
    sh = json.loads(ph.read_text())["summary"] if ph.exists() else {}
    po = out_dir / f"devomni60_{name}.json"
    so = json.loads(po.read_text()) if po.exists() else {}
    mf_gap = smf.get("splice_f1_a", 0) - smf.get("full_f1", 0)
    omni_acc = so.get("summary", so).get("splice_acc", so.get("overall_splice_acc", 0))
    print(
        f"{name:14s} | {s80['full_acc']:7.2f}% | {s80['splice_acc']:7.2f}% | {s80['gap_pp']:+6.2f} | "
        f"{smf.get('splice_f1_a', 0):7.2f}% | {mf_gap:+7.2f} | "
        f"{sh.get('splice_acc', 0):7.2f}% | {omni_acc:7.2f}%"
    )
PY
fi

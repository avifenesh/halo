#!/usr/bin/env bash
# Paired tokenless evaluation for SpliceMem (ft-meta) on Halo 1.3.0.
#
# By default, downloads the SHA-256-verified 250-item held-out SpliceMem benchmark (ho250),
# pinned base meta-models/Muse-Glimmer-30B, and pinned Avifenesh/Muse-Glimmer-30B-SpliceMem
# with implicit Hugging Face tokens disabled, evaluates both models, prints paired statistics,
# and writes JSON outputs under /tmp outside the repository tree.
set -euo pipefail

SEED="${SEED:-17}"
SUITE="${SUITE:-ho250}"
SINGLE_MODEL="${MODEL:-${SPLICEMEM_MODEL_PATH:-}}"
SINGLE_REV="${REVISION:-}"
DATA_OVERRIDE=""
NUM_SHARDS=""
LIMIT=0
SPLICE_ONLY=""
DRY_RUN=0
OUT_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --suite) SUITE="$2"; shift 2 ;;
    --model|--model-path|--model_name_or_path) SINGLE_MODEL="$2"; shift 2 ;;
    --revision) SINGLE_REV="$2"; shift 2 ;;
    --data) DATA_OVERRIDE="$2"; shift 2 ;;
    --num-shards) NUM_SHARDS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --splice-only) SPLICE_ONLY="--splice-only"; shift ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: bash artifacts/splicemem/eval_submission.sh [--seed 17|42|137] [--suite ho250|lb1_2wikimqa|lb1_hotpotqa|lb1_multifieldqa_en] [--model <repo_or_dir>] [--splice-only] [--limit N] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/scripts/eval${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false

BASE_MODEL="meta-models/Muse-Glimmer-30B"
BASE_REV="1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER_REPO="Avifenesh/Muse-Glimmer-30B-SpliceMem"
ADAPTER_REV="b49bff3e54b3a9d676fec4a32c3653fe003959a0"
ADAPTER_SHA256="707ed220233ca2579e40c74e3d755fd739127461ba83de0708ee8561f7e41511"
DATA_REPO="Avifenesh/splicemem-muse-glimmer-data"
DATA_REV="5eac84fe109a649fcf798d1ee0b713ef4a8f1324"

case "$SUITE" in
  ho250)
    DATA_FILE="eval/heldout_250.jsonl"
    DATA_SHA256="997f96643a5917e6d05861f7c3163161d793393e5ea7fa8f9d4baf7bc6548a5a"
    ;;
  lb1_2wikimqa)
    DATA_FILE="eval/lb1/2wikimqa.jsonl"
    DATA_SHA256="dda279cf93a99e1e5bfa3291fb199fd55978d10a1feb31822953cf77a1742e37"
    LB_DATASET="2wikimqa"
    ;;
  lb1_hotpotqa)
    DATA_FILE="eval/lb1/hotpotqa.jsonl"
    DATA_SHA256="a0005ab2a1bc2ac3a70352dccbf96cccc4e0aac6bb677f6a55180fa51b92ef6f"
    LB_DATASET="hotpotqa"
    ;;
  lb1_multifieldqa_en)
    DATA_FILE="eval/lb1/multifieldqa_en.jsonl"
    DATA_SHA256="0aac182fd317dcf6d74f8e1e0f3e61029407435346c2e0b3ff9fb45ae49c5c3f"
    LB_DATASET="multifieldqa_en"
    ;;
  *)
    echo "Unsupported --suite: $SUITE" >&2
    exit 2
    ;;
esac

check_file() {
  python3 - "$1" "$2" <<'PY'
import hashlib, sys
with open(sys.argv[1], "rb") as f:
    got = hashlib.file_digest(f, "sha256").hexdigest()
if got != sys.argv[2]:
    raise SystemExit(f"SHA-256 mismatch for {sys.argv[1]}: expected {sys.argv[2]}, got {got}")
PY
}

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$(mktemp -d /tmp/splicemem-eval.XXXXXXXX)"
else
  mkdir -p "$OUT_DIR"
fi

if [[ -n "$DATA_OVERRIDE" ]]; then
  DATA_PATH="$DATA_OVERRIDE"
else
  DATA_PATH="$(python3 - "$DATA_REPO" "$DATA_REV" "$DATA_FILE" <<'PY'
import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], repo_type="dataset", revision=sys.argv[2], filename=sys.argv[3], token=False))
PY
)"
  check_file "$DATA_PATH" "$DATA_SHA256"
fi

if [[ -z "$SINGLE_MODEL" || "$SINGLE_MODEL" == "$ADAPTER_REPO" ]]; then
  ADAPTER_WEIGHTS="$(python3 - "$ADAPTER_REPO" "$ADAPTER_REV" <<'PY'
import sys
from huggingface_hub import hf_hub_download
for fn in ("adapter_config.json", "adapter_model.safetensors"):
    p = hf_hub_download(sys.argv[1], revision=sys.argv[2], filename=fn, token=False)
print(p)
PY
)"
  check_file "$ADAPTER_WEIGHTS" "$ADAPTER_SHA256"
fi

if [[ -z "$NUM_SHARDS" ]]; then
  NUM_SHARDS="$(python3 - <<'PY'
try:
    import torch
    print(max(1, torch.cuda.device_count()))
except Exception:
    print(1)
PY
)"
fi

echo "Verified evaluation inputs: suite=${SUITE} data=${DATA_PATH} shards=${NUM_SHARDS} out=${OUT_DIR}"
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry-run check passed."
  exit 0
fi

# Pre-populate base model snapshot once before launching multi-GPU shards so parallel workers never race
python3 - "$BASE_MODEL" "$BASE_REV" <<'PY' >/dev/null
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], token=False)
PY

run_ho250_arm() {
  local label="$1"
  local mpath="$2"
  local mrev="$3"
  local out_json="$4"

  if [[ "$NUM_SHARDS" -le 1 ]]; then
    local cmd=(
      python3 -u "${REPO_ROOT}/scripts/eval/eval_splicemem_benchmark.py"
      --data "$DATA_PATH"
      --model-path "$mpath"
      --seed "$SEED"
      --limit "$LIMIT"
      --out "$out_json"
    )
    [[ -n "$mrev" ]] && cmd+=(--revision "$mrev")
    [[ -n "$SPLICE_ONLY" ]] && cmd+=("$SPLICE_ONLY")
    "${cmd[@]}"
  else
    local pids=()
    local shard_files=()
    for ((s=0; s<NUM_SHARDS; s++)); do
      local sf="${OUT_DIR}/${label}_shard${s}.json"
      shard_files+=("$sf")
      local cmd=(
        python3 -u "${REPO_ROOT}/scripts/eval/eval_splicemem_benchmark.py"
        --data "$DATA_PATH"
        --model-path "$mpath"
        --seed "$SEED"
        --shard-idx "$s"
        --num-shards "$NUM_SHARDS"
        --limit "$LIMIT"
        --out "$sf"
      )
      [[ -n "$mrev" ]] && cmd+=(--revision "$mrev")
      [[ -n "$SPLICE_ONLY" ]] && cmd+=("$SPLICE_ONLY")
      CUDA_VISIBLE_DEVICES="$s" "${cmd[@]}" >"${OUT_DIR}/${label}_shard${s}.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "$pid"
    done
    python3 -u "${REPO_ROOT}/scripts/eval/eval_splicemem_benchmark.py" \
      --merge-shards "${shard_files[@]}" \
      --out "$out_json"
  fi
}

run_lb1_arm() {
  local label="$1"
  local mpath="$2"
  local mrev="$3"
  local out_json="$4"

  if [[ "$NUM_SHARDS" -le 1 ]]; then
    local cmd=(
      python3 -u "${REPO_ROOT}/scripts/eval/eval_longbench_external.py"
      --suite lb1
      --dataset "$LB_DATASET"
      --data "$DATA_PATH"
      --model-path "$mpath"
      --arms "full,splice_all"
      --max-items "$LIMIT"
      --out "$out_json"
    )
    [[ -n "$mrev" ]] && cmd+=(--revision "$mrev")
    "${cmd[@]}"
  else
    local pids=()
    local shard_files=()
    for ((s=0; s<NUM_SHARDS; s++)); do
      local sf="${OUT_DIR}/${label}_shard${s}.json"
      shard_files+=("$sf")
      local cmd=(
        python3 -u "${REPO_ROOT}/scripts/eval/eval_longbench_external.py"
        --suite lb1
        --dataset "$LB_DATASET"
        --data "$DATA_PATH"
        --model-path "$mpath"
        --arms "full,splice_all"
        --max-items "$LIMIT"
        --shard-idx "$s"
        --num-shards "$NUM_SHARDS"
        --out "$sf"
      )
      [[ -n "$mrev" ]] && cmd+=(--revision "$mrev")
      CUDA_VISIBLE_DEVICES="$s" "${cmd[@]}" >"${OUT_DIR}/${label}_shard${s}.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do
      wait "$pid"
    done
    python3 -u "${REPO_ROOT}/scripts/eval/eval_longbench_external.py" \
      --merge-shards "${shard_files[@]}" \
      --out "$out_json"
  fi
}

if [[ "$SUITE" == "ho250" ]]; then
  if [[ -n "$SINGLE_MODEL" ]]; then
    run_ho250_arm "single" "$SINGLE_MODEL" "$SINGLE_REV" "${OUT_DIR}/result.json"
    printf '\nSaved %s\n' "${OUT_DIR}/result.json"
  else
    run_ho250_arm "base" "$BASE_MODEL" "$BASE_REV" "${OUT_DIR}/base.json"
    run_ho250_arm "splicemem" "$ADAPTER_REPO" "$ADAPTER_REV" "${OUT_DIR}/splicemem.json"
    python3 -u "${REPO_ROOT}/scripts/eval/eval_splicemem_benchmark.py" \
      --compare "${OUT_DIR}/base.json" "${OUT_DIR}/splicemem.json" | tee "${OUT_DIR}/comparison.json"
    printf '\nSaved %s/base.json, %s/splicemem.json, and %s/comparison.json\n' "$OUT_DIR" "$OUT_DIR" "$OUT_DIR"
  fi
else
  if [[ -n "$SINGLE_MODEL" ]]; then
    run_lb1_arm "single" "$SINGLE_MODEL" "$SINGLE_REV" "${OUT_DIR}/result.json"
    printf '\nSaved %s\n' "${OUT_DIR}/result.json"
  else
    run_lb1_arm "base" "$BASE_MODEL" "$BASE_REV" "${OUT_DIR}/base_${LB_DATASET}.json"
    run_lb1_arm "splicemem" "$ADAPTER_REPO" "$ADAPTER_REV" "${OUT_DIR}/splicemem_${LB_DATASET}.json"
    printf '\nSaved %s/base_%s.json and %s/splicemem_%s.json\n' "$OUT_DIR" "$LB_DATASET" "$OUT_DIR" "$LB_DATASET"
  fi
fi

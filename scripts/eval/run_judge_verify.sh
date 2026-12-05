#!/usr/bin/env bash
# Single-GPU Clean-Room Anonymous Judge Verification Script for #3 SpliceMem (ft-meta).
#
# Runs cleanly from a fresh checkout inside the public Halo 1.3.0 Docker image with:
#   - ZERO tokens (HF_TOKEN="" / no API keys)
#   - ZERO pip install
#   - ZERO hardcoded workstation paths
#
# Usage:
#   bash scripts/eval/run_judge_verify.sh --model-path <hf_repo_or_local_checkpoint> [--local-files-only] [--out report.json]
#
# Completes in <2 minutes on 1x 80/96 GB GPU:
#   Stage 1: Halo 1.3.0 CPU regression suite (76 tests: env_var_catalogue + self_distillation)
#   Stage 2: Native SpliceMem FlexAttention + GQA-16 + gate_proj CUDA regression suite (5 tests)
#   Stage 3: End-to-end 1-GPU SpliceMem invariant verifier (13L NoPE / 39L SWA 4.0x KV reduction,
#            exact greedy temp=0.0 forward-vs-reversed order-free match, and live in-place KV hot-swap)

set -euo pipefail

MODEL_PATH="${SPLICEMEM_MODEL_PATH:-}"
REVISION=""
LOCAL_ONLY=""
OUT_JSON="verify_judge_rerun_report.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path)
      MODEL_PATH="$2"
      shift 2
      ;;
    --revision)
      REVISION="$2"
      shift 2
      ;;
    --local-files-only)
      LOCAL_ONLY="--local-files-only"
      shift
      ;;
    --out)
      OUT_JSON="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/scripts/eval:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

echo "=== [1/3] Halo 1.3.0 CPU Regression Suite (env var catalogue + self-distillation) ==="
pytest -q \
  "${REPO_ROOT}/tests/cpu/conventions/test_env_var_catalogue.py" \
  "${REPO_ROOT}/tests/cpu/trainers/test_self_distillation_trainer.py" \
  "${REPO_ROOT}/tests/cpu/trainers/test_self_distillation_chunked_loss.py"

echo "=== [2/3] Native SpliceMem FlexAttention + GQA-16 + gate_proj CUDA Suite ==="
python3 -m unittest "${REPO_ROOT}/tests/test_splicemem_halo.py" -v

if [[ -z "${MODEL_PATH}" ]]; then
  echo "=== [3/3] Skipped model invariant check (--model-path not provided; pass --model-path <id_or_dir> to run end-to-end 1-GPU check) ==="
  exit 0
fi

echo "=== [3/3] 1-GPU Clean-Room SpliceMem Invariant Verifier (model=${MODEL_PATH}) ==="
CMD=(
  python3 -u "${REPO_ROOT}/scripts/eval/verify_judge_rerun.py"
  --model-path "${MODEL_PATH}"
  --out "${OUT_JSON}"
)
if [[ -n "${REVISION}" ]]; then
  CMD+=(--revision "${REVISION}")
fi
if [[ -n "${LOCAL_ONLY}" ]]; then
  CMD+=("${LOCAL_ONLY}")
fi

"${CMD[@]}"
echo "=== JUDGE CLEAN-ROOM VERIFICATION PASSED -> ${OUT_JSON} ==="

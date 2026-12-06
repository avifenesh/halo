#!/usr/bin/env bash
# WRX Phase 0 (4x RTX PRO 6000 Blackwell, halo:vllm-0.32.0, $0/hr!):
#   Boots 4 parallel vLLM 0.32.0 workers serving PINNED BASE meta-models/Muse-Glimmer-30B:
#     Job 0A: On-Policy Rejection-Sampled `Reasoning strength: high` Replay Harvest (1,400 zero-leak prompts)
#     Job 0B: Exact Matched Base Muse-Glimmer-30B Full-52L Provider Baselines (AIME 2026, IFBench, GPQA Diamond, MMMU Pro)
set -euo pipefail

REPO_DIR="${1:-/mnt/Data/halo_v14/repo}"
WORK_DIR="${2:-/mnt/Data/halo_v14}"
BASE_DIR="/mnt/Data/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE="${REPO_DIR}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
OUT_BASE="${WORK_DIR}/out/base_matched_l1"
OUT_HARV="${WORK_DIR}/out/onpolicy_high_effort"
mkdir -p "$OUT_BASE" "$OUT_HARV" /tmp/vllm_logs

export HF_HOME=/mnt/Data/hf
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:/tmp/IFBench"

echo "=== [1/4] Install IFBench + eval deps inside vLLM container ==="
if [ ! -d /tmp/IFBench ]; then
  git clone --depth 1 https://github.com/allenai/IFBench.git /tmp/IFBench
fi
pip install -q --no-deps -e /tmp/IFBench 2>/dev/null || true
pip install -q datasets httpx pillow absl-py langdetect nltk immutabledict emoji "syllapy>=0.8.0" pydantic-settings 2>/dev/null || true
python3 -c '
import nltk, evaluation_lib, ifbench
for pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
    nltk.download(pkg, quiet=True)
print("IFBench verifier READY, keys=", len(ifbench.instructions_registry.INSTRUCTION_DICT), flush=True)
'

echo "=== [2/4] Boot 4x vLLM 0.32.0 workers for PINNED BASE Muse-Glimmer-30B ==="
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT

for g in 0 1 2 3; do
  port=$((8001 + g))
  CUDA_VISIBLE_DEVICES=$g vllm serve "$BASE_DIR" \
    --host 127.0.0.1 --port "$port" \
    --served-model-name "meta-models/Muse-Glimmer-30B" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.88 \
    --max-model-len 36864 \
    --limit-mm-per-prompt '{"image": 8}' \
    --enable-auto-tool-choice \
    --tool-call-parser muse_glimmer \
    --reasoning-parser muse_glimmer \
    --chat-template "$TEMPLATE" \
    > "/tmp/vllm_logs/gpu${g}.log" 2>&1 &
  PIDS+=($!)
done

for idx in 0 1 2 3; do
  port=$((8001 + idx))
  pid="${PIDS[$idx]}"
  ready=0
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "  Base vLLM port ${port} READY (${i}x2s)"
      ready=1
      break
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: vLLM died on GPU ${idx}:" >&2
      tail -n 40 "/tmp/vllm_logs/gpu${idx}.log" >&2 || true
      exit 1
    fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "ERROR: vLLM timeout on port ${port}" >&2
    exit 1
  fi
done

ALL_EPS="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004"

echo "=== [3/4] Job 0A: Harvest On-Policy Base High-Effort Replay (1,400 zero-leak prompts, conc=96) ==="
python3 -u "${REPO_DIR}/scripts/data/harvest_onpolicy_high_effort_vllm.py" \
  --prompts "${WORK_DIR}/data/v14_high_effort_prompts.jsonl" \
  --endpoints "$ALL_EPS" \
  --max-tokens 10500 --temperature 0.7 --concurrency 96 \
  --out-raw "${OUT_HARV}/raw_outcomes.jsonl" \
  --out-verified "${OUT_HARV}/v14_onpolicy_high_effort_verified.jsonl" \
  >> "${OUT_HARV}/harvest.log" 2>&1

echo "=== [4/4] Job 0B: Exact Matched Base Full-52L Provider Baselines (AIME, IFBench, GPQA, MMMU Pro) ==="
python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
  --suite aime_2026 --endpoints "http://127.0.0.1:8001" \
  --max-tokens 32768 --concurrency 16 --model-tag base_full52l \
  --out-jsonl "${OUT_BASE}/aime_2026_base.jsonl" --out "${OUT_BASE}/aime_2026_base_summary.json" \
  > "${OUT_BASE}/aime_2026_base.log" 2>&1 &
PA=$!

python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
  --suite ifbench --endpoints "http://127.0.0.1:8002,http://127.0.0.1:8003" \
  --max-tokens 16384 --concurrency 64 --model-tag base_full52l \
  --out-jsonl "${OUT_BASE}/ifbench_base.jsonl" --out "${OUT_BASE}/ifbench_base_summary.json" \
  > "${OUT_BASE}/ifbench_base.log" 2>&1 &
PI=$!

python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
  --suite gpqa_diamond --endpoints "http://127.0.0.1:8004" \
  --max-tokens 32768 --concurrency 32 --model-tag base_full52l \
  --out-jsonl "${OUT_BASE}/gpqa_diamond_base.jsonl" --out "${OUT_BASE}/gpqa_diamond_base_summary.json" \
  > "${OUT_BASE}/gpqa_diamond_base.log" 2>&1 &
PG=$!

wait $PA $PI $PG
echo "=== Base Text Suites DONE! Running MMMU Pro (1,730 VLM) across all 4 GPUs ==="
python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
  --suite mmmu_pro --endpoints "$ALL_EPS" \
  --max-tokens 16384 --concurrency 96 --model-tag base_full52l \
  --out-jsonl "${OUT_BASE}/mmmu_pro_base.jsonl" --out "${OUT_BASE}/mmmu_pro_base_summary.json" \
  > "${OUT_BASE}/mmmu_pro_base.log" 2>&1

echo "=== WRX PHASE 0 (ON-POLICY HARVEST + MATCHED BASE BASELINES) 100% COMPLETE! ==="

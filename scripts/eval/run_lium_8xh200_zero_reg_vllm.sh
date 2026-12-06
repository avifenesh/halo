#!/usr/bin/env bash
# Phase 1 (8x H200, halo:vllm-0.32.0):
#   Unified Two-Tier SpliceMem L1 Evaluation (active prompts <= 2,048 tok stay in native L1 Full 52L SWA)
#   across all 4 short-prompt Meta Model-Card suites under Meta's official High Reasoning protocol:
#     1. AIME 2026    (n=30,    max_tokens=32768) — Meta Base High: 94.7%
#     2. IFBench      (n=300,   max_tokens=16384) — Meta Base High: 77.0%
#     3. GPQA Diamond (n=198,   max_tokens=32768) — Meta Base High: 83.5%
#     4. MMMU Pro     (n=1,730, max_tokens=16384) — Meta Base High: 74.0%
set -euo pipefail

REPO_DIR="${1:-/workspace/repo}"
OUT_DIR="${2:-/workspace/out/zero_reg_l1}"
CAND_DIR="/workspace/cand_v12"
TEMPLATE="${REPO_DIR}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
mkdir -p "$OUT_DIR" /tmp/vllm_logs

export HF_HOME=/workspace/hf_cache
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

echo "=== [2/4] Boot 8x vLLM 0.32.0 workers for ${CAND_DIR} ==="
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT

for g in 0 1 2 3 4 5 6 7; do
  port=$((8001 + g))
  CUDA_VISIBLE_DEVICES=$g vllm serve "$CAND_DIR" \
    --host 127.0.0.1 --port "$port" \
    --served-model-name "meta-models/Muse-Glimmer-30B" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.88 \
    --max-model-len 36864 \
    --limit-mm-per-prompt '{"image": 8}' \
    --reasoning-parser muse_glimmer \
    --chat-template "$TEMPLATE" \
    > "/tmp/vllm_logs/gpu${g}.log" 2>&1 &
  PIDS+=($!)
done

for idx in 0 1 2 3 4 5 6 7; do
  port=$((8001 + idx))
  pid="${PIDS[$idx]}"
  ready=0
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "  vLLM port ${port} READY (${i}x2s)"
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
    tail -n 40 "/tmp/vllm_logs/gpu${idx}.log" >&2 || true
    exit 1
  fi
done

ALL_EPS="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004,http://127.0.0.1:8005,http://127.0.0.1:8006,http://127.0.0.1:8007,http://127.0.0.1:8008"

echo "=== [3/4] Run AIME 2026 + IFBench + GPQA Diamond in parallel across 8x H200 vLLM ==="
python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
  --suite aime_2026 --endpoints "http://127.0.0.1:8001,http://127.0.0.1:8002" \
  --max-tokens 32768 --concurrency 30 --model-tag v12_gold_c250_l1 \
  --out-jsonl "${OUT_DIR}/aime_2026_l1.jsonl" --out "${OUT_DIR}/aime_2026_v12_l1_summary.json" \
  > "${OUT_DIR}/aime_2026_l1.log" 2>&1 &
PID_AIME=$!

python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
  --suite ifbench --endpoints "http://127.0.0.1:8003,http://127.0.0.1:8004,http://127.0.0.1:8005" \
  --max-tokens 16384 --concurrency 64 --model-tag v12_gold_c250_l1 \
  --out-jsonl "${OUT_DIR}/ifbench_l1.jsonl" --out "${OUT_DIR}/ifbench_v12_l1_summary.json" \
  > "${OUT_DIR}/ifbench_l1.log" 2>&1 &
PID_IF=$!

python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
  --suite gpqa_diamond --endpoints "http://127.0.0.1:8006,http://127.0.0.1:8007,http://127.0.0.1:8008" \
  --max-tokens 32768 --concurrency 64 --model-tag v12_gold_c250_l1 \
  --out-jsonl "${OUT_DIR}/gpqa_diamond_l1.jsonl" --out "${OUT_DIR}/gpqa_diamond_v12_l1_summary.json" \
  > "${OUT_DIR}/gpqa_diamond_l1.log" 2>&1 &
PID_GPQA=$!

wait $PID_AIME $PID_IF $PID_GPQA
echo "=== Text L1 suites DONE! Summaries: ==="
cat "${OUT_DIR}/aime_2026_v12_l1_summary.json" | head -n 20
cat "${OUT_DIR}/ifbench_v12_l1_summary.json" | head -n 20
cat "${OUT_DIR}/gpqa_diamond_v12_l1_summary.json" | head -n 20

echo "=== [4/4] Run MMMU Pro (1,730 VLM items) across ALL 8x H200 vLLM ==="
python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
  --suite mmmu_pro --endpoints "$ALL_EPS" \
  --max-tokens 16384 --concurrency 96 --model-tag v12_gold_c250_l1 \
  --out-jsonl "${OUT_DIR}/mmmu_pro_l1.jsonl" --out "${OUT_DIR}/mmmu_pro_v12_l1_summary.json" \
  > "${OUT_DIR}/mmmu_pro_l1.log" 2>&1

echo "=== PHASE 1 ALL 4 L1 SUITES COMPLETE! ==="
cat "${OUT_DIR}/mmmu_pro_v12_l1_summary.json" | head -n 25

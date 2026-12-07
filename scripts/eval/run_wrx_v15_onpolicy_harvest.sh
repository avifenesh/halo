#!/usr/bin/env bash
# WRX Wave 15 On-Policy Full-52L Base `Muse-Glimmer-30B` High-Effort Long-Context Harvester
# Boots 4x vLLM 0.32.0 workers on pinned Base Muse-Glimmer-30B (max-model-len 24576, 4x RTX PRO 6000)
# and harvests genuine 1,500-4,500 token ON-POLICY `Reasoning strength: high` deep-CoT traces
# across our ~1,060 calibrated real long-block multi-doc & 8-session packs (~15-20 min total!).
set -euo pipefail

REPO_DIR="${1:-/mnt/Data/halo_v14/repo}"
V15_DIR="${2:-/mnt/Data/halo_v15}"
BASE_DIR="/mnt/Data/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE="${REPO_DIR}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

export HF_HOME=/mnt/Data/hf
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval"
mkdir -p "${V15_DIR}/out" /tmp/vllm_v15_logs

pip install -q httpx 2>/dev/null || true

echo "=== [1/2] Boot 4x vLLM 0.32.0 workers for PINNED BASE Muse-Glimmer-30B ==="
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

for g in 0 1 2 3; do
  port=$((8001 + g))
  CUDA_VISIBLE_DEVICES=$g vllm serve "$BASE_DIR" \
    --host 127.0.0.1 --port "$port" \
    --served-model-name "meta-models/Muse-Glimmer-30B" \
    --dtype bfloat16 --gpu-memory-utilization 0.88 --max-model-len 32768 \
    --reasoning-parser muse_glimmer \
    --chat-template "$TEMPLATE" \
    > "/tmp/vllm_v15_logs/gpu${g}.log" 2>&1 &
  PIDS+=($!)
done

for idx in 0 1 2 3; do
  port=$((8001 + idx))
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then echo "  vLLM ${port} READY (${i}x2s)"; break; fi
    sleep 2
  done
done

ALL_EPS="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004"

echo "=== [2/2] Harvest ON-POLICY Base Full-52L High-Effort Deep CoTs on Real Long-Block Packs ==="
python3 -u "${REPO_DIR}/scripts/data/harvest_onpolicy_longctx_v15.py" \
  --input "${V15_DIR}/data/v14_real_longctx_verified.jsonl" \
  --endpoints "$ALL_EPS" \
  --max-tokens 6144 --temperature 0.6 --concurrency 64 \
  --out "${V15_DIR}/out/v15_longctx_onpolicy_raw.jsonl" \
  2>&1 | tee "${V15_DIR}/out/harvest_longctx.log"

echo "=== WRX WAVE 15 ON-POLICY LONG-CONTEXT HARVEST COMPLETE! ==="

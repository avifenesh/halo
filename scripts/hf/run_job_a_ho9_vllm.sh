#!/usr/bin/env bash
# HF Jobs A (h200x4, halo:vllm-0.32.0): Locked General + VLM Evaluation (Dev-9 180 + HO9 899).
# Mounts:
#   -v hf://models/<MODEL_REPO>:/models/cand:ro
#   -v hf://buckets/Avifenesh/halo-splicemem-runs:/mnt/halo:rw
set -euo pipefail

TAG="${1:-v10_wonder}"
MODE="${2:-both}"  # dev9 | ho9 | both
MODEL_DIR="${3:-/models/cand}"
OUT_LOCAL="/tmp/ho9_out"
OUT_BUCKET="/mnt/halo/evals/${TAG}"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET" /tmp/vllm_logs

TEMPLATE="/mnt/halo/repo/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
PIDS=()

cleanup() {
  for p in "${PIDS[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== [Job A: ${TAG}] Booting 4x vLLM 0.32.0 workers for ${MODEL_DIR} ==="
for g in 0 1 2 3; do
  port=$((8001 + g))
  CUDA_VISIBLE_DEVICES=$g vllm serve "$MODEL_DIR" \
    --host 127.0.0.1 --port "$port" \
    --served-model-name "meta-models/Muse-Glimmer-30B" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.88 \
    --max-model-len 16384 \
    --reasoning-parser muse_glimmer \
    --chat-template "$TEMPLATE" \
    --disable-log-requests \
    > "/tmp/vllm_logs/gpu${g}.log" 2>&1 &
  PIDS+=($!)
done

echo "Waiting for all 4 vLLM endpoints (ports 8001..8004)..."
for port in 8001 8002 8003 8004; do
  ready=0
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "  port ${port} READY (${i}x2s)"
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "ERROR: vLLM on port ${port} failed to start! Tail of log:" >&2
    tail -n 60 "/tmp/vllm_logs/gpu$((port - 8001)).log" >&2 || true
    exit 1
  fi
done

ENDPOINTS="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004"

if [[ "$MODE" == "dev9" || "$MODE" == "both" ]]; then
  echo "=== Running Dev-9 (180 items incl. VLM) ==="
  python3 -u /mnt/halo/repo/scripts/eval/eval_ho9_vllm.py \
    --input /mnt/halo/data/eval_dev_fast.jsonl \
    --endpoints "$ENDPOINTS" \
    --model-id "meta-models/Muse-Glimmer-30B" \
    --image-dir /mnt/halo/data/images \
    --out-dir "$OUT_LOCAL" \
    --tag "${TAG}_dev9_seed17" \
    --effort medium --temperature 0.6 --max-tokens 3072 --seed 17 --workers 32
  cp -f "${OUT_LOCAL}/${TAG}_dev9_seed17_scorecard.json" "${OUT_BUCKET}/"
  cp -f "${OUT_LOCAL}/${TAG}_dev9_seed17_traces.jsonl" "${OUT_BUCKET}/"
fi

if [[ "$MODE" == "ho9" || "$MODE" == "both" ]]; then
  echo "=== Running Locked HO9 (899 items incl. 100 VLM) ==="
  python3 -u /mnt/halo/repo/scripts/eval/eval_ho9_vllm.py \
    --input /mnt/halo/data/eval_heldout_real.jsonl \
    --endpoints "$ENDPOINTS" \
    --model-id "meta-models/Muse-Glimmer-30B" \
    --image-dir /mnt/halo/data/images \
    --out-dir "$OUT_LOCAL" \
    --tag "${TAG}_heldout9_seed17" \
    --effort medium --temperature 0.6 --max-tokens 3072 --seed 17 --workers 32
  cp -f "${OUT_LOCAL}/${TAG}_heldout9_seed17_scorecard.json" "${OUT_BUCKET}/"
  cp -f "${OUT_LOCAL}/${TAG}_heldout9_seed17_traces.jsonl" "${OUT_BUCKET}/"
fi

echo "=== [Job A: ${TAG}] COMPLETE -> ${OUT_BUCKET} ==="
ls -lh "$OUT_BUCKET"

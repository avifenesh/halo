#!/usr/bin/env bash
# Fast Multi-LoRA Dev-9 (180 items incl. VLM) Sweep on HF Jobs h200x4 (halo:vllm-0.32.0).
# Serves pinned base Muse-Glimmer-30B with --enable-lora --max-lora-rank 64 and evaluates
# up to 3 candidate LoRA adapters back-to-back in ~4-5 minutes total!
#
# Usage:
#   bash run_dev9_lora_sweep.sh "name1=/mnt/halo/runs/v10/ckpt1,name2=/mnt/halo/runs/v10/ckpt2"
set -euo pipefail

SPECS="${1:?Pass comma-separated name=path LoRA specs}"
OUT_LOCAL="/tmp/dev9_sweep"
OUT_BUCKET="/mnt/halo/evals/v10_dev9_sweep"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET" /tmp/vllm_logs

TEMPLATE="/mnt/halo/repo/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
IFS=',' read -r -a PAIRS <<< "$SPECS"

LORA_ARGS=()
NAMES=()
for pair in "${PAIRS[@]}"; do
  LORA_ARGS+=("$pair")
  NAMES+=("${pair%%=*}")
done

PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT

echo "=== Booting 4x vLLM 0.32.0 with --enable-lora (${LORA_ARGS[*]}) ==="
for g in 0 1 2 3; do
  port=$((8001 + g))
  CUDA_VISIBLE_DEVICES=$g vllm serve /models/base \
    --host 127.0.0.1 --port "$port" \
    --served-model-name "meta-models/Muse-Glimmer-30B" \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.86 \
    --max-model-len 16384 \
    --enable-lora --max-lora-rank 64 --max-loras 4 \
    --lora-modules "${LORA_ARGS[@]}" \
    --reasoning-parser muse_glimmer \
    --chat-template "$TEMPLATE" \
    --disable-log-requests \
    > "/tmp/vllm_logs/gpu${g}.log" 2>&1 &
  PIDS+=($!)
done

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
    echo "ERROR: vLLM failed on port ${port}:" >&2
    tail -n 60 "/tmp/vllm_logs/gpu$((port - 8001)).log" >&2 || true
    exit 1
  fi
done

ENDPOINTS="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004"

for name in "${NAMES[@]}"; do
  echo "=== Evaluating Dev-9 (180 items incl. VLM) for LoRA: ${name} ==="
  python3 -u /mnt/halo/repo/scripts/eval/eval_ho9_vllm.py \
    --input /mnt/halo/data/eval_dev_fast.jsonl \
    --endpoints "$ENDPOINTS" \
    --model-id "$name" \
    --image-dir /mnt/halo/data/images \
    --out-dir "$OUT_LOCAL" \
    --tag "dev9_${name}_seed17" \
    --effort medium --temperature 0.6 --max-tokens 3072 --seed 17 --workers 32
  cp -f "${OUT_LOCAL}/dev9_${name}_seed17_scorecard.json" "${OUT_BUCKET}/"
  cp -f "${OUT_LOCAL}/dev9_${name}_seed17_traces.jsonl" "${OUT_BUCKET}/"
done

echo "=== DEV-9 MULTI-LORA SWEEP COMPLETE -> ${OUT_BUCKET} ==="
ls -lh "$OUT_BUCKET"

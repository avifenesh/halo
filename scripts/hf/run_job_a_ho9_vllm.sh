#!/usr/bin/env bash
# HF Jobs A (h200x4, halo:vllm-0.32.0): Locked General + VLM Evaluation (Dev-9 180 + HO9 899).
# Downloads public pinned Muse-Glimmer-30B via Xet (~17s) + tiny private LoRA (~1.5s) and
# performs bit-exact FP32 GPU merge into /tmp/cand (100% VLM-safe, zero private 60GB repo needed!).
set -euo pipefail

TAG="${1:-v12_gold}"
MODE="${2:-ho9}"  # dev9 | ho9 | both
LORA_REPO="${3:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${4:-}"  # e.g. checkpoint-200 or soup_200_250; empty => download LORA_REPO as merged model
MODEL_DIR="/tmp/cand"
OUT_LOCAL="/tmp/ho9_out"
OUT_BUCKET="/mnt/halo/evals/${TAG}"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET" /tmp/vllm_logs

export HF_HOME=/tmp/hf_cache
if [[ -n "$LORA_SUBDIR" ]]; then
  python3 -u - "$LORA_REPO" "$LORA_SUBDIR" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
lora_repo, subdir = sys.argv[1], sys.argv[2]
t0 = time.perf_counter()
print("[xet] Downloading pinned meta-models/Muse-Glimmer-30B -> /tmp/base...", flush=True)
snapshot_download(
    "meta-models/Muse-Glimmer-30B",
    revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
    local_dir="/tmp/base",
)
print(f"[xet] Base ready in {time.perf_counter()-t0:.1f}s; fetching {lora_repo}/{subdir}...", flush=True)
t1 = time.perf_counter()
snapshot_download(lora_repo, local_dir="/tmp/lora", allow_patterns=[f"{subdir}/*"])
print(f"[xet] LoRA ready in {time.perf_counter()-t1:.1f}s", flush=True)
PY
  python3 -u /mnt/halo/repo/scripts/hf/merge_lora_to_bf16.py \
    --base-dir /tmp/base \
    --lora-dir "/tmp/lora/${LORA_SUBDIR}" \
    --out-dir "$MODEL_DIR" \
    --delete-base
else
  python3 -u - "$LORA_REPO" "$MODEL_DIR" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
t0 = time.perf_counter()
print(f"[xet] Downloading merged {sys.argv[1]} -> {sys.argv[2]}...", flush=True)
snapshot_download(sys.argv[1], local_dir=sys.argv[2])
print(f"[xet] Ready in {time.perf_counter()-t0:.1f}s", flush=True)
PY
fi
df -h /tmp || true

TEMPLATE="/mnt/halo/repo/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done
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
    > "/tmp/vllm_logs/gpu${g}.log" 2>&1 &
  PIDS+=($!)
done

for idx in 0 1 2 3; do
  port=$((8001 + idx))
  pid="${PIDS[$idx]}"
  ready=0
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "  port ${port} READY (${i}x2s)"
      ready=1
      break
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: vLLM process died on GPU ${idx} (port ${port}):" >&2
      tail -n 60 "/tmp/vllm_logs/gpu${idx}.log" >&2 || true
      exit 1
    fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "ERROR: vLLM timed out on port ${port}:" >&2
    tail -n 60 "/tmp/vllm_logs/gpu${idx}.log" >&2 || true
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

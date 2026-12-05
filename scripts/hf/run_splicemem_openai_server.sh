#!/usr/bin/env bash
# HF Jobs (h200x4, halo:hopper-1.3.0, --expose 8000):
#   Live 4x H200 13L-NoPE Multi-Turn Splice OpenAI-Compatible Server for SWE-Bench Pro & MCP Atlas!
#   Spawns 4 independent BF16 GPU workers (1 per H200) behind an async FastAPI router on 0.0.0.0:8000.
set -euo pipefail

LORA_REPO="${1:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${2:-checkpoint-250}"

export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval:/mnt/halo/repo/scripts/hf
CAND_DIR="/tmp/cand"
BASE_DIR="/tmp/base"

pip install -q fastapi uvicorn httpx 2>/dev/null || true

echo "=== [1/3] Download pinned Muse-Glimmer-30B + LoRA & merge bit-exact BF16 ==="
python3 -u - "$LORA_REPO" "$LORA_SUBDIR" "$CAND_DIR" "$BASE_DIR" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
lora_repo, subdir, cand_dir, base_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
t0 = time.perf_counter()
snapshot_download("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", local_dir=base_dir)
print(f"[xet] Base ready in {time.perf_counter()-t0:.1f}s", flush=True)
if subdir:
    snapshot_download(lora_repo, local_dir="/tmp/lora", allow_patterns=[f"{subdir}/*"])
else:
    snapshot_download(lora_repo, local_dir=cand_dir)
PY

if [ -n "$LORA_SUBDIR" ]; then
  python3 -u /mnt/halo/repo/scripts/hf/merge_lora_to_bf16.py \
    --base "$BASE_DIR" --lora "/tmp/lora/${LORA_SUBDIR}" --out "$CAND_DIR"
fi

echo "=== [2/3] Launch 4x H200 13L-NoPE Splice GPU Workers (ports 8100..8103) ==="
for G in 0 1 2 3; do
  PORT=$((8100 + G))
  CUDA_VISIBLE_DEVICES=$G python3 -u /mnt/halo/repo/scripts/hf/serve_splicemem_openai.py \
    --role worker --model-path "$CAND_DIR" --port "$PORT" &
done

# Wait until all 4 workers are healthy
for G in 0 1 2 3; do
  PORT=$((8100 + G))
  for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "[ready] GPU worker $G on port $PORT"
      break
    fi
    sleep 1
  done
done

echo "=== [3/3] Starting Router on 0.0.0.0:8000 (13L-NoPE Multi-Turn Splice OpenAI API) ==="
exec python3 -u /mnt/halo/repo/scripts/hf/serve_splicemem_openai.py \
  --role router --port 8000 \
  --workers http://127.0.0.1:8100,http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103

#!/usr/bin/env bash
# HF Jobs (h200x4, halo:hopper-1.3.0):
#   Resumable BEAM-128K (Mohammadta/BEAM split=100K, 400 Qs / 20 128K convos)
#   in True Multi-Block 13L-NoPE Splice Mode (skips already-completed conversations in bucket JSONL).
set -euo pipefail

TAG="${1:-v12_gold_c250}"
LORA_REPO="${2:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${3:-checkpoint-250}"

export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval
CAND_DIR="/tmp/cand"
BASE_DIR="/tmp/base"
OUT_BUCKET="/mnt/halo/evals/${TAG}/provider_splice"
mkdir -p "$OUT_BUCKET"

pip install -q datasets 2>/dev/null || true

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

echo "=== [2/3] Pre-download BEAM 100K once ==="
python3 -u - << 'PY'
from datasets import load_dataset
ds = load_dataset("Mohammadta/BEAM", split="100K")
print(f"BEAM 100K cached ({len(ds)} conversations)", flush=True)
PY

echo "=== [3/3] Resume BEAM-128K (400 Qs / 20 128K convos, 4x H200, 13L-NoPE Multi-Block Splice) ==="
PIDS=()
for G in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$G python3 -u /mnt/halo/repo/scripts/eval/eval_longctx_provider_splice.py \
    --suite beam_128k \
    --model-path "$CAND_DIR" \
    --model-tag "$TAG" \
    --shard-idx $G --num-shards 4 \
    --block-tokens 1536 --max-ctx-tokens 122000 \
    --encode-batch-size 8 --decode-batch-size 10 \
    --max-new-tokens 4096 \
    --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 \
    --out-jsonl "${OUT_BUCKET}/beam_128k_${TAG}_s${G}.jsonl" &
  PIDS+=($!)
done
for P in "${PIDS[@]}"; do
  wait "$P"
done

echo "=== BEAM-128K RESUME COMPLETE ==="
ls -lh "$OUT_BUCKET"/beam_128k_${TAG}_s*.jsonl

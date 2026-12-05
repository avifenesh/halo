#!/usr/bin/env bash
# HF Jobs (h200x4, halo:blackwell-1.3.0):
#   Provider-Selected Official Multimodal Benchmark in 13L-NoPE SWA-Dropped Splice Mode:
#     MMMU Pro — standard (10 options), n=1,730 multimodal image+text MCQs (Meta Base High: 74.0%)
#
# Physically drops ALL 39 local SWA KV layers across BOTH the ViT-G/14 visual tokens AND the
# question prompt before generating token 0 (4.0x prompt+image KV compression!).
# Supports splitting across 2 parallel h200x4 jobs (JOB_SHARD=0/1 of JOB_TOTAL=2 => 8 global shards!).
set -euo pipefail

TAG="${1:-v12_gold_c250}"
LORA_REPO="${2:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${3:-checkpoint-250}"
JOB_SHARD="${4:-0}"   # 0 or 1
JOB_TOTAL="${5:-2}"   # 2 parallel h200x4 jobs => 8 total shards (216 items per H200 GPU!)

export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval
CAND_DIR="/tmp/cand"
BASE_DIR="/tmp/base"
OUT_LOCAL="/tmp/provider_mmmu"
OUT_BUCKET="/mnt/halo/evals/${TAG}/provider_splice"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET"

pip install -q datasets pillow 2>/dev/null || true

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

# Cache MMMU_Pro once so 4 workers don't race
python3 -u - << 'PY'
from datasets import load_dataset
ds = load_dataset("MMMU/MMMU_Pro", "standard (10 options)", split="test")
print(f"MMMU/MMMU_Pro standard (10 options) cached: {len(ds)} rows", flush=True)
PY

TOTAL_SHARDS=$((JOB_TOTAL * 4))
BASE_SHARD=$((JOB_SHARD * 4))

echo "=== [2/3] 60-second Pre-Flight Smoke Check (4 multimodal items on GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 python3 -u /mnt/halo/repo/scripts/eval/eval_provider_benchmarks_splice.py \
  --suite mmmu_pro --model-path "$CAND_DIR" --model-tag "${TAG}_smoke" \
  --shard-idx "$BASE_SHARD" --num-shards "$TOTAL_SHARDS" --batch-size 4 --max-new-tokens 1024 --smoke-n 4 \
  --out-jsonl "${OUT_LOCAL}/mmmu_smoke.jsonl" --out "${OUT_LOCAL}/mmmu_smoke.json"

echo "=== [3/3] Full MMMU Pro Shards ${BASE_SHARD}..$((BASE_SHARD+3)) / ${TOTAL_SHARDS} (B=32/GPU, max_new=8192) ==="
PIDS=()
for G in 0 1 2 3; do
  S=$((BASE_SHARD + G))
  CUDA_VISIBLE_DEVICES=$G python3 -u /mnt/halo/repo/scripts/eval/eval_provider_benchmarks_splice.py \
    --suite mmmu_pro \
    --model-path "$CAND_DIR" \
    --model-tag "$TAG" \
    --shard-idx "$S" --num-shards "$TOTAL_SHARDS" \
    --batch-size 32 \
    --max-new-tokens 8192 \
    --reasoning-effort high \
    --temperature 1.0 --top-p 0.95 --top-k 64 \
    --out-jsonl "${OUT_BUCKET}/mmmu_pro_${TAG}_s${S}.jsonl" \
    --out "${OUT_LOCAL}/mmmu_pro_${TAG}_s${S}.json" &
  PIDS+=($!)
done
for P in "${PIDS[@]}"; do
  wait "$P"
done

# If all 8 shards exist on bucket, auto-merge!
ALL_READY=1
SHARD_FILES=()
for ((S=0; S<TOTAL_SHARDS; S++)); do
  F="${OUT_BUCKET}/mmmu_pro_${TAG}_s${S}.jsonl"
  if [ ! -f "$F" ]; then
    ALL_READY=0
  fi
  SHARD_FILES+=("$F")
done
if [ "$ALL_READY" -eq 1 ]; then
  python3 -u /mnt/halo/repo/scripts/eval/eval_provider_benchmarks_splice.py \
    --suite mmmu_pro --model-tag "$TAG" \
    --merge-shards "${SHARD_FILES[@]}" \
    --out "${OUT_BUCKET}/mmmu_pro_${TAG}_summary.json"
fi

echo "=== MMMU PRO JOB SHARD ${JOB_SHARD}/${JOB_TOTAL} COMPLETE ==="
ls -lh "$OUT_BUCKET"

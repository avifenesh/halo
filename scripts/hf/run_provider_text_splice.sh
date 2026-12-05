#!/usr/bin/env bash
# HF Jobs (h200x4, halo:blackwell-1.3.0):
#   Provider-Selected Official Text Benchmarks in 13L-NoPE SWA-Dropped Splice Mode:
#     1. IFBench (allenai/IFBench, n=294 official tasks, strict + loose)   — Meta Base High: 77.0%
#     2. GPQA Diamond (Idavidrein/gpqa, n=198 PhD STEM MCQs)               — Meta Base High: 83.5%
#     3. AIME 2026 (MathArena/aime_2026, n=30 math problems)               — Meta Base High: 94.7%
#
# Runs 4 parallel shards across 4x H200 (141 GB each) with Meta's official High Reasoning settings:
#   Reasoning strength: high | temp=1.0 | top_p=0.95 | top_k=64
set -euo pipefail

TAG="${1:-v12_gold_c250}"
LORA_REPO="${2:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${3:-checkpoint-250}"

export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval:/tmp/IFBench
CAND_DIR="/tmp/cand"
BASE_DIR="/tmp/base"
OUT_LOCAL="/tmp/provider_text"
OUT_BUCKET="/mnt/halo/evals/${TAG}/provider_splice"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET"

echo "=== [1/4] Install official allenai/IFBench + nltk data ==="
if [ ! -d /tmp/IFBench ]; then
  git clone --depth 1 https://github.com/allenai/IFBench.git /tmp/IFBench
fi
pip install -q --no-deps -e /tmp/IFBench
pip install -q nltk langdetect immutabledict syllables absl-py emoji datasets 2>/dev/null || true
python3 -c '
import nltk
for pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
    nltk.download(pkg, quiet=True)
print("IFBench + nltk ready!")
'

echo "=== [2/4] Download pinned Muse-Glimmer-30B + LoRA & merge bit-exact BF16 ==="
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

# Pre-download datasets once so 4 workers don't race on HF cache
python3 -u - << 'PY'
from huggingface_hub import hf_hub_download
from datasets import load_dataset
hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset")
load_dataset("MathArena/aime_2026", split="train")
print("GPQA Diamond + AIME 2026 cached cleanly!", flush=True)
PY

run_suite_4gpu() {
  local SUITE="$1"
  local BSZ="$2"
  local MAX_NEW="$3"
  echo "=== Running ${SUITE} (4x H200 parallel, B=${BSZ}/GPU, max_new=${MAX_NEW}, 13L-NoPE Splice) ==="
  local PIDS=()
  for G in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$G python3 -u /mnt/halo/repo/scripts/eval/eval_provider_benchmarks_splice.py \
      --suite "$SUITE" \
      --model-path "$CAND_DIR" \
      --model-tag "$TAG" \
      --shard-idx $G --num-shards 4 \
      --batch-size "$BSZ" \
      --max-new-tokens "$MAX_NEW" \
      --reasoning-effort high \
      --temperature 1.0 --top-p 0.95 --top-k 64 \
      --out-jsonl "${OUT_BUCKET}/${SUITE}_${TAG}_s${G}.jsonl" \
      --out "${OUT_LOCAL}/${SUITE}_${TAG}_s${G}.json" &
    PIDS+=($!)
  done
  for P in "${PIDS[@]}"; do
    wait "$P"
  done
  python3 -u /mnt/halo/repo/scripts/eval/eval_provider_benchmarks_splice.py \
    --suite "$SUITE" \
    --model-tag "$TAG" \
    --merge-shards "${OUT_BUCKET}/${SUITE}_${TAG}_s0.jsonl" \
                   "${OUT_BUCKET}/${SUITE}_${TAG}_s1.jsonl" \
                   "${OUT_BUCKET}/${SUITE}_${TAG}_s2.jsonl" \
                   "${OUT_BUCKET}/${SUITE}_${TAG}_s3.jsonl" \
    --out "${OUT_BUCKET}/${SUITE}_${TAG}_summary.json"
}

echo "=== [3/4] 60-second Pre-Flight Smoke Check (4 items GPQA on GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 python3 -u /mnt/halo/repo/scripts/eval/eval_provider_benchmarks_splice.py \
  --suite gpqa_diamond --model-path "$CAND_DIR" --model-tag "${TAG}_smoke" \
  --shard-idx 0 --num-shards 4 --batch-size 4 --max-new-tokens 1024 --smoke-n 4 \
  --out-jsonl "${OUT_LOCAL}/smoke.jsonl" --out "${OUT_LOCAL}/smoke.json"

echo "=== [4/4] Full Provider Benchmarks (13L-NoPE Splice) ==="
run_suite_4gpu ifbench 38 8192
run_suite_4gpu gpqa_diamond 50 16384
run_suite_4gpu aime_2026 8 16384

echo "=== ALL TEXT PROVIDER BENCHMARKS COMPLETE ==="
ls -lh "$OUT_BUCKET"

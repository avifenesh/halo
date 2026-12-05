#!/usr/bin/env bash
# HF Jobs (h200x4, halo:hopper-1.3.0):
#   Provider-Selected Official Long-Context Benchmarks in True Multi-Block 13L-NoPE Splice Mode:
#     1. AA-LCR (ArtificialAnalysis/AA-LCR, 100 ~100K multi-doc Qs / 30 doc sets) — Meta Base High: 80.0%
#     2. BEAM-128K (Mohammadta/BEAM split=100K, 400 Qs / 20 128K convos)         — Meta Base High: 65.1%
#
# Encodes each ~100K document set / conversation ONCE into 13L-NoPE KV (~1.3 GB) and reuses it across
# ALL questions for that set (AA-LCR ~3.3x reuse, BEAM-128K 20x reuse!) with ZERO re-prefill!
set -euo pipefail

TAG="${1:-v12_gold_c250}"
LORA_REPO="${2:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${3:-checkpoint-250}"

export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval
CAND_DIR="/tmp/cand"
BASE_DIR="/tmp/base"
OUT_BUCKET="/mnt/halo/evals/${TAG}/provider_splice"
EXTRACT_DIR="/tmp/aa_lcr_text"
mkdir -p "$OUT_BUCKET" "$EXTRACT_DIR"

pip install -q datasets 2>/dev/null || true

echo "=== [1/4] Download pinned Muse-Glimmer-30B + LoRA & merge bit-exact BF16 ==="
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

echo "=== [2/4] Pre-download AA-LCR & BEAM 100K once ==="
python3 -u - "$EXTRACT_DIR" << 'PY'
import pathlib, sys, zipfile
from huggingface_hub import hf_hub_download
from datasets import load_dataset
ex = pathlib.Path(sys.argv[1])
hf_hub_download("ArtificialAnalysis/AA-LCR", "AA-LCR_Dataset.csv", repo_type="dataset")
zp = hf_hub_download("ArtificialAnalysis/AA-LCR", "extracted_text/AA-LCR_extracted-text.zip", repo_type="dataset")
with zipfile.ZipFile(zp, "r") as zf:
    zf.extractall(ex)
(ex / ".extracted_ok").write_text("ok")
ds = load_dataset("Mohammadta/BEAM", split="100K")
print(f"AA-LCR extracted to {ex} & BEAM 100K cached ({len(ds)} conversations)", flush=True)
PY

echo "=== [3/4] Run AA-LCR (100 Qs / 30 ~100K doc sets, 4x H200, 13L-NoPE Multi-Block Splice) ==="
PIDS=()
for G in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$G python3 -u /mnt/halo/repo/scripts/eval/eval_longctx_provider_splice.py \
    --suite aa_lcr \
    --model-path "$CAND_DIR" \
    --model-tag "$TAG" \
    --shard-idx $G --num-shards 4 \
    --block-tokens 1536 --max-ctx-tokens 122000 \
    --encode-batch-size 8 --decode-batch-size 8 \
    --max-new-tokens 6144 \
    --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 \
    --extract-dir "$EXTRACT_DIR" \
    --out-jsonl "${OUT_BUCKET}/aa_lcr_${TAG}_s${G}.jsonl" &
  PIDS+=($!)
done
for P in "${PIDS[@]}"; do
  wait "$P"
done

echo "=== [4/4] Run BEAM-128K (400 Qs / 20 128K convos, 4x H200, 13L-NoPE Multi-Block Splice) ==="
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

echo "=== ALL LONG-CONTEXT PROVIDER BENCHMARKS COMPLETE ==="
ls -lh "$OUT_BUCKET"

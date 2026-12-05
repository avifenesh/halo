#!/usr/bin/env bash
# HF Jobs (rtx-pro-6000x4, halo:blackwell-1.3.0):
#   Evaluates Stock DFlash vs Co-Adapted Splice-Aware DFlash on v12_gold_c250 (n=100 held-out real Wiki, 10 lossless checks)
#   in parallel on GPU 0 (Stock) and GPU 1 (Co-Adapted) -> ~6 min total!
set -euo pipefail

TAG="${1:-v12_gold_c250}"
LORA_REPO="${2:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${3:-checkpoint-250}"
DFLASH_COADAPTED="/mnt/halo/models/dflash_v12_c250_final"
MODEL_DIR="/tmp/cand"
OUT_LOCAL="/tmp/dflash_eval"
OUT_BUCKET="/mnt/halo/evals/${TAG}"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET"

export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval

python3 -u - "$LORA_REPO" "$LORA_SUBDIR" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
lora_repo, subdir = sys.argv[1], sys.argv[2]
t0 = time.perf_counter()
snapshot_download("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", local_dir="/tmp/base")
print(f"[xet] Base ready in {time.perf_counter()-t0:.1f}s", flush=True)
t1 = time.perf_counter()
snapshot_download("meta-models/Muse-Glimmer-30B-assistant", local_dir="/tmp/dflash_stock")
print(f"[xet] Stock DFlash ready in {time.perf_counter()-t1:.1f}s", flush=True)
t2 = time.perf_counter()
snapshot_download(lora_repo, local_dir="/tmp/lora", allow_patterns=[f"{subdir}/*"])
print(f"[xet] LoRA ready in {time.perf_counter()-t2:.1f}s", flush=True)
PY

python3 -u /mnt/halo/repo/scripts/hf/merge_lora_to_bf16.py \
  --base-dir /tmp/base \
  --lora-dir "/tmp/lora/${LORA_SUBDIR}" \
  --out-dir "$MODEL_DIR" \
  --delete-base

cp -r "$DFLASH_COADAPTED" /tmp/dflash_coadapted
export HF_HUB_OFFLINE=1

echo "=== Running Stock DFlash (GPU 0) vs Co-Adapted DFlash (GPU 1) on n=100 held-out real Wiki ==="
CUDA_VISIBLE_DEVICES=0 python3 -u /mnt/halo/repo/scripts/eval/eval_dflash_splicemem.py \
  --model-path "$MODEL_DIR" \
  --dflash-path /tmp/dflash_stock \
  --data /mnt/halo/data/heldout_real.jsonl \
  --max-items 100 --max-new-tokens 256 --verify-lossless 10 \
  --out "${OUT_LOCAL}/dflash_eval_${TAG}_stock_n100.json" > "${OUT_LOCAL}/stock.log" 2>&1 &
p0=$!

CUDA_VISIBLE_DEVICES=1 python3 -u /mnt/halo/repo/scripts/eval/eval_dflash_splicemem.py \
  --model-path "$MODEL_DIR" \
  --dflash-path /tmp/dflash_coadapted \
  --data /mnt/halo/data/heldout_real.jsonl \
  --max-items 100 --max-new-tokens 256 --verify-lossless 10 \
  --out "${OUT_LOCAL}/dflash_eval_${TAG}_coadapted_n100.json" > "${OUT_LOCAL}/coadapted.log" 2>&1 &
p1=$!

wait "$p0"
wait "$p1"

cp -f "${OUT_LOCAL}/dflash_eval_${TAG}_stock_n100.json" "${OUT_BUCKET}/"
cp -f "${OUT_LOCAL}/dflash_eval_${TAG}_coadapted_n100.json" "${OUT_BUCKET}/"

python3 - "$OUT_LOCAL" "$TAG" << 'PY'
import json, pathlib, sys
d, tag = pathlib.Path(sys.argv[1]), sys.argv[2]
for kind in ("stock", "coadapted"):
    s = json.loads((d / f"dflash_eval_{tag}_{kind}_n100.json").read_text())["summary"]
    print(f"=== {kind.upper()} DFLASH (n=100) ===", json.dumps(s, indent=2), flush=True)
PY

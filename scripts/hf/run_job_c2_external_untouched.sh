#!/usr/bin/env bash
# HF Jobs C2 (rtx-pro-6000x4, halo:blackwell-1.3.0):
#   100% STRICTLY UNTOUCHED External Published Benchmarks (Base + Cand paired!):
#     1. THUDM/LongBench hotpotqa (n=200) — Base & Cand
#     2. THUDM/LongBench multifieldqa_en (n=150) — Base & Cand
# Downloads public pinned Muse-Glimmer-30B via Xet (~17s) + tiny private LoRA (~1.5s) and
# performs bit-exact FP32 GPU merge into /tmp/cand while keeping /tmp/base intact!
set -euo pipefail

TAG="${1:-v12_gold}"
LORA_REPO="${2:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${3:-}"  # e.g. checkpoint-200 or soup_200_250; empty => download LORA_REPO as merged model
CAND_DIR="/tmp/cand"
BASE_DIR="/tmp/base"
export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval

OUT_LOCAL="/tmp/eval_c2"
OUT_BUCKET="/mnt/halo/evals/${TAG}"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET" /tmp/ext

python3 -u - "$LORA_REPO" "$LORA_SUBDIR" "$CAND_DIR" "$BASE_DIR" << 'PY'
import pathlib, sys, time, zipfile
from huggingface_hub import hf_hub_download, snapshot_download
lora_repo, subdir, cand_dir, base_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
t0 = time.perf_counter()
print("[xet] Downloading pinned meta-models/Muse-Glimmer-30B -> /tmp/base...", flush=True)
snapshot_download(
    "meta-models/Muse-Glimmer-30B",
    revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
    local_dir=base_dir,
)
print(f"[xet] Base ready in {time.perf_counter()-t0:.1f}s", flush=True)
t1 = time.perf_counter()
if subdir:
    snapshot_download(lora_repo, local_dir="/tmp/lora", allow_patterns=[f"{subdir}/*"])
    print(f"[xet] LoRA {lora_repo}/{subdir} ready in {time.perf_counter()-t1:.1f}s", flush=True)
else:
    snapshot_download(lora_repo, local_dir=cand_dir)
    print(f"[xet] Cand ready in {time.perf_counter()-t1:.1f}s", flush=True)
ext = pathlib.Path("/tmp/ext")
z = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
zipfile.ZipFile(z).extractall(ext)
print("LongBench v1 ready in /tmp/ext/data", flush=True)
PY

if [[ -n "$LORA_SUBDIR" ]]; then
  python3 -u /mnt/halo/repo/scripts/hf/merge_lora_to_bf16.py \
    --base-dir "$BASE_DIR" \
    --lora-dir "/tmp/lora/${LORA_SUBDIR}" \
    --out-dir "$CAND_DIR"
fi
df -h /tmp || true
export HF_HUB_OFFLINE=1

run_lb1() {
  local ds="$1"
  local label="$2"
  local mdir="$3"
  local arms="$4"
  echo "=== [Job C2] LongBench ${ds} (${label}, arms=${arms}, 4 GPUs) ==="
  local PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_longbench_external.py \
      --suite lb1 --dataset "$ds" --data "/tmp/ext/data/${ds}.jsonl" \
      --model-path "$mdir" \
      --arms "$arms" \
      --k1 4 --k2 4 --bridge-tokens 64 --max-new-tokens 192 --encode-batch-size 8 \
      --shard-idx "$g" --num-shards 4 \
      --out "${OUT_LOCAL}/lb1_${ds}_${label}_shard${g}.json" > "${OUT_LOCAL}/lb1_${ds}_${label}_shard${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  python3 -u /mnt/halo/repo/scripts/eval/eval_longbench_external.py \
    --merge-shards "${OUT_LOCAL}/lb1_${ds}_${label}_shard0.json" "${OUT_LOCAL}/lb1_${ds}_${label}_shard1.json" \
                   "${OUT_LOCAL}/lb1_${ds}_${label}_shard2.json" "${OUT_LOCAL}/lb1_${ds}_${label}_shard3.json" \
    --out "${OUT_LOCAL}/lb1_${ds}_${label}.json"
  cp -f "${OUT_LOCAL}/lb1_${ds}_${label}.json" "${OUT_BUCKET}/"
}

ARMS_CAND="full,splice_all,bm25_k8_full,zoom_k8_full,zoom_k8_splice"
ARMS_BASE="full,splice_all,bm25_k8_full"

run_lb1 hotpotqa "$TAG" "$CAND_DIR" "$ARMS_CAND"
run_lb1 hotpotqa base "$BASE_DIR" "$ARMS_BASE"
run_lb1 multifieldqa_en "$TAG" "$CAND_DIR" "$ARMS_CAND"
run_lb1 multifieldqa_en base "$BASE_DIR" "$ARMS_BASE"

echo "=== [Job C2: ${TAG}] ALL UNTOUCHED EXTERNAL BENCHMARKS COMPLETE -> ${OUT_BUCKET} ==="
ls -lh "$OUT_BUCKET"

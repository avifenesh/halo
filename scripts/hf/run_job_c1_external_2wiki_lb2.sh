#!/usr/bin/env bash
# HF Jobs C1 (rtx-pro-6000x4, halo:blackwell-1.3.0):
#   1. External THUDM/LongBench 2wikimqa (n=200, all 7 competitive arms) on cand
#   2. External THUDM/LongBench-v2 Multi-Doc 32K-128K (n=56, no-CoT direct-answer MCQ, all 6 arms) on cand
# Downloads public pinned Muse-Glimmer-30B via Xet (~17s) + tiny private LoRA (~1.5s) and
# performs bit-exact FP32 GPU merge into /tmp/cand (zero private 60GB repo needed!).
set -euo pipefail

TAG="${1:-v12_gold}"
LORA_REPO="${2:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${3:-}"  # e.g. checkpoint-200 or soup_200_250; empty => download LORA_REPO as merged model
MODEL_DIR="/tmp/cand"
export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval

OUT_LOCAL="/tmp/eval_c1"
OUT_BUCKET="/mnt/halo/evals/${TAG}"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET" /tmp/ext

python3 -u - "$LORA_REPO" "$LORA_SUBDIR" "$MODEL_DIR" << 'PY'
import pathlib, shutil, sys, time, zipfile
from huggingface_hub import hf_hub_download, snapshot_download
lora_repo, subdir, model_dir = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = time.perf_counter()
if subdir:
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
else:
    snapshot_download(lora_repo, local_dir=model_dir)
    print(f"[xet] Cand ready in {time.perf_counter()-t0:.1f}s", flush=True)
ext = pathlib.Path("/tmp/ext")
z = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
zipfile.ZipFile(z).extractall(ext)
v2 = hf_hub_download("THUDM/LongBench-v2", "data.json", repo_type="dataset")
shutil.copy2(v2, ext / "longbench_v2.json")
print("External LongBench v1/v2 ready in /tmp/ext", flush=True)
PY

if [[ -n "$LORA_SUBDIR" ]]; then
  python3 -u /mnt/halo/repo/scripts/hf/merge_lora_to_bf16.py \
    --base-dir /tmp/base \
    --lora-dir "/tmp/lora/${LORA_SUBDIR}" \
    --out-dir "$MODEL_DIR" \
    --delete-base
fi
df -h /tmp || true
export HF_HUB_OFFLINE=1

# 1. THUDM/LongBench 2wikimqa (n=200, all 7 arms)
echo "=== [Job C1] LongBench 2wikimqa (n=200, 7 arms, 4 GPUs) ==="
PIDS=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_longbench_external.py \
    --suite lb1 --dataset 2wikimqa --data /tmp/ext/data/2wikimqa.jsonl \
    --model-path "$MODEL_DIR" \
    --arms full,splice_all,splice_52l_rope,trunc_k8_full,bm25_k8_full,zoom_k8_full,zoom_k8_splice \
    --k1 4 --k2 4 --bridge-tokens 64 --max-new-tokens 192 --encode-batch-size 8 \
    --shard-idx "$g" --num-shards 4 \
    --out "${OUT_LOCAL}/lb1_2wikimqa_shard${g}.json" > "${OUT_LOCAL}/lb1_2wikimqa_shard${g}.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
python3 -u /mnt/halo/repo/scripts/eval/eval_longbench_external.py \
  --merge-shards "${OUT_LOCAL}/lb1_2wikimqa_shard0.json" "${OUT_LOCAL}/lb1_2wikimqa_shard1.json" \
                 "${OUT_LOCAL}/lb1_2wikimqa_shard2.json" "${OUT_LOCAL}/lb1_2wikimqa_shard3.json" \
  --out "${OUT_LOCAL}/lb1_2wikimqa_${TAG}.json"
cp -f "${OUT_LOCAL}/lb1_2wikimqa_${TAG}.json" "${OUT_BUCKET}/"

# 2. THUDM/LongBench-v2 Multi-Doc (32K-128K, n=56, no-CoT direct-answer MCQ, 6 arms)
echo "=== [Job C1] LongBench-v2 Multi-Doc (n=56, no-CoT, 6 arms, 4 GPUs) ==="
PIDS=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_longbench_external.py \
    --suite lb2 --dataset longbench_v2_multidoc --domain "Multi-Document QA" \
    --min-tokens 32768 --max-tokens 131072 --data /tmp/ext/longbench_v2.json \
    --model-path "$MODEL_DIR" \
    --arms full,trunc_k8_full,bm25_k8_full,zoom_k8_full,zoom_k8_splice,splice_all \
    --k1 4 --k2 4 --bridge-tokens 64 --max-new-tokens 16 --encode-batch-size 4 \
    --shard-idx "$g" --num-shards 4 \
    --out "${OUT_LOCAL}/lb2_multidoc_shard${g}.json" > "${OUT_LOCAL}/lb2_multidoc_shard${g}.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
python3 -u /mnt/halo/repo/scripts/eval/eval_longbench_external.py \
  --merge-shards "${OUT_LOCAL}/lb2_multidoc_shard0.json" "${OUT_LOCAL}/lb2_multidoc_shard1.json" \
                 "${OUT_LOCAL}/lb2_multidoc_shard2.json" "${OUT_LOCAL}/lb2_multidoc_shard3.json" \
  --out "${OUT_LOCAL}/lb2_multidoc_${TAG}_nocot.json"
cp -f "${OUT_LOCAL}/lb2_multidoc_${TAG}_nocot.json" "${OUT_BUCKET}/"

echo "=== [Job C1: ${TAG}] COMPLETE -> ${OUT_BUCKET} ==="
ls -lh "$OUT_BUCKET"

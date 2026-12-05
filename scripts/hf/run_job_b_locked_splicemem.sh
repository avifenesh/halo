#!/usr/bin/env bash
# HF Jobs B (rtx-pro-6000x4, halo:blackwell-1.3.0):
#   1. Locked ho250 3-Seed (17, 42, 137) — 4-GPU sharded + merged
#   2. AdvKV-120 100%-OOD — 4-GPU sharded + merged
#   3. Unseen-64 (32K-128K) — 4-GPU sharded + merged
#   4. 39K-158K Splice-Zoom (32 items)
# Downloads public pinned Muse-Glimmer-30B via Xet (~17s) + tiny private LoRA (~1.5s) and
# performs bit-exact FP32 GPU merge into /tmp/cand (zero private 60GB repo needed!).
set -euo pipefail

TAG="${1:-v12_gold}"
LORA_REPO="${2:-Avifenesh/splicemem-v12-gold-loras-private}"
LORA_SUBDIR="${3:-}"  # e.g. checkpoint-200 or soup_200_250; empty => download LORA_REPO as merged model
MODEL_DIR="/tmp/cand"
export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval

OUT_LOCAL="/tmp/eval_b"
OUT_BUCKET="/mnt/halo/evals/${TAG}"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET"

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

export HF_HUB_OFFLINE=1

# 1. Locked ho250 3-seed (17, 42, 137)
for seed in 17 42 137; do
  echo "=== [Job B] ho250 seed=${seed} (4 GPUs) ==="
  PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_splicemem_benchmark.py \
      --data /mnt/halo/data/heldout_real.jsonl \
      --model-path "$MODEL_DIR" --revision "" \
      --shard-idx "$g" --num-shards 4 \
      --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed "$seed" \
      --out "${OUT_LOCAL}/ho250_s${seed}_shard${g}.json" > "${OUT_LOCAL}/ho250_s${seed}_shard${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  python3 -u /mnt/halo/repo/scripts/eval/eval_splicemem_benchmark.py \
    --merge-shards "${OUT_LOCAL}/ho250_s${seed}_shard0.json" "${OUT_LOCAL}/ho250_s${seed}_shard1.json" \
                   "${OUT_LOCAL}/ho250_s${seed}_shard2.json" "${OUT_LOCAL}/ho250_s${seed}_shard3.json" \
    --out "${OUT_LOCAL}/splicemem_ho250_${TAG}_seed${seed}.json"
  cp -f "${OUT_LOCAL}/splicemem_ho250_${TAG}_seed${seed}.json" "${OUT_BUCKET}/"
done

# 2. AdvKV-120 (4 GPUs)
echo "=== [Job B] AdvKV-120 (4 GPUs) ==="
PIDS=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_splicemem_adversarial_kv.py \
    --model-path "$MODEL_DIR" --revision "" \
    --per-probe 20 --max-new-tokens 256 --seed 9901 \
    --shard-idx "$g" --num-shards 4 \
    --out "${OUT_LOCAL}/advkv_shard${g}.json" > "${OUT_LOCAL}/advkv_shard${g}.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done

python3 - "$OUT_LOCAL" "$TAG" "$MODEL_DIR" << 'PY'
import json, pathlib, sys
out_dir, tag, mp = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
results = []
for g in range(4):
    d = json.loads((out_dir / f"advkv_shard{g}.json").read_text())
    results.extend(d["results"])
results.sort(key=lambda r: (r["probe"], r["id"]))
by_probe = {}
for p_name in sorted({r["probe"] for r in results}):
    sub = [r for r in results if r["probe"] == p_name]
    n = len(sub)
    f_acc = round(100.0 * sum(r["ok_full"] for r in sub) / max(1, n), 2)
    s_acc = round(100.0 * sum(r["ok_splice"] for r in sub) / max(1, n), 2)
    e = {"n": n, "full_acc": f_acc, "splice_acc": s_acc, "gap_pp": round(f_acc - s_acc, 2)}
    if p_name == "adversarial_4perm_collision_agg":
        e["splice_all4_perm_acc"] = round(100.0 * sum(r["ok_splice_all4_perms"] for r in sub) / max(1, n), 2)
    if p_name == "dynamic_kv_hotswap_and_eviction":
        e["avg_mut_full_ms"] = round(sum(r["mut_full_ms"] for r in sub) / max(1, n), 1)
        e["avg_mut_splice_ms"] = round(sum(r["mut_splice_ms"] for r in sub) / max(1, n), 1)
        e["mut_speedup_x"] = round(e["avg_mut_full_ms"] / max(0.1, e["avg_mut_splice_ms"]), 1)
    by_probe[p_name] = e
n_all = max(1, len(results))
summary = {
    "model_path": mp, "n_items": len(results),
    "full_acc": round(100.0 * sum(r["ok_full"] for r in results) / n_all, 2),
    "splice_acc": round(100.0 * sum(r["ok_splice"] for r in results) / n_all, 2),
    "gap_pp": round(100.0 * (sum(r["ok_full"] for r in results) - sum(r["ok_splice"] for r in results)) / n_all, 2),
    "by_probe": by_probe,
}
out_p = out_dir / f"adv_kv_{tag}.json"
out_p.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n")
print("=== MERGED ADVKV-120 ===", json.dumps(summary, indent=2), flush=True)
PY
cp -f "${OUT_LOCAL}/adv_kv_${TAG}.json" "${OUT_BUCKET}/"

# 3. Unseen-64 (32K-128K, 4 GPUs)
echo "=== [Job B] Unseen-64 (32K-128K, 4 GPUs) ==="
PIDS=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_temporal_zoom_diagnostic.py \
    --mode unseen64 --model-path "$MODEL_DIR" --revision "" \
    --target-lengths 32768,65536,98304,131072 --n-per-length 16 \
    --k1 4 --k2 4 --bridge-tokens 64 --max-new-tokens 384 --encode-batch-size 8 --seed 77709 \
    --shard-idx "$g" --num-shards 4 \
    --out "${OUT_LOCAL}/unseen64_shard${g}.json" > "${OUT_LOCAL}/unseen64_shard${g}.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done

python3 - "$OUT_LOCAL" "$TAG" << 'PY'
import json, math, pathlib, sys
def wilson_ci(k, n, z=1.96):
    if n == 0: return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    hw = (z / den) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100.0 * max(0.0, cen - hw), 2), round(100.0 * min(1.0, cen + hw), 2)]

out_dir, tag = pathlib.Path(sys.argv[1]), sys.argv[2]
rows = []
for g in range(4):
    rows.extend(json.loads((out_dir / f"unseen64_shard{g}.json").read_text())["items"])
rows.sort(key=lambda r: (r["target_tokens"], r["id"]))
n = max(1, len(rows))
zs = sum(r["zoom_splice_ok"] for r in rows)
zf = sum(r["zoom_full_ok"] for r in rows)
bf = sum(r["bm25_full_ok"] for r in rows)
summary = {
    "n": len(rows),
    "zoom_splice_acc": round(100.0 * zs / n, 2),
    "zoom_splice_wilson_95ci": wilson_ci(zs, len(rows)),
    "zoom_full_acc": round(100.0 * zf / n, 2),
    "bm25_full_acc": round(100.0 * bf / n, 2),
    "bm25_full_wilson_95ci": wilson_ci(bf, len(rows)),
    "perm_agree_pct": round(100.0 * sum(r["perm_same"] for r in rows) / n, 2),
    "avg_zoom_evidence_recall": round(100.0 * sum(r["zoom_evidence_recall"] for r in rows) / n, 1),
    "avg_bm25_evidence_recall": round(100.0 * sum(r["bm25_evidence_recall"] for r in rows) / n, 1),
}
out_p = out_dir / f"unseen64_longctx_{tag}.json"
out_p.write_text(json.dumps({"summary": summary, "items": rows}, indent=2) + "\n")
print("=== MERGED UNSEEN-64 ===", json.dumps(summary, indent=2), flush=True)
PY
cp -f "${OUT_LOCAL}/unseen64_longctx_${TAG}.json" "${OUT_BUCKET}/"

# 4. 39K-158K Splice-Zoom (32 items)
echo "=== [Job B] 39K-158K Splice-Zoom (32 items) ==="
CUDA_VISIBLE_DEVICES=0 python3 -u /mnt/halo/repo/scripts/eval/eval_splice_zoom.py \
  --mode longctx --model-path "$MODEL_DIR" --revision "" \
  --target-lengths 32768,65536,98304,131072 --n-per-length 8 \
  --k1 4 --k2 4 --bridge-tokens 64 --max-new-tokens 384 --encode-batch-size 8 --seed 2026 \
  --out "${OUT_LOCAL}/splice_zoom_fused_158k_${TAG}.json"
cp -f "${OUT_LOCAL}/splice_zoom_fused_158k_${TAG}.json" "${OUT_BUCKET}/"

echo "=== [Job B: ${TAG}] ALL COMPLETE -> ${OUT_BUCKET} ==="
ls -lh "$OUT_BUCKET"

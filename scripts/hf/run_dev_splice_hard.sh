#!/usr/bin/env bash
# Fast 4-GPU Eval of `dev_splice_hard_60.jsonl` (60 ultra-hard colliding-attr + 3-hop + 1-Hamming verbatim items)
# Evaluates BOTH Base Muse-Glimmer-30B AND any LoRA checkpoints from private HF repo (Full vs Splice-A vs Splice-B)!
# Uses 1.04 GB/s Xet local NVMe download -> ~3 min per model on rtx-pro-6000x4!
set -euo pipefail

TARGETS="${1:-base,checkpoint-250,checkpoint-350}"
LORA_REPO="${2:-Avifenesh/splicemem-v10-wonder-loras-private}"
OUT_TAG="${3:-v10_dev_splice_hard}"
export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval

OUT_LOCAL="/tmp/dsh_out"
OUT_BUCKET="/mnt/halo/evals/${OUT_TAG}"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET"

python3 -u - "$LORA_REPO" "$TARGETS" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
t0 = time.perf_counter()
lora_repo, raw = sys.argv[1], [t.strip() for t in sys.argv[2].split(",") if t.strip()]
snapshot_download("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", local_dir="/tmp/base")
print(f"[xet] Base ready in {time.perf_counter()-t0:.1f}s", flush=True)
loras = [t for t in raw if t != "base"]
if loras:
    t1 = time.perf_counter()
    snapshot_download(lora_repo, local_dir="/tmp/loras", allow_patterns=[f"{c}/*" for c in loras])
    print(f"[xet] LoRAs {loras} ready in {time.perf_counter()-t1:.1f}s", flush=True)
PY

export HF_HUB_OFFLINE=1
IFS=',' read -r -a T_ARR <<< "$TARGETS"

for tgt in "${T_ARR[@]}"; do
  echo "=== [Dev-Splice-Hard-60] Evaluating ${tgt} (4 GPUs, greedy, max_new_tokens=256) ==="
  LORA_FLAG=""
  if [[ "$tgt" != "base" ]]; then
    LORA_FLAG="--lora-path /tmp/loras/${tgt}"
  fi
  PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_splicemem_benchmark.py \
      --data /mnt/halo/data/dev_splice_hard_60.jsonl \
      --model-path /tmp/base --revision "" ${LORA_FLAG} \
      --shard-idx "$g" --num-shards 4 \
      --max-new-tokens 256 --temperature 0.0 --seed 17 \
      --out "${OUT_LOCAL}/dsh_${tgt}_shard${g}.json" > "${OUT_LOCAL}/dsh_${tgt}_shard${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  python3 -u /mnt/halo/repo/scripts/eval/eval_splicemem_benchmark.py \
    --merge-shards "${OUT_LOCAL}/dsh_${tgt}_shard0.json" "${OUT_LOCAL}/dsh_${tgt}_shard1.json" \
                   "${OUT_LOCAL}/dsh_${tgt}_shard2.json" "${OUT_LOCAL}/dsh_${tgt}_shard3.json" \
    --out "${OUT_LOCAL}/dsh60_${tgt}.json"
  cp -f "${OUT_LOCAL}/dsh60_${tgt}.json" "${OUT_BUCKET}/"
done

python3 - "$OUT_LOCAL" "$TARGETS" << 'PY'
import json, pathlib, sys
out_dir = pathlib.Path(sys.argv[1])
targets = [t.strip() for t in sys.argv[2].split(",") if t.strip()]
print("\n=== DEV-SPLICE-HARD-60 SUMMARY (Full vs Splice-A vs Splice-B) ===")
print(f"{'Target':16s} | {'Full':>7s} | {'SplA':>7s} | {'SplB':>7s} | {'Gap':>7s} | {'Perm':>6s} | {'Attr(F/S)':>12s} | {'3Hop(F/S)':>12s} | {'Verb(F/S)':>12s}")
print("-" * 108)
for t in targets:
    s = json.loads((out_dir / f"dsh60_{t}.json").read_text())["summary"]
    bp = s["by_pillar"]
    a = bp["colliding_attr_binding"]
    h = bp["hard_3hop_chain"]
    v = bp["verbatim_hamming1_token"]
    print(
        f"{t:16s} | {s['full_acc']:6.2f}% | {s['splice_acc']:6.2f}% | {s['splice_rev_acc']:6.2f}% | "
        f"{s['gap_pp']:+6.2f} | {s['perm_agree_pct']:5.1f}% | "
        f"{a['full_acc']:5.1f}/{a['splice_acc']:5.1f}% | {h['full_acc']:5.1f}/{h['splice_acc']:5.1f}% | {v['full_acc']:5.1f}/{v['splice_acc']:5.1f}%"
    )
PY

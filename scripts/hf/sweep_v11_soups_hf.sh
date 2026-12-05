#!/usr/bin/env bash
# Fast 4-GPU HF Jobs (rtx-pro-6000x4) Sweep of 4 Mode-Connected v11+v10 Soups on:
#   1. Dev-Splice-Hard-60 (Full vs Splice-A vs Splice-B, greedy) — ~6 min total!
#   2. Dev-MultiFormat-80 (WITH --include-full!) — ~12 min total!
set -euo pipefail

export HF_HOME=/tmp/hf_cache
export PYTHONPATH=/mnt/halo/repo:/mnt/halo/repo/scripts/eval

OUT_LOCAL="/tmp/soup_hf"
OUT_BUCKET="/mnt/halo/evals/v11_soup_sweep"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET"

python3 -u - << 'PY'
import time
from huggingface_hub import snapshot_download
t0 = time.perf_counter()
snapshot_download("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", local_dir="/tmp/base")
print(f"[xet] Base ready in {time.perf_counter()-t0:.1f}s", flush=True)
t1 = time.perf_counter()
snapshot_download("Avifenesh/splicemem-v11-soups-private", local_dir="/tmp/soups")
print(f"[xet] Soups ready in {time.perf_counter()-t1:.1f}s", flush=True)
PY

export HF_HUB_OFFLINE=1
SOUPS=(
  "soup_v11c250_50_v10c350_50"
  "soup_v11c250_65_v10c350_35"
  "soup_v11c300_50_v10c200_50"
  "soup_v11c250_40_v10c200_30_v10c350_30"
)

echo "=== [HF 1/2] Dev-Splice-Hard-60 (4 soups in parallel across 4 GPUs!) ==="
PIDS=()
for g in 0 1 2 3; do
  name="${SOUPS[$g]}"
  CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_splicemem_benchmark.py \
    --data /mnt/halo/data/dev_splice_hard_60.jsonl \
    --model-path /tmp/base --revision "" --lora-path "/tmp/soups/${name}" \
    --max-new-tokens 256 --temperature 0.0 --seed 17 \
    --out "${OUT_LOCAL}/dsh60_${name}.json" > "${OUT_LOCAL}/dsh60_${name}.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
cp -f "${OUT_LOCAL}"/dsh60_*.json "${OUT_BUCKET}/"

python3 - "$OUT_LOCAL" << 'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
print("\n=== SOUP DEV-SPLICE-HARD-60 ===")
for p in sorted(d.glob("dsh60_soup_*.json")):
    s = json.loads(p.read_text())["summary"]
    bp = s["by_pillar"]
    print(f"{p.stem:44s} | Full={s['full_acc']:6.2f}% SplA={s['splice_acc']:6.2f}% SplB={s['splice_rev_acc']:6.2f}% Perm={s['perm_agree_pct']:5.1f}% | Attr={bp['colliding_attr_binding']['splice_acc']:5.1f}% 3Hop={bp['hard_3hop_chain']['splice_acc']:5.1f}% Verb={bp['verbatim_hamming1_token']['splice_acc']:5.1f}%")
PY

echo "=== [HF 2/2] Dev-MultiFormat-80 WITH --include-full (4 soups in parallel across 4 GPUs!) ==="
PIDS=()
for g in 0 1 2 3; do
  name="${SOUPS[$g]}"
  CUDA_VISIBLE_DEVICES=$g python3 -u /mnt/halo/repo/scripts/eval/eval_dev_multiformat.py \
    --data /mnt/halo/data/dev_multiformat_80.jsonl \
    --model-path /tmp/base --lora-path "/tmp/soups/${name}" --max-new-tokens 192 --include-full \
    --out "${OUT_LOCAL}/devmf80_${name}.json" > "${OUT_LOCAL}/devmf80_${name}.log" 2>&1 &
  PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p"; done
cp -f "${OUT_LOCAL}"/devmf80_*.json "${OUT_BUCKET}/"

python3 - "$OUT_LOCAL" << 'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
print("\n=== SOUP DEV-MULTIFORMAT-80 (FULL VS SPLICE) ===")
for p in sorted(d.glob("devmf80_soup_*.json")):
    s = json.loads(p.read_text())["summary"]
    gap = s["splice_f1_a"] - s["full_f1"]
    print(f"{p.stem:46s} | Full={s['full_f1']:6.2f}% SplA={s['splice_f1_a']:6.2f}% SplB={s['splice_f1_b']:6.2f}% Gap={gap:+6.2f} Perm={s['perm_agree_pct']:5.1f}% Cap={s['hit_cap_pct_a']:4.1f}% Tok={s['avg_tok_a']:5.1f}")
PY

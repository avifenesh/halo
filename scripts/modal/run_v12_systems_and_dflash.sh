#!/usr/bin/env bash
# Modal B200:4 Pipeline for SpliceMem-v12-Gold checkpoint-250:
#   Stage 1 (~50s, GPU 0): Bit-exact VLM-safe FP32->BF16 LoRA merge to /mnt/halo/models/muse-glimmer-30b-splicemem-v12-c250
#   Stage 2 (~14m, 4xB200 DDP): Co-Adapt Splice-Aware DFlash (400 steps, bs=16, splice_prob=0.65)
#   Stage 3 (~8m, 4 GPUs parallel):
#     - GPU 0: Stock DFlash eval on v12-c250 (n=100 held-out real Wiki, 10 lossless checks)
#     - GPU 1: Co-Adapted DFlash eval on v12-c250 (n=100 held-out real Wiki, 10 lossless checks)
#     - GPU 2: Amortized Systems Frontier (32K/64K/128K, Q=1..64, B=1,8,16,24,32 + Co-Adapted DFlash)
#     - GPU 3: Clean-Room Anonymous Judge Verification (HF_TOKEN="", CPU + 6 CUDA tests + 1-GPU Invariants)
set -euo pipefail

export HF_HOME=/mnt/halo/hf
export HF_HUB_OFFLINE=1
export PYTHONPATH=/work:/work/scripts/eval:/work/scripts/training
export TOKENIZERS_PARALLELISM=false

BASE="/mnt/halo/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
DFLASH_STOCK="$(ls -d /mnt/halo/hf/hub/models--meta-models--Muse-Glimmer-30B-assistant/snapshots/* | head -n 1)"
LORA_DIR="/mnt/halo/runs/splicemem_v12_gold_fsdp2/checkpoint-250"
MERGED_DIR="/mnt/halo/models/muse-glimmer-30b-splicemem-v12-c250"
DFLASH_OUT="/mnt/halo/runs/dflash_v12_c250"
OUT_DIR="/mnt/halo/evals/v12_gold_c250"
mkdir -p "$OUT_DIR" "$DFLASH_OUT"

echo "=== [Stage 1/3] Bit-exact VLM-safe FP32->BF16 merge -> ${MERGED_DIR} ==="
if [[ ! -f "${MERGED_DIR}/config.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 python3 -u /work/scripts/hf/merge_lora_to_bf16.py \
    --base-dir "$BASE" \
    --lora-dir "$LORA_DIR" \
    --out-dir "$MERGED_DIR"
else
  echo "Merged checkpoint already present at ${MERGED_DIR}"
fi

echo "=== [Stage 2/3] 4x B200 DDP Co-Adapted Splice-Aware DFlash Training (400 steps) ==="
echo "  DFLASH_STOCK=${DFLASH_STOCK}"
torchrun --nproc_per_node=4 --master_port=29612 /work/scripts/training/train_dflash_splicemem.py \
  --target-model "$MERGED_DIR" \
  --dflash-init "$DFLASH_STOCK" \
  --data /mnt/halo/data/train_v11_hidden_align_halo.jsonl \
  --output-dir "$DFLASH_OUT" \
  --max-steps 400 \
  --grad-accum 4 \
  --anchors-per-row 6 \
  --lr 5e-5 \
  --warmup-steps 20 \
  --splice-prob 0.65 \
  --max-seq-len 6144 \
  --attn-impl splicemem_flex \
  --save-every 200 \
  --seed 2026

echo "=== [Stage 3/3] 4-GPU Parallel DFlash n=100 + Amortized Systems + Clean-Room Judge Verify ==="
CUDA_VISIBLE_DEVICES=0 python3 -u /work/scripts/eval/eval_dflash_splicemem.py \
  --model-path "$MERGED_DIR" \
  --dflash-path "$DFLASH_STOCK" \
  --data /mnt/halo/data/heldout_real.jsonl \
  --max-items 100 --max-new-tokens 256 --verify-lossless 10 \
  --out "${OUT_DIR}/dflash_eval_v12_c250_stock_n100.json" > "${OUT_DIR}/dflash_stock.log" 2>&1 &
p0=$!

CUDA_VISIBLE_DEVICES=1 python3 -u /work/scripts/eval/eval_dflash_splicemem.py \
  --model-path "$MERGED_DIR" \
  --dflash-path "${DFLASH_OUT}/final" \
  --data /mnt/halo/data/heldout_real.jsonl \
  --max-items 100 --max-new-tokens 256 --verify-lossless 10 \
  --out "${OUT_DIR}/dflash_eval_v12_c250_coadapted_n100.json" > "${OUT_DIR}/dflash_coadapted.log" 2>&1 &
p1=$!

CUDA_VISIBLE_DEVICES=2 python3 -u /work/scripts/eval/bench_splicemem_amortized.py \
  --model-path "$MERGED_DIR" \
  --dflash-path "${DFLASH_OUT}/final" \
  --ctx-lengths 32768,65536,131072 --gen-tokens 128 \
  --multi-batches 1,8,16,24,32,48,64 --multi-ctx 65536 --multi-gen 64 \
  --out "${OUT_DIR}/amortized_systems_v12_c250_b200.json" > "${OUT_DIR}/amortized_b200.log" 2>&1 &
p2=$!

(
  cd /work
  CUDA_VISIBLE_DEVICES=3 HF_TOKEN="" bash /work/scripts/eval/run_judge_verify.sh \
    --model-path "$MERGED_DIR" --local-files-only \
    --out "${OUT_DIR}/verify_judge_rerun_v12_c250.json"
) > "${OUT_DIR}/judge_verify.log" 2>&1 &
p3=$!

fail=0
for idx_p in "0:$p0:dflash_stock.log" "1:$p1:dflash_coadapted.log" "2:$p2:amortized_b200.log" "3:$p3:judge_verify.log"; do
  IFS=':' read -r gpu pid logf <<< "$idx_p"
  if wait "$pid"; then
    echo "[GPU ${gpu}] PASSED (${logf})"
  else
    echo "[GPU ${gpu}] FAILED (${logf}) — tail:" >&2
    tail -n 50 "${OUT_DIR}/${logf}" >&2 || true
    fail=1
  fi
done

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

echo "=== ALL MODAL STAGE 1-3 ARTIFACTS COMPLETE -> ${OUT_DIR} ==="
ls -lh "$OUT_DIR"
python3 - << 'PY'
import json, pathlib
out = pathlib.Path("/mnt/halo/evals/v12_gold_c250")
for fn in ["dflash_eval_v12_c250_stock_n100.json", "dflash_eval_v12_c250_coadapted_n100.json", "verify_judge_rerun_v12_c250.json"]:
    p = out / fn
    if p.exists():
        d = json.loads(p.read_text())
        print(f"\n--- {fn} ---")
        print(json.dumps(d.get("summary", d), indent=2))
PY

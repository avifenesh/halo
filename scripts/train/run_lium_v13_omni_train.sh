#!/usr/bin/env bash
# Wave 13: Native Halo 1.3.0 FSDP2 Training + Parallel 8-GPU Zero-Leak Sweep for SpliceMem-v13-Omni
# Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on Lium 8x H200 (`calm-fox-b3`).
set -euo pipefail

REPO_DIR="${1:-/workspace/repo}"
DATA_PATH="${2:-/workspace/data/train_v13_omni_halo.jsonl}"
OUT_DIR="/workspace/runs/splicemem_v13_omni_fsdp2"
SWEEP_DIR="/workspace/out/v13_sweep"
BASE_DIR="/workspace/base"
INIT_DIR="/workspace/init_adapter"
mkdir -p "$OUT_DIR" "$SWEEP_DIR" "$BASE_DIR" "$INIT_DIR"

export HF_HOME=/workspace/hf_cache
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:${REPO_DIR}/scripts/hf"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_DEBUG=WARN

echo "=== [1/5] Download pinned Muse-Glimmer-30B + v12-Gold c250 init adapter ==="
python3 -u - "$BASE_DIR" "$INIT_DIR" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
base_dir, init_dir = sys.argv[1], sys.argv[2]
t0 = time.perf_counter()
# Populate BOTH HF cache (for Halo pinned model_revision) and local BASE_DIR (for fast eval)
snap = snapshot_download("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7")
print(f"[download] Base cached at {snap} in {time.perf_counter()-t0:.1f}s", flush=True)
import os
if os.path.islink(base_dir) or os.path.exists(base_dir):
    if os.path.isdir(base_dir) and not os.path.islink(base_dir):
        os.rmdir(base_dir) if not os.listdir(base_dir) else None
    elif os.path.islink(base_dir):
        os.unlink(base_dir)
if not os.path.exists(base_dir):
    os.symlink(snap, base_dir)
t1 = time.perf_counter()
snapshot_download("Avifenesh/splicemem-v12-gold-loras-private", local_dir=init_dir, allow_patterns=["checkpoint-250/*"])
print(f"[download] v12-Gold c250 init adapter ready in {time.perf_counter()-t1:.1f}s", flush=True)
PY

echo "=== [2/5] Verify training dataset & collator canonical_teacher_order ==="
wc -l "$DATA_PATH"
python3 -u - "$REPO_DIR" "$BASE_DIR" "$DATA_PATH" << 'PY'
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
from transformers import AutoTokenizer
from halo.data.collators.splicemem import SpliceMemSelfDistillCollator
tok = AutoTokenizer.from_pretrained(sys.argv[2], local_files_only=True)
col = SpliceMemSelfDistillCollator(tok, max_length=9216, perm_aug=True, seed=202613)
rows = [json.loads(l) for l in pathlib.Path(sys.argv[3]).open(encoding="utf-8") if l.strip()]
ct_rows = [r for r in rows if r.get("canonical_teacher_order")]
print(f"[verify] total={len(rows)}, canonical_teacher_order={len(ct_rows)}", flush=True)
for r in ct_rows[:3]:
    out = col([r])
    qs = int(out["splicemem_meta"][0, 1:].sum().item())
    st = out["input_ids"][0].tolist()
    te = out["teacher_input_ids"][0].tolist()
    assert len(st) == len(te), (len(st), len(te))
    assert st[qs:] == te[qs:], f"q_start suffix mismatch on {r['id']}"
print("[verify] Collator canonical_teacher_order alignment PASSED!", flush=True)
PY

echo "=== [3/5] Launch Halo 1.3.0 Native FSDP2 Training (8x H200, grad_accum=2 -> bs=16, 300 steps) ==="
cd "$REPO_DIR"
HF_HUB_OFFLINE=1 \
HALO_SPLICEMEM=1 \
HALO_SPLICEMEM_CONCISE_OPD_SCALE=1.0 \
HALO_SPLICEMEM_PERM_AUG=1 \
HALO_SPLICEMEM_ADAPTER_REF_KL=1 \
HALO_SPLICEMEM_HIDDEN_ALIGN_COEF=1.0 \
HALO_SPLICEMEM_HIDDEN_ALIGN_LAYERS=15,27,39 \
HALO_SPLICEMEM_INIT_ADAPTER="${INIT_DIR}/checkpoint-250" \
torchrun --nproc_per_node=8 --master_port=29513 \
  scripts/training/distillation/self_distill.py \
  competition/configs/splicemem_v13_omni_fsdp2.yaml \
  2>&1 | tee "${SWEEP_DIR}/train_v13_omni.log"

echo "=== [4/5] Parallel 5-GPU Zero-Leak Dev-Omni-60 Sweep (c150, c200, c250, c300 + v12-Gold baseline) ==="
CUDA_VISIBLE_DEVICES=0 python3 -u "${REPO_DIR}/scripts/eval/eval_dev_omni_60.py" \
  --model-path "$BASE_DIR" --adapter-path "${OUT_DIR}/checkpoint-150" \
  --out-json "${SWEEP_DIR}/dev_omni_v13_c150.json" > "${SWEEP_DIR}/eval_c150.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 -u "${REPO_DIR}/scripts/eval/eval_dev_omni_60.py" \
  --model-path "$BASE_DIR" --adapter-path "${OUT_DIR}/checkpoint-200" \
  --out-json "${SWEEP_DIR}/dev_omni_v13_c200.json" > "${SWEEP_DIR}/eval_c200.log" 2>&1 &
CUDA_VISIBLE_DEVICES=2 python3 -u "${REPO_DIR}/scripts/eval/eval_dev_omni_60.py" \
  --model-path "$BASE_DIR" --adapter-path "${OUT_DIR}/checkpoint-250" \
  --out-json "${SWEEP_DIR}/dev_omni_v13_c250.json" > "${SWEEP_DIR}/eval_c250.log" 2>&1 &
CUDA_VISIBLE_DEVICES=3 python3 -u "${REPO_DIR}/scripts/eval/eval_dev_omni_60.py" \
  --model-path "$BASE_DIR" --adapter-path "${OUT_DIR}/checkpoint-300" \
  --out-json "${SWEEP_DIR}/dev_omni_v13_c300.json" > "${SWEEP_DIR}/eval_c300.log" 2>&1 &
CUDA_VISIBLE_DEVICES=4 python3 -u "${REPO_DIR}/scripts/eval/eval_dev_omni_60.py" \
  --model-path "$BASE_DIR" --adapter-path "${INIT_DIR}/checkpoint-250" \
  --out-json "${SWEEP_DIR}/dev_omni_v12_c250.json" > "${SWEEP_DIR}/eval_v12.log" 2>&1 &
wait

echo "=== [5/5] Upload ALL checkpoints & sweep scorecards to PRIVATE HF repo ==="
python3 -u - "$OUT_DIR" "$SWEEP_DIR" << 'PY'
import pathlib, sys
from huggingface_hub import HfApi
api = HfApi()
repo_id = "Avifenesh/splicemem-v13-omni-loras-private"
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
out_dir = pathlib.Path(sys.argv[1])
sweep_dir = pathlib.Path(sys.argv[2])
for ck in ("checkpoint-100", "checkpoint-150", "checkpoint-200", "checkpoint-250", "checkpoint-300"):
    p = out_dir / ck
    if p.exists():
        print(f"[upload] Uploading {ck}...", flush=True)
        api.upload_folder(repo_id=repo_id, folder_path=str(p), path_in_repo=ck)
api.upload_folder(repo_id=repo_id, folder_path=str(sweep_dir), path_in_repo="sweep_logs")
print("[upload] ALL checkpoints + sweep_logs uploaded cleanly to private HF repo!", flush=True)
PY
echo "=== WAVE 13 TRAINING + SWEEP COMPLETE ==="

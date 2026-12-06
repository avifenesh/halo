#!/usr/bin/env bash
# Final Publication-Grade 8x H200 Evaluation of Flagship Unified Two-Tier SpliceMem-v12-Gold (c250):
#   - GPUs 0,1: Two-Tier L1-SWA (1792 tok / 2 turns) + L2 13L-NoPE OpenAI server (:40010) -> devdesk SWE-Bench Pro V2 (n=10)
#   - GPUs 2,3,4: FULL AA-LCR (n=100) under Two-Tier Splice-Zoom (top-14 canonical-order 52L SWA, batched B=4, incremental flush)
#   - GPUs 5,6,7: FULL BEAM-128K (8 matched convos = 160 Qs) under Two-Tier Splice-Zoom (top-16 canonical-order 52L SWA, batched B=4)
set -euo pipefail

REPO_DIR="${1:-/workspace/repo}"
OUT_DIR="${2:-/workspace/out/final_zoom}"
ROUTER_PORT="${3:-40010}"
BASE_DIR="/workspace/base"
CAND_DIR="/workspace/cand_v12"
EXTRACT_DIR="/workspace/aa_lcr_text"
mkdir -p "$OUT_DIR" "$EXTRACT_DIR"

export HF_HOME=/workspace/hf_cache
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:${REPO_DIR}/scripts/hf"

echo "=== [1/4] Install eval/server deps ==="
pip install -q datasets fastapi uvicorn httpx 2>/dev/null || true

echo "=== [2/4] Download pinned Muse-Glimmer-30B + v12-Gold c250 LoRA & merge BF16 ==="
if [ ! -f "${CAND_DIR}/config.json" ]; then
  python3 -u - "$BASE_DIR" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
t0 = time.perf_counter()
snapshot_download("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", local_dir=sys.argv[1])
print(f"[download] Base ready in {time.perf_counter()-t0:.1f}s", flush=True)
t1 = time.perf_counter()
snapshot_download("Avifenesh/splicemem-v12-gold-loras-private", local_dir="/workspace/lora", allow_patterns=["checkpoint-250/*"])
print(f"[download] v12-Gold c250 LoRA ready in {time.perf_counter()-t1:.1f}s", flush=True)
PY
  python3 -u "${REPO_DIR}/scripts/hf/merge_lora_to_bf16.py" \
    --base "$BASE_DIR" --lora "/workspace/lora/checkpoint-250" --out "$CAND_DIR"
fi

echo "=== [3/4] Pre-download AA-LCR & BEAM-128K ==="
python3 -u - "$EXTRACT_DIR" << 'PY'
import pathlib, sys, zipfile
from huggingface_hub import hf_hub_download
from datasets import load_dataset
ex = pathlib.Path(sys.argv[1])
hf_hub_download("ArtificialAnalysis/AA-LCR", "AA-LCR_Dataset.csv", repo_type="dataset")
if not (ex / ".extracted_ok").exists():
    zp = hf_hub_download("ArtificialAnalysis/AA-LCR", "extracted_text/AA-LCR_extracted-text.zip", repo_type="dataset")
    with zipfile.ZipFile(zp, "r") as zf:
        zf.extractall(ex)
    (ex / ".extracted_ok").write_text("ok")
ds = load_dataset("Mohammadta/BEAM", split="100K")
print(f"[data] AA-LCR + BEAM 100K ({len(ds)} convos) ready!", flush=True)
PY

echo "=== [4/4] Launch ALL 8 H200 GPUs (SWE-Bench Pro server + Full AA-LCR + Full BEAM-128K) ==="
# GPUs 0,1: Two-Tier L1-SWA (1792 tok / 2 turns) + L2 13L-NoPE OpenAI Server (:40010)
CUDA_VISIBLE_DEVICES=0 python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role worker --model-path "$CAND_DIR" --port 8100 \
  --two-tier-l1-tokens 1792 --two-tier-l1-turns 2 > "${OUT_DIR}/srv_w0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role worker --model-path "$CAND_DIR" --port 8101 \
  --two-tier-l1-tokens 1792 --two-tier-l1-turns 2 > "${OUT_DIR}/srv_w1.log" 2>&1 &
python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role router --port "$ROUTER_PORT" \
  --workers "http://127.0.0.1:8100,http://127.0.0.1:8101" > "${OUT_DIR}/srv_router.log" 2>&1 &

# GPUs 2,3,4: FULL AA-LCR (n=100) under Two-Tier Splice-Zoom (top-14, B=4)
for s in 0 1 2; do
  g=$((2 + s))
  CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
    --suite aa_lcr --model-path "$CAND_DIR" --model-tag v12_gold_zoom14 \
    --extract-dir "$EXTRACT_DIR" --block-headers --zoom-k 14 \
    --shard-idx $s --num-shards 3 --decode-batch-size 4 --max-new-tokens 8192 \
    --out-jsonl "${OUT_DIR}/aa_lcr_zoom14_s${s}.jsonl" \
    > "${OUT_DIR}/aa_lcr_s${s}.log" 2>&1 &
done

# GPUs 5,6,7: FULL BEAM-128K (8 matched convos = 160 Qs) under Two-Tier Splice-Zoom (top-16, B=4)
for s in 0 1 2; do
  g=$((5 + s))
  CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
    --suite beam_128k --model-path "$CAND_DIR" --model-tag v12_gold_zoom16 \
    --block-headers --zoom-k 16 --max-groups 8 \
    --shard-idx $s --num-shards 3 --decode-batch-size 4 --max-new-tokens 6144 \
    --out-jsonl "${OUT_DIR}/beam_128k_zoom16_s${s}.jsonl" \
    > "${OUT_DIR}/beam_128k_s${s}.log" 2>&1 &
done

wait
echo "=== FINAL_ZOOM ALL COMPLETE ==="

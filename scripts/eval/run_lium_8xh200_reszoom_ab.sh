#!/usr/bin/env bash
# Phase 2A (2-minute A/B Smoke on GPUs 0..3 + Live Two-Tier OpenAI ATEM Server on GPUs 4..7):
#   1. Verifies exact CUDA split-prefill parity (`--verify-residual-parity`)
#   2. Compares Two-Tier Residual Splice-Zoom (`--stratified-zoom --residual-l2 --zoom-k 20`)
#      vs Pure Stratified Splice-Zoom (`--stratified-zoom --zoom-k 24`) on AA-LCR (4 groups) & BEAM-128K (1 convo = 20 Qs)
#   3. Simultaneously boots 4x H200 Unified Two-Tier L1-SWA (2048 tok / 3 turns) + L2 13L-NoPE ATEM Server (:40010)
#      so devdesk runs MCP Atlas (n=30) + SWE-Bench Pro V2 in parallel with ZERO idle GPUs!
set -euo pipefail

REPO_DIR="${1:-/workspace/repo}"
OUT_DIR="${2:-/workspace/out/zero_reg_ab}"
ROUTER_PORT="${3:-40010}"
CAND_DIR="/workspace/cand_v12"
EXTRACT_DIR="/workspace/aa_lcr_text"
mkdir -p "$OUT_DIR" "$EXTRACT_DIR"

export HF_HOME=/workspace/hf_cache
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:${REPO_DIR}/scripts/hf"

pip install -q datasets fastapi uvicorn httpx 2>/dev/null || true

echo "=== [1/3] Pre-download AA-LCR & BEAM-128K ==="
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

echo "=== [2/3] CUDA Bit-Exact Split-Prefill Parity Gate (GPU 0) ==="
CUDA_VISIBLE_DEVICES=0 python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
  --suite aa_lcr --model-path "$CAND_DIR" --extract-dir "$EXTRACT_DIR" \
  --verify-residual-parity --out-jsonl ""

echo "=== [3/3] Launch 4x H200 A/B Smoke (GPUs 0..3) + 4x H200 Unified Two-Tier Server (GPUs 4..7) ==="
# GPUs 4,5,6,7: Unified Two-Tier L1-SWA (2048 tok / 3 turns) + L2 13L-NoPE OpenAI ATEM Server
for i in 0 1 2 3; do
  g=$((4 + i))
  p=$((8100 + i))
  CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
    --role worker --model-path "$CAND_DIR" --port "$p" \
    --two-tier-l1-tokens 2048 --two-tier-l1-turns 3 > "${OUT_DIR}/srv_w${i}.log" 2>&1 &
done
python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role router --port "$ROUTER_PORT" \
  --workers "http://127.0.0.1:8100,http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103" \
  > "${OUT_DIR}/srv_router.log" 2>&1 &

# GPU 0: AA-LCR A/B Arm A (Stratified Zoom-k20 + Residual L2 13L-NoPE)
CUDA_VISIBLE_DEVICES=0 python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
  --suite aa_lcr --model-path "$CAND_DIR" --model-tag v12_resl2_k20 \
  --extract-dir "$EXTRACT_DIR" --block-headers --zoom-k 20 --stratified-zoom --residual-l2 \
  --shard-idx 0 --num-shards 1 --smoke-groups 4 --decode-batch-size 4 --max-new-tokens 16384 \
  --out-jsonl "${OUT_DIR}/aalcr_ab_resl2_k20.jsonl" > "${OUT_DIR}/aalcr_ab_resl2.log" 2>&1 &
P0=$!

# GPU 1: AA-LCR A/B Arm B (Pure Stratified Zoom-k24, no Residual L2)
CUDA_VISIBLE_DEVICES=1 python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
  --suite aa_lcr --model-path "$CAND_DIR" --model-tag v12_strat_k24 \
  --extract-dir "$EXTRACT_DIR" --block-headers --zoom-k 24 --stratified-zoom \
  --shard-idx 0 --num-shards 1 --smoke-groups 4 --decode-batch-size 4 --max-new-tokens 16384 \
  --out-jsonl "${OUT_DIR}/aalcr_ab_strat_k24.jsonl" > "${OUT_DIR}/aalcr_ab_strat24.log" 2>&1 &
P1=$!

# GPU 2: BEAM-128K A/B Arm A (Stratified Zoom-k20 + Residual L2 13L-NoPE)
CUDA_VISIBLE_DEVICES=2 python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
  --suite beam_128k --model-path "$CAND_DIR" --model-tag v12_resl2_k20 \
  --block-headers --zoom-k 20 --stratified-zoom --residual-l2 \
  --shard-idx 0 --num-shards 1 --smoke-groups 1 --decode-batch-size 4 --max-new-tokens 6144 \
  --out-jsonl "${OUT_DIR}/beam_ab_resl2_k20.jsonl" > "${OUT_DIR}/beam_ab_resl2.log" 2>&1 &
P2=$!

# GPU 3: BEAM-128K A/B Arm B (Pure Stratified Zoom-k24, no Residual L2)
CUDA_VISIBLE_DEVICES=3 python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
  --suite beam_128k --model-path "$CAND_DIR" --model-tag v12_strat_k24 \
  --block-headers --zoom-k 24 --stratified-zoom \
  --shard-idx 0 --num-shards 1 --smoke-groups 1 --decode-batch-size 4 --max-new-tokens 6144 \
  --out-jsonl "${OUT_DIR}/beam_ab_strat_k24.jsonl" > "${OUT_DIR}/beam_ab_strat24.log" 2>&1 &
P3=$!

wait $P0 $P1 $P2 $P3
echo "=== A/B SMOKE COMPLETE (Server on GPUs 4..7 STILL RUNNING) ==="

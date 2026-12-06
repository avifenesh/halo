#!/usr/bin/env bash
# Runs all 3 Zero-Retraining SpliceMem Kill Tests simultaneously on 8x H200 (Lium, halo:hopper-1.3.0):
#   - GPUs 0,1: Two-Tier L1-SWA (1792 tok / 2 turns) + L2 13L-NoPE OpenAI server (:8000) -> devdesk SWE-Bench Pro (n=10)
#   - GPUs 2,3: AA-LCR (n=100) with --block-headers + --max-new-tokens 14336
#   - GPUs 4-7: BEAM-128K (exact matched 8 convos, n=160) with --block-headers + --max-new-tokens 8192
set -euo pipefail

REPO_DIR="${1:-/workspace/repo}"
OUT_DIR="${2:-/workspace/out}"
CAND_DIR="/workspace/cand"
BASE_DIR="/workspace/base"
EXTRACT_DIR="/workspace/aa_lcr_text"
mkdir -p "$OUT_DIR" "$EXTRACT_DIR"

export HF_HOME=/workspace/hf_cache
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval"

echo "=== [1/5] Install light eval/server deps ==="
pip install -q datasets fastapi uvicorn httpx 2>/dev/null || true

echo "=== [2/5] Download pinned Muse-Glimmer-30B + v12-Gold c250 LoRA & merge BF16 ==="
if [ ! -f "${CAND_DIR}/config.json" ]; then
  python3 -u - "$BASE_DIR" "$CAND_DIR" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
base_dir, cand_dir = sys.argv[1], sys.argv[2]
t0 = time.perf_counter()
snapshot_download("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", local_dir=base_dir)
print(f"[download] Base ready in {time.perf_counter()-t0:.1f}s", flush=True)
t1 = time.perf_counter()
snapshot_download("Avifenesh/splicemem-v12-gold-loras-private", local_dir="/workspace/lora", allow_patterns=["checkpoint-250/*"])
print(f"[download] LoRA ready in {time.perf_counter()-t1:.1f}s", flush=True)
PY
  python3 -u "${REPO_DIR}/scripts/hf/merge_lora_to_bf16.py" \
    --base "$BASE_DIR" --lora "/workspace/lora/checkpoint-250" --out "$CAND_DIR"
else
  echo "[cache] Reusing existing merged BF16 at ${CAND_DIR}"
fi

echo "=== [3/5] Pre-download AA-LCR & BEAM-128K once ==="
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
print(f"[data] AA-LCR extracted & BEAM 100K cached ({len(ds)} convos)", flush=True)
PY

echo "=== [4/5] Fail-fast smoke test on GPU 0 for Two-Tier L1-SWA (l_past=0) ==="
CUDA_VISIBLE_DEVICES=0 python3 -u - "$CAND_DIR" "$REPO_DIR" << 'PY'
import sys
sys.path.insert(0, f"{sys.argv[2]}/scripts/hf")
sys.path.insert(0, f"{sys.argv[2]}/scripts/eval")
from serve_splicemem_openai import SpliceMemGPUWorker
w = SpliceMemGPUWorker(sys.argv[1], two_tier_l1_tokens=1792, two_tier_l1_turns=2)
msgs = [
    {"role": "system", "content": "You are a helpful coding assistant."},
    {"role": "user", "content": "Fix bug in foo.py. " + ("context line " * 400)},
    {"role": "assistant", "content": "Checking file", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "[Turn 1/48] foo.py bar.py\n" + ("output line " * 200)},
    {"role": "assistant", "content": "Reading foo.py", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"command": "cat foo.py"}'}}]},
    {"role": "tool", "tool_call_id": "c2", "name": "bash", "content": "[Turn 2/48] def add(a,b): return a-b"},
]
tools = [{"type": "function", "function": {"name": "bash", "description": "run bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
out = w.generate_sync(msgs, tools, max_tokens=64, temperature=0.0, top_p=0.95, top_k=64, reasoning_effort="high", seed=42)
print("[smoke] PASS:", out["splicemem_stats"], "finish=", out["choices"][0]["finish_reason"], flush=True)
PY

echo "=== [5/5] Launch all 3 Kill Tests in parallel across 8x H200 ==="

# A) GPUs 0,1: Two-Tier L1-SWA OpenAI server (:8000) for devdesk SWE-Bench Pro (n=10)
CUDA_VISIBLE_DEVICES=0 python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role worker --model-path "$CAND_DIR" --port 8100 \
  --two-tier-l1-tokens 1792 --two-tier-l1-turns 2 > "${OUT_DIR}/srv_w0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role worker --model-path "$CAND_DIR" --port 8101 \
  --two-tier-l1-tokens 1792 --two-tier-l1-turns 2 > "${OUT_DIR}/srv_w1.log" 2>&1 &
python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role router --port 8000 \
  --workers "http://127.0.0.1:8100,http://127.0.0.1:8101" > "${OUT_DIR}/srv_router.log" 2>&1 &

# B) GPUs 2,3,4: Kill Test 3 — AA-LCR (n=100) with --block-headers + --max-new-tokens 12288 (3 shards = ~33 Qs/GPU)
for S in 0 1 2; do
  G=$((2 + S))
  CUDA_VISIBLE_DEVICES=$G python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
    --suite aa_lcr \
    --model-path "$CAND_DIR" \
    --model-tag "v12_gold_c250_hdr" \
    --shard-idx $S --num-shards 3 \
    --block-headers \
    --block-tokens 1536 --max-ctx-tokens 122000 \
    --encode-batch-size 8 --decode-batch-size 8 \
    --max-new-tokens 12288 \
    --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 \
    --extract-dir "$EXTRACT_DIR" \
    --out-jsonl "${OUT_DIR}/aa_lcr_hdr_s${S}.jsonl" > "${OUT_DIR}/aa_lcr_s${S}.log" 2>&1 &
done

# C) GPUs 5,6,7: Kill Test 2 — BEAM-128K (exact matched 8 convos = all_groups[:8], n=160) with --block-headers + --max-new-tokens 8192
for S in 0 1 2; do
  G=$((5 + S))
  CUDA_VISIBLE_DEVICES=$G python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
    --suite beam_128k \
    --model-path "$CAND_DIR" \
    --model-tag "v12_gold_c250_hdr" \
    --max-groups 8 \
    --shard-idx $S --num-shards 3 \
    --block-headers \
    --block-tokens 1536 --max-ctx-tokens 122000 \
    --encode-batch-size 8 --decode-batch-size 10 \
    --max-new-tokens 8192 \
    --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 \
    --out-jsonl "${OUT_DIR}/beam_128k_hdr_s${S}.jsonl" > "${OUT_DIR}/beam_128k_s${S}.log" 2>&1 &
done

echo "=== ALL 3 KILL TESTS LAUNCHED ON 8x H200! Waiting for server :8000 health ==="
for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1 && curl -sf http://127.0.0.1:8100/health >/dev/null 2>&1 && curl -sf http://127.0.0.1:8101/health >/dev/null 2>&1; then
    echo "SERVER_READY: $(curl -s http://127.0.0.1:8000/health)"
    break
  fi
  sleep 2
done

echo "=== Background runners active; waiting forever so container stays alive while monitoring ==="
wait

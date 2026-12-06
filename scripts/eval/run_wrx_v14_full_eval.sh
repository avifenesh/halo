#!/usr/bin/env bash
# WRX Wave 14 Full-Scale, Zero-Shortcut Clean-Release Evaluation Suite (4x RTX PRO 6000 Blackwell, $0/hr!).
# Runs in two container phases:
#   Phase A (`halo:blackwell-1.3.0`): Merge winning LoRA -> BF16, run 4-GPU sharded FULL AA-LCR (n=100),
#                                     FULL BEAM-128K (n=160) under Two-Tier Residual SpliceMem, AND
#                                     FULL LongBench (2wikimqa n=200, hotpotqa n=200, multifieldqa_en n=150, LB-v2 n=56).
#   Phase B (`halo:vllm-0.32.0`):     Serve merged BF16 on 4x vLLM 0.32.0 workers -> run FULL AIME 2026 (n=30),
#                                     IFBench (n=300), GPQA Diamond (n=198), MMMU Pro (n=1,730), HO9 (n=899).
set -euo pipefail

PHASE="${1:-torch}"   # "torch" | "vllm"
ADAPTER_DIR="${2:-/mnt/Data/halo_v14/runs/splicemem_v14_clean_fsdp2/checkpoint-250}"
TAG="${3:-v14_clean_winner}"
REPO_DIR="${4:-/mnt/Data/halo_v14/repo}"
WORK_DIR="${5:-/mnt/Data/halo_v14}"

BASE_DIR="/mnt/Data/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
MERGED_DIR="${WORK_DIR}/merged/${TAG}"
OUT_DIR="${WORK_DIR}/out/full_eval_${TAG}"
mkdir -p "$OUT_DIR"

export HF_HOME=/mnt/Data/hf
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:/tmp/IFBench"

if [[ "$PHASE" == "torch" ]]; then
  echo "=== [Stage 1/3] Merge LoRA -> Standalone BF16 Weights (${TAG}) ==="
  if [[ ! -f "${MERGED_DIR}/config.json" ]]; then
    mkdir -p "$MERGED_DIR"
    python3 - "$BASE_DIR" "$ADAPTER_DIR" "$MERGED_DIR" <<'PY'
import sys, torch, pathlib, shutil
from transformers import AutoModelForImageTextToText, AutoTokenizer, AutoProcessor
from peft import PeftModel

base_dir, adapter_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
print(f"[merge] Loading base {base_dir} in BF16...", flush=True)
model = AutoModelForImageTextToText.from_pretrained(base_dir, torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
print(f"[merge] Loading adapter {adapter_dir}...", flush=True)
model = PeftModel.from_pretrained(model, adapter_dir)
model = model.merge_and_unload()
print(f"[merge] Saving merged BF16 -> {out_dir}...", flush=True)
model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "processor_config.json", "preprocessor_config.json", "generation_config.json"):
    src = pathlib.Path(base_dir) / fn
    if src.exists():
        shutil.copy2(src, pathlib.Path(out_dir) / fn)
print("[merge] DONE!", flush=True)
PY
  else
    echo "  Merged BF16 already present at ${MERGED_DIR}"
  fi

  echo "=== [Stage 2/3] FULL AA-LCR (n=100) + FULL BEAM-128K (n=160) Two-Tier Residual SpliceMem (4 GPUs) ==="
  mkdir -p "${OUT_DIR}/aalcr_full" "${OUT_DIR}/beam_full" "${OUT_DIR}/longbench_full"

  echo "  -> AA-LCR FULL (n=100, --block-headers --zoom-k 20 --stratified-zoom --residual-l2)..."
  PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
      --suite aa_lcr --model-path "$MERGED_DIR" --model-tag "${TAG}_resl2_k20" \
      --shard-idx $g --num-shards 4 --block-tokens 2048 --encode-batch-size 8 --decode-batch-size 4 \
      --max-new-tokens 6144 --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 --seed 2026 \
      --block-headers --zoom-k 20 --stratified-zoom --residual-l2 \
      --out-jsonl "${OUT_DIR}/aalcr_full/shard_${g}.jsonl" \
      > "${OUT_DIR}/aalcr_full/shard_${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  cat "${OUT_DIR}/aalcr_full"/shard_*.jsonl > "${OUT_DIR}/aalcr_full/aalcr_full100_resl2_k20.jsonl"
  echo "  -> AA-LCR FULL rows: $(wc -l < "${OUT_DIR}/aalcr_full/aalcr_full100_resl2_k20.jsonl")"

  echo "  -> BEAM-128K FULL (n=160, --block-headers --zoom-k 20 --stratified-zoom --residual-l2)..."
  PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
      --suite beam_128k --model-path "$MERGED_DIR" --model-tag "${TAG}_resl2_k20" \
      --shard-idx $g --num-shards 4 --block-tokens 2048 --encode-batch-size 8 --decode-batch-size 4 \
      --max-new-tokens 6144 --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 --seed 2026 \
      --block-headers --zoom-k 20 --stratified-zoom --residual-l2 \
      --out-jsonl "${OUT_DIR}/beam_full/shard_${g}.jsonl" \
      > "${OUT_DIR}/beam_full/shard_${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  cat "${OUT_DIR}/beam_full"/shard_*.jsonl > "${OUT_DIR}/beam_full/beam_full160_resl2_k20.jsonl"
  echo "  -> BEAM-128K FULL rows: $(wc -l < "${OUT_DIR}/beam_full/beam_full160_resl2_k20.jsonl")"

  echo "=== [Stage 3/3] FULL Official LongBench External Suites (2wikimqa, hotpotqa, multifieldqa_en, LongBench-v2) ==="
  for ds in 2wikimqa hotpotqa multifieldqa_en; do
    echo "  -> LongBench-1 ${ds} (4 GPUs)..."
    PIDS=()
    for g in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
        --suite lb1 --dataset "$ds" --model-path "$MERGED_DIR" \
        --arms full,splice_all --shard-idx $g --num-shards 4 \
        --out "${OUT_DIR}/longbench_full/${ds}_s${g}.json" \
        > "${OUT_DIR}/longbench_full/${ds}_s${g}.log" 2>&1 &
      PIDS+=($!)
    done
    for p in "${PIDS[@]}"; do wait "$p"; done
    python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
      --merge-shards "${OUT_DIR}/longbench_full/${ds}"_s*.json \
      --out "${OUT_DIR}/longbench_full/${ds}_merged.json"
  done

  echo "  -> LongBench-v2 Multi-Document QA (n=56, 4 GPUs)..."
  PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
      --suite lb2 --domain "Multi-Document QA" --min-tokens 32768 --max-tokens 131072 \
      --model-path "$MERGED_DIR" --arms full,splice_all --shard-idx $g --num-shards 4 \
      --out "${OUT_DIR}/longbench_full/lb2_s${g}.json" \
      > "${OUT_DIR}/longbench_full/lb2_s${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
    --merge-shards "${OUT_DIR}/longbench_full"/lb2_s*.json \
    --out "${OUT_DIR}/longbench_full/lb2_merged.json"

  echo "=== PHASE A (TORCH LONG-CONTEXT + LONGBENCH FULL SUITES) COMPLETE! ==="
fi

if [[ "$PHASE" == "vllm" ]]; then
  TEMPLATE="${REPO_DIR}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
  mkdir -p "${OUT_DIR}/l1_vllm" /tmp/vllm_logs

  if [ ! -d /tmp/IFBench ]; then
    git clone --depth 1 https://github.com/allenai/IFBench.git /tmp/IFBench
  fi
  pip install -q --no-deps -e /tmp/IFBench 2>/dev/null || true
  pip install -q datasets httpx pillow absl-py langdetect nltk immutabledict emoji "syllapy>=0.8.0" pydantic-settings 2>/dev/null || true
  python3 -c 'import nltk; [nltk.download(p, quiet=True) for p in ("punkt","punkt_tab","averaged_perceptron_tagger","averaged_perceptron_tagger_eng")]'

  echo "=== Boot 4x vLLM 0.32.0 workers for MERGED BF16 ${TAG} ==="
  PIDS=()
  cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
  trap cleanup EXIT
  for g in 0 1 2 3; do
    port=$((8001 + g))
    CUDA_VISIBLE_DEVICES=$g vllm serve "$MERGED_DIR" \
      --host 127.0.0.1 --port "$port" \
      --served-model-name "meta-models/Muse-Glimmer-30B" \
      --dtype bfloat16 --gpu-memory-utilization 0.88 --max-model-len 36864 \
      --limit-mm-per-prompt '{"image": 8}' \
      --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
      --chat-template "$TEMPLATE" \
      > "/tmp/vllm_logs/gpu${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for idx in 0 1 2 3; do
    port=$((8001 + idx))
    for i in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then echo "  vLLM ${port} READY"; break; fi
      sleep 2
    done
  done

  ALL_EPS="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004"

  echo "=== Running AIME 2026 (n=30) + IFBench (n=300) + GPQA Diamond (n=198) in parallel ==="
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite aime_2026 --endpoints "http://127.0.0.1:8001" --max-tokens 32768 --concurrency 30 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/aime_2026.jsonl" --out "${OUT_DIR}/l1_vllm/aime_2026_summary.json" \
    > "${OUT_DIR}/l1_vllm/aime_2026.log" 2>&1 &
  PA=$!
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite ifbench --endpoints "http://127.0.0.1:8002,http://127.0.0.1:8003" --max-tokens 16384 --concurrency 128 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/ifbench.jsonl" --out "${OUT_DIR}/l1_vllm/ifbench_summary.json" \
    > "${OUT_DIR}/l1_vllm/ifbench.log" 2>&1 &
  PI=$!
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite gpqa_diamond --endpoints "http://127.0.0.1:8004" --max-tokens 32768 --concurrency 64 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/gpqa_diamond.jsonl" --out "${OUT_DIR}/l1_vllm/gpqa_diamond_summary.json" \
    > "${OUT_DIR}/l1_vllm/gpqa_diamond.log" 2>&1 &
  PG=$!
  wait $PA $PI $PG

  echo "=== Running FULL MMMU Pro (n=1,730 VLM) across all 4 GPUs ==="
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite mmmu_pro --endpoints "$ALL_EPS" --max-tokens 16384 --concurrency 128 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/mmmu_pro.jsonl" --out "${OUT_DIR}/l1_vllm/mmmu_pro_summary.json" \
    > "${OUT_DIR}/l1_vllm/mmmu_pro.log" 2>&1

  if [[ -f "${WORK_DIR}/data/eval_heldout9.jsonl" ]]; then
    echo "=== Running FULL HO9 General Capability (n=899) across all 4 GPUs ==="
    python3 -u "${REPO_DIR}/scripts/eval/eval_ho9_vllm.py" \
      --input "${WORK_DIR}/data/eval_heldout9.jsonl" --endpoints "$ALL_EPS" \
      --image-dir "${WORK_DIR}/data/images" --out-dir "${OUT_DIR}/l1_vllm/ho9" --tag "$TAG" --workers 48 \
      > "${OUT_DIR}/l1_vllm/ho9.log" 2>&1
  fi

  echo "=== PHASE B (VLLM L1 FULL SUITES) COMPLETE! ==="
fi

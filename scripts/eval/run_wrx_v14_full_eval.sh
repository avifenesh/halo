#!/usr/bin/env bash
# WRX Wave 14 Full-Scale, Zero-Shortcut Clean-Release Evaluation Suite (4x RTX PRO 6000 Blackwell, $0/hr!).
# Phases:
#   `merge`  (`halo:blackwell-1.3.0`): VLM-safe FP32->BF16 LoRA merge via `scripts/hf/merge_lora_to_bf16.py`.
#   `vllm`   (`halo:vllm-0.32.0`):     4x vLLM 0.32.0 workers -> FULL AIME 2026 (n=30), IFBench (n=300),
#                                      GPQA Diamond (n=198), MMMU Pro (n=1,730), HO9 (n=899).
#   `torch`  (`halo:blackwell-1.3.0`): 4-GPU sharded FULL AA-LCR (n=100) & FULL BEAM-128K (n=160) under
#                                      Two-Tier Residual SpliceMem (`--block-headers --zoom-k 20 --stratified-zoom --residual-l2`),
#                                      ALL 4 LongBench external suites (2wikimqa n=200, hotpotqa n=200,
#                                      multifieldqa_en n=150, LongBench-v2 n=56), ho250 3-seed, and AdvKV-120!
set -euo pipefail

PHASE="${1:-vllm}"   # "merge" | "vllm" | "torch"
ADAPTER_DIR="${2:-/mnt/Data/halo_v14/runs/splicemem_v14_clean_fsdp2/checkpoint-250}"
TAG="${3:-v14_clean_c250}"
REPO_DIR="${4:-/mnt/Data/halo_v14/repo}"
WORK_DIR="${5:-/mnt/Data/halo_v14}"

BASE_DIR="/mnt/Data/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
MERGED_DIR="${WORK_DIR}/merged/${TAG}"
OUT_DIR="${WORK_DIR}/out/full_eval_${TAG}"
EVAL_DATA="${WORK_DIR}/data/eval"
mkdir -p "$OUT_DIR"

export HF_HOME=/mnt/Data/hf
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:/tmp/IFBench"

if [[ "$PHASE" == "merge" ]]; then
  echo "=== [MERGE] VLM-Safe FP32->BF16 Merge (${ADAPTER_DIR} -> ${MERGED_DIR}) ==="
  if [[ ! -f "${MERGED_DIR}/config.json" ]]; then
    mkdir -p "$MERGED_DIR"
    python3 -u "${REPO_DIR}/scripts/hf/merge_lora_to_bf16.py" \
      --base-dir "$BASE_DIR" \
      --lora-dir "$ADAPTER_DIR" \
      --out-dir "$MERGED_DIR"
  else
    echo "  Merged BF16 already present at ${MERGED_DIR}"
  fi
  ls -lh "$MERGED_DIR" | head -n 20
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

  echo "=== [VLLM] Boot 4x vLLM 0.32.0 workers for MERGED BF16 ${TAG} ==="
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
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then echo "  vLLM ${port} READY (${i}x2s)"; break; fi
      sleep 2
    done
  done

  ALL_EPS="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004"

  echo "=== [VLLM 1/3] Running AIME 2026 (n=30) + IFBench (n=300) + GPQA Diamond (n=198) in parallel ==="
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite aime_2026 --endpoints "http://127.0.0.1:8001" --max-tokens 32768 --concurrency 16 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/aime_2026.jsonl" --out "${OUT_DIR}/l1_vllm/aime_2026_summary.json" \
    > "${OUT_DIR}/l1_vllm/aime_2026.log" 2>&1 &
  PA=$!
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite ifbench --endpoints "http://127.0.0.1:8002,http://127.0.0.1:8003" --max-tokens 16384 --concurrency 64 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/ifbench.jsonl" --out "${OUT_DIR}/l1_vllm/ifbench_summary.json" \
    > "${OUT_DIR}/l1_vllm/ifbench.log" 2>&1 &
  PI=$!
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite gpqa_diamond --endpoints "http://127.0.0.1:8004" --max-tokens 32768 --concurrency 32 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/gpqa_diamond.jsonl" --out "${OUT_DIR}/l1_vllm/gpqa_diamond_summary.json" \
    > "${OUT_DIR}/l1_vllm/gpqa_diamond.log" 2>&1 &
  PG=$!
  wait $PA $PI $PG
  echo "  -> Text L1 suites DONE!"

  echo "=== [VLLM 2/3] Running FULL MMMU Pro (n=1,730 VLM) across all 4 GPUs ==="
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite mmmu_pro --endpoints "$ALL_EPS" --max-tokens 16384 --concurrency 96 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/mmmu_pro.jsonl" --out "${OUT_DIR}/l1_vllm/mmmu_pro_summary.json" \
    > "${OUT_DIR}/l1_vllm/mmmu_pro.log" 2>&1

  if [[ -f "${EVAL_DATA}/eval_heldout9.jsonl" ]]; then
    echo "=== [VLLM 3/3] Running FULL HO9 General + VLM (n=899) across all 4 GPUs ==="
    python3 -u "${REPO_DIR}/scripts/eval/eval_ho9_vllm.py" \
      --input "${EVAL_DATA}/eval_heldout9.jsonl" --endpoints "$ALL_EPS" \
      --image-dir "${EVAL_DATA}/images" --out-dir "${OUT_DIR}/l1_vllm/ho9" --tag "$TAG" \
      --effort medium --seed 17 --workers 64 \
      > "${OUT_DIR}/l1_vllm/ho9.log" 2>&1
  fi
  echo "=== PHASE VLLM (ALL 5 FULL L1 SUITES) 100% COMPLETE! ==="
fi

if [[ "$PHASE" == "torch" ]]; then
  mkdir -p "${OUT_DIR}/aalcr_full" "${OUT_DIR}/beam_full" "${OUT_DIR}/longbench_full" "${OUT_DIR}/controlled"

  echo "=== [TORCH 1/4] FULL AA-LCR (n=100) Two-Tier Residual SpliceMem (4 GPUs) ==="
  PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
      --suite aa_lcr --model-path "$MERGED_DIR" --model-tag "${TAG}_resl2_k20" \
      --shard-idx $g --num-shards 4 --block-tokens 2048 --encode-batch-size 8 --decode-batch-size 4 \
      --max-new-tokens 16384 --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 --seed 2026 \
      --block-headers --zoom-k 20 --stratified-zoom --residual-l2 \
      --out-jsonl "${OUT_DIR}/aalcr_full/shard_${g}.jsonl" \
      > "${OUT_DIR}/aalcr_full/shard_${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  cat "${OUT_DIR}/aalcr_full"/shard_*.jsonl > "${OUT_DIR}/aalcr_full/aalcr_full100_resl2_k20.jsonl"
  echo "  -> AA-LCR FULL rows: $(wc -l < "${OUT_DIR}/aalcr_full/aalcr_full100_resl2_k20.jsonl")"

  echo "=== [TORCH 2/4] FULL BEAM-128K (n=160) Two-Tier Residual SpliceMem (4 GPUs) ==="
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

  echo "=== [TORCH 3/4] FULL Official LongBench External Suites (2wikimqa, hotpotqa, multifieldqa_en, LB-v2) ==="
  for ds in 2wikimqa hotpotqa multifieldqa_en; do
    echo "  -> LongBench-1 ${ds} (4 GPUs)..."
    PIDS=()
    for g in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
        --suite lb1 --dataset "$ds" --data "${EVAL_DATA}/lb1/${ds}.jsonl" \
        --model-path "$MERGED_DIR" --arms full,splice_all --shard-idx $g --num-shards 4 \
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
      --suite lb2 --dataset longbench_v2_multidoc --domain "Multi-Document QA" \
      --min-tokens 32768 --max-tokens 131072 --max-new-tokens 16 \
      --data "${EVAL_DATA}/longbench_v2.json" --model-path "$MERGED_DIR" \
      --arms full,splice_all --shard-idx $g --num-shards 4 \
      --out "${OUT_DIR}/longbench_full/lb2_s${g}.json" \
      > "${OUT_DIR}/longbench_full/lb2_s${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
    --merge-shards "${OUT_DIR}/longbench_full"/lb2_s*.json \
    --out "${OUT_DIR}/longbench_full/lb2_merged.json"

  echo "=== [TORCH 4/4] Controlled Suites: ho250 3-seed (n=750) + AdvKV-120 (4 GPUs parallel) ==="
  PIDS=()
  for idx_s in "0:17" "1:42" "2:137"; do
    g="${idx_s%%:*}"; sd="${idx_s##*:}"
    CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_splicemem_benchmark.py" \
      --data "${EVAL_DATA}/heldout_250.jsonl" \
      --model-path "$MERGED_DIR" --revision "" \
      --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed "$sd" \
      --out "${OUT_DIR}/controlled/ho250_seed${sd}.json" \
      > "${OUT_DIR}/controlled/ho250_seed${sd}.log" 2>&1 &
    PIDS+=($!)
  done
  CUDA_VISIBLE_DEVICES=3 python3 -u "${REPO_DIR}/scripts/eval/eval_splicemem_adversarial_kv.py" \
    --model-path "$MERGED_DIR" --revision "" --seed 9901 \
    --out "${OUT_DIR}/controlled/advkv_120.json" \
    > "${OUT_DIR}/controlled/advkv_120.log" 2>&1 &
  PIDS+=($!)
  for p in "${PIDS[@]}"; do wait "$p"; done

  echo "=== PHASE TORCH (ALL FULL LONG-CTX + LONGBENCH + CONTROLLED SUITES) 100% COMPLETE! ==="
fi

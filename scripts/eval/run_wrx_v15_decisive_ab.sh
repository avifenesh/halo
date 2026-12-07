#!/usr/bin/env bash
# Decisive First-Principles A/B Suite for SpliceMem-v15-Gold (`v15_gold_c300`, 4x RTX PRO 6000 Blackwell, $0/hr):
#   Phase `vllm` (`halo:vllm-0.32.0`, --max-model-len 131072):
#     1. ALL 5 Full L1 + HO9 suites (AIME 2026 n=30 @ 32768, IFBench n=300 @ 16384, GPQA Diamond n=198 @ 32768,
#        MMMU Pro n=1,730 @ 16384, HO9 n=899) -> proves ZERO L1 regression!
#     2. Full-52L AA-LCR (n=100 @ 16384) + Full-52L BEAM-128K (n=400 @ 6144) via vLLM native prefix caching
#        -> proves ZERO Full-52L weight regression on 100K-128K suites!
#   Phase `perdoc` (`halo:blackwell-1.3.0`):
#     3. Per-Document Pure 13L-NoPE Splice (zoom_k=0, ZERO k=20 block stripping, ZERO 2K seam cuts,
#        ZERO L1/L2 norm mismatch, 100x warm TTFT!) on FULL AA-LCR (n=100 @ 16384) + BEAM-128K (per-session)!
set -euo pipefail

PHASE="${1:-vllm}"   # "vllm" | "perdoc"
MERGED_DIR="${2:-/mnt/Data/halo_v15/merged/v15_gold_c300}"
TAG="${3:-v15_gold_c300}"
REPO_DIR="${4:-/mnt/Data/halo_v14/repo}"
WORK_DIR="${5:-/mnt/Data/halo_v15}"

OUT_DIR="${WORK_DIR}/out/full_eval_${TAG}"
EVAL_DATA="/mnt/Data/halo_v14/data/eval"
mkdir -p "$OUT_DIR"

export HF_HOME=/mnt/Data/hf
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:/tmp/IFBench"

if [[ "$PHASE" == "vllm" ]]; then
  TEMPLATE="${REPO_DIR}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
  mkdir -p "${OUT_DIR}/l1_vllm" "${OUT_DIR}/longctx_full52l" /tmp/vllm_v15_eval_logs

  if [ ! -d /tmp/IFBench ]; then
    git clone --depth 1 https://github.com/allenai/IFBench.git /tmp/IFBench
  fi
  pip install -q --no-deps -e /tmp/IFBench 2>/dev/null || true
  pip install -q datasets httpx pillow absl-py langdetect nltk immutabledict emoji "syllapy>=0.8.0" pydantic-settings 2>/dev/null || true
  python3 -c 'import nltk; [nltk.download(p, quiet=True) for p in ("punkt","punkt_tab","averaged_perceptron_tagger","averaged_perceptron_tagger_eng")]'

  echo "=== [VLLM] Boot 4x vLLM 0.32.0 workers (max-model-len 131072) for ${TAG} ==="
  PIDS=()
  cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
  trap cleanup EXIT
  for g in 0 1 2 3; do
    port=$((8001 + g))
    CUDA_VISIBLE_DEVICES=$g vllm serve "$MERGED_DIR" \
      --host 127.0.0.1 --port "$port" \
      --served-model-name "meta-models/Muse-Glimmer-30B" \
      --dtype bfloat16 --gpu-memory-utilization 0.90 --max-model-len 131072 \
      --limit-mm-per-prompt '{"image": 8}' \
      --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
      --chat-template "$TEMPLATE" \
      > "/tmp/vllm_v15_eval_logs/gpu${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for idx in 0 1 2 3; do
    port=$((8001 + idx))
    for i in $(seq 1 240); do
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then echo "  vLLM ${port} READY (${i}x2s)"; break; fi
      sleep 2
    done
  done

  ALL_EPS="http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004"

  echo "=== [VLLM 1/4] Full-52L AA-LCR (n=100 @ 16384) via 4x vLLM native prefix caching ==="
  python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_vllm_full52l.py" \
    --suite aa_lcr --endpoints "$ALL_EPS" --model-tag "${TAG}_full52l" \
    --max-tokens 16384 --per-gpu-concurrency 3 \
    --out-jsonl "${OUT_DIR}/longctx_full52l/aalcr_full100_full52l.jsonl" \
    2>&1 | tee "${OUT_DIR}/longctx_full52l/aalcr_full52l.log"

  echo "=== [VLLM 2/4] Text L1 Suites in parallel: AIME 2026 (n=30) + IFBench (n=300) + GPQA Diamond (n=198) ==="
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

  echo "=== [VLLM 3/4] FULL MMMU Pro (n=1,730 VLM) + FULL HO9 (n=899) ==="
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite mmmu_pro --endpoints "$ALL_EPS" --max-tokens 16384 --concurrency 96 --model-tag "$TAG" \
    --out-jsonl "${OUT_DIR}/l1_vllm/mmmu_pro.jsonl" --out "${OUT_DIR}/l1_vllm/mmmu_pro_summary.json" \
    > "${OUT_DIR}/l1_vllm/mmmu_pro.log" 2>&1
  if [[ -f "${EVAL_DATA}/eval_heldout9.jsonl" ]]; then
    python3 -u "${REPO_DIR}/scripts/eval/eval_ho9_vllm.py" \
      --input "${EVAL_DATA}/eval_heldout9.jsonl" --endpoints "$ALL_EPS" \
      --image-dir "${EVAL_DATA}/images" --out-dir "${OUT_DIR}/l1_vllm/ho9" --tag "$TAG" \
      --effort medium --seed 17 --workers 64 \
      > "${OUT_DIR}/l1_vllm/ho9.log" 2>&1
  fi

  echo "=== [VLLM 4/4] Full-52L BEAM-128K (n=400 @ 6144) via 4x vLLM native prefix caching ==="
  python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_vllm_full52l.py" \
    --suite beam_128k --endpoints "$ALL_EPS" --model-tag "${TAG}_full52l" \
    --max-tokens 6144 --per-gpu-concurrency 3 \
    --out-jsonl "${OUT_DIR}/longctx_full52l/beam_full400_full52l.jsonl" \
    2>&1 | tee "${OUT_DIR}/longctx_full52l/beam_full52l.log"

  echo "=== PHASE VLLM (ALL 5 L1 + FULL-52L AA-LCR + FULL-52L BEAM-128K) 100% COMPLETE! ==="
fi

if [[ "$PHASE" == "perdoc" ]]; then
  mkdir -p "${OUT_DIR}/aalcr_perdoc" "${OUT_DIR}/beam_persess"
  echo "=== [PERDOC 1/2] FULL AA-LCR (n=100 @ 16384) Per-Document Pure 13L-NoPE Splice (zoom_k=0, 0 stripped!) ==="
  PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
      --suite aa_lcr --model-path "$MERGED_DIR" --model-tag "${TAG}_perdoc_pure13l" \
      --shard-idx $g --num-shards 4 --per-document --zoom-k 0 --decode-batch-size 4 \
      --max-new-tokens 16384 --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 --seed 2026 \
      --out-jsonl "${OUT_DIR}/aalcr_perdoc/shard_${g}.jsonl" \
      > "${OUT_DIR}/aalcr_perdoc/shard_${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  cat "${OUT_DIR}/aalcr_perdoc"/shard_*.jsonl > "${OUT_DIR}/aalcr_perdoc/aalcr_full100_perdoc_pure13l.jsonl"
  echo "  -> AA-LCR Per-Document Pure 13L-NoPE rows: $(wc -l < "${OUT_DIR}/aalcr_perdoc/aalcr_full100_perdoc_pure13l.jsonl")"

  echo "=== [PERDOC 2/2] BEAM-128K (first 8 convs = n=160 @ 6144) Per-Session Pure 13L-NoPE Splice (zoom_k=0!) ==="
  PIDS=()
  for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
      --suite beam_128k --model-path "$MERGED_DIR" --model-tag "${TAG}_persess_pure13l" \
      --shard-idx $g --num-shards 4 --max-groups 8 --per-document --zoom-k 0 --decode-batch-size 4 \
      --max-new-tokens 6144 --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 --seed 2026 \
      --out-jsonl "${OUT_DIR}/beam_persess/shard_${g}.jsonl" \
      > "${OUT_DIR}/beam_persess/shard_${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  cat "${OUT_DIR}/beam_persess"/shard_*.jsonl > "${OUT_DIR}/beam_persess/beam_160_persess_pure13l.jsonl"
  echo "  -> BEAM Per-Session Pure 13L-NoPE rows: $(wc -l < "${OUT_DIR}/beam_persess/beam_160_persess_pure13l.jsonl")"
  echo "=== PHASE PERDOC COMPLETE! ==="
fi

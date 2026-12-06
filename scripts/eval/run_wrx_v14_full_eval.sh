#!/usr/bin/env bash
# WRX Full-Scale Zero-Shortcut Evaluation Pipeline for Winning Flagship (SpliceMem-v14-Clean or v12-Gold):
# Runs EVERY benchmark at FULL SCALE on 4x RTX PRO 6000 Blackwell (96GB x 4, $0/hr) with ZERO n=10/n=13 shortcuts:
#   Stage `merge`      : Merge winning LoRA into standalone BF16 weights (`merged_bf16/`)
#   Stage `vllm`       : 4x vLLM 0.32.0 L1 Full-52L suites — AIME 2026 (n=30), IFBench (n=300),
#                        GPQA Diamond (n=198), MMMU Pro (n=1,730), HO9 (n=899)
#   Stage `longctx`    : 4-GPU Sharded FULL AA-LCR (n=100) + FULL BEAM-128K (n=160) under Unified
#                        Two-Tier Residual SpliceMem (`--block-headers --zoom-k 20 --stratified-zoom --residual-l2`)
#   Stage `longbench`  : 4-GPU Sharded FULL LongBench 2wikimqa (n=200), LongBench-v2 (n=56),
#                        hotpotqa (n=200), multifieldqa_en (n=150)
#   Stage `controlled` : ho250 3-seed (n=750) + AdvKV-120 (seed=9901)
set -euo pipefail

ADAPTER_DIR="${1:?Usage: $0 <adapter_dir> <model_tag> [stage=all]}"
MODEL_TAG="${2:-v14_clean}"
STAGE="${3:-all}"
REPO_DIR="${REPO_DIR:-/mnt/Data/halo_v14/repo}"
WORK_DIR="${WORK_DIR:-/mnt/Data/halo_v14}"
BASE_DIR="/mnt/Data/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7dfeac4598948a5d15886968435c81c2b7"
MERGED_DIR="${WORK_DIR}/merged/${MODEL_TAG}_bf16"
OUT_DIR="${WORK_DIR}/out/full_eval_${MODEL_TAG}"
TEMPLATE="${REPO_DIR}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

export HF_HOME=/mnt/Data/hf
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:/tmp/IFBench"
mkdir -p "$OUT_DIR" "${OUT_DIR}/vllm_l1" "${OUT_DIR}/longctx" "${OUT_DIR}/longbench" "${OUT_DIR}/controlled"

if [[ "$STAGE" == "merge" || "$STAGE" == "all" ]]; then
  echo "=== [STAGE 1/5] Merging LoRA adapter (${ADAPTER_DIR}) -> ${MERGED_DIR} (BF16) ==="
  if [[ ! -f "${MERGED_DIR}/config.json" ]]; then
    mkdir -p "$MERGED_DIR"
    python3 - "$BASE_DIR" "$ADAPTER_DIR" "$MERGED_DIR" <<'PY'
import sys, shutil, pathlib, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_dir, adapter_dir, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
print(f"[merge] Loading base {base_dir} in BF16 on CPU...", flush=True)
model = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, trust_remote_code=True)
print(f"[merge] Loading LoRA {adapter_dir}...", flush=True)
model = PeftModel.from_pretrained(model, adapter_dir)
model = model.merge_and_unload()
print(f"[merge] Saving merged BF16 to {out_dir}...", flush=True)
model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
# Copy all tokenizer/processor/vision config files cleanly from base_dir
for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "processor_config.json", "preprocessor_config.json", "chat_template.jinja", "generation_config.json"):
    src = pathlib.Path(base_dir) / fn
    if src.exists():
        shutil.copy2(src, pathlib.Path(out_dir) / fn)
print("[merge] DONE!", flush=True)
PY
  else
    echo "[merge] Already merged at ${MERGED_DIR}, skipping."
  fi
fi

if [[ "$STAGE" == "vllm" || "$STAGE" == "all" ]]; then
  echo "=== [STAGE 2/5] 4x vLLM 0.32.0 Full-Scale L1 Suites (AIME, IFBench, GPQA, MMMU Pro, HO9) ==="
  if [ ! -d /tmp/IFBench ]; then
    git clone --depth 1 https://github.com/allenai/IFBench.git /tmp/IFBench
  fi
  pip install -q --no-deps -e /tmp/IFBench 2>/dev/null || true
  pip install -q datasets httpx pillow absl-py langdetect nltk immutabledict emoji "syllapy>=0.8.0" pydantic-settings 2>/dev/null || true
  python3 -c 'import nltk; [nltk.download(p, quiet=True) for p in ("punkt","punkt_tab","averaged_perceptron_tagger","averaged_perceptron_tagger_eng")]'

  mkdir -p /tmp/vllm_eval_logs
  PIDS=()
  cleanup_vllm() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
  trap cleanup_vllm EXIT

  for g in 0 1 2 3; do
    port=$((8101 + g))
    CUDA_VISIBLE_DEVICES=$g vllm serve "$MERGED_DIR" \
      --host 127.0.0.1 --port "$port" \
      --served-model-name "meta-models/Muse-Glimmer-30B" \
      --dtype bfloat16 --gpu-memory-utilization 0.88 --max-model-len 36864 \
      --limit-mm-per-prompt '{"image": 8}' \
      --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
      --chat-template "$TEMPLATE" \
      > "/tmp/vllm_eval_logs/gpu${g}.log" 2>&1 &
    PIDS+=($!)
  done
  for idx in 0 1 2 3; do
    port=$((8101 + idx))
    for i in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        echo "  vLLM port ${port} READY"
        break
      fi
      sleep 2
    done
  done
  ALL_EPS="http://127.0.0.1:8101,http://127.0.0.1:8102,http://127.0.0.1:8103,http://127.0.0.1:8104"

  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite aime_2026 --endpoints "http://127.0.0.1:8101" \
    --max-tokens 32768 --concurrency 16 --model-tag "$MODEL_TAG" \
    --out-jsonl "${OUT_DIR}/vllm_l1/aime_2026.jsonl" --out "${OUT_DIR}/vllm_l1/aime_2026_summary.json" \
    > "${OUT_DIR}/vllm_l1/aime_2026.log" 2>&1 &
  PA=$!
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite ifbench --endpoints "http://127.0.0.1:8102,http://127.0.0.1:8103" \
    --max-tokens 16384 --concurrency 32 --model-tag "$MODEL_TAG" \
    --out-jsonl "${OUT_DIR}/vllm_l1/ifbench.jsonl" --out "${OUT_DIR}/vllm_l1/ifbench_summary.json" \
    > "${OUT_DIR}/vllm_l1/ifbench.log" 2>&1 &
  PI=$!
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite gpqa_diamond --endpoints "http://127.0.0.1:8104" \
    --max-tokens 32768 --concurrency 24 --model-tag "$MODEL_TAG" \
    --out-jsonl "${OUT_DIR}/vllm_l1/gpqa_diamond.jsonl" --out "${OUT_DIR}/vllm_l1/gpqa_diamond_summary.json" \
    > "${OUT_DIR}/vllm_l1/gpqa_diamond.log" 2>&1 &
  PG=$!
  wait $PA $PI $PG

  echo "  Running FULL MMMU Pro (n=1,730) across all 4 GPUs..."
  python3 -u "${REPO_DIR}/scripts/eval/eval_provider_l1_vllm.py" \
    --suite mmmu_pro --endpoints "$ALL_EPS" \
    --max-tokens 16384 --concurrency 48 --model-tag "$MODEL_TAG" \
    --out-jsonl "${OUT_DIR}/vllm_l1/mmmu_pro.jsonl" --out "${OUT_DIR}/vllm_l1/mmmu_pro_summary.json" \
    > "${OUT_DIR}/vllm_l1/mmmu_pro.log" 2>&1

  if [[ -f "${WORK_DIR}/data/eval_heldout_9axis.jsonl" ]]; then
    echo "  Running FULL HO9 (n=899) across all 4 GPUs..."
    python3 -u "${REPO_DIR}/scripts/eval/eval_ho9_vllm.py" \
      --input "${WORK_DIR}/data/eval_heldout_9axis.jsonl" \
      --endpoints "$ALL_EPS" --out-dir "${OUT_DIR}/vllm_l1" \
      --tag "${MODEL_TAG}_ho9" --effort medium --seed 17 --workers 48 \
      > "${OUT_DIR}/vllm_l1/ho9.log" 2>&1
  fi
  cleanup_vllm
  trap - EXIT
fi

if [[ "$STAGE" == "longctx" || "$STAGE" == "all" ]]; then
  echo "=== [STAGE 3/5] 4-GPU Sharded FULL AA-LCR (n=100) + FULL BEAM-128K (n=160) Two-Tier Residual SpliceMem ==="
  for suite in aa_lcr beam_128k; do
    echo "  Running FULL ${suite} (4 shards, --block-headers --zoom-k 20 --stratified-zoom --residual-l2)..."
    PIDS=()
    for s in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$s python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
        --suite "$suite" --model-path "$MERGED_DIR" --model-tag "${MODEL_TAG}_resl2_k20" \
        --shard-idx "$s" --num-shards 4 \
        --block-tokens 2048 --max-ctx-tokens 122000 \
        --encode-batch-size 8 --decode-batch-size 4 --max-new-tokens 6144 \
        --reasoning-effort high --temperature 1.0 --top-p 0.95 --top-k 64 --seed 2026 \
        --block-headers --zoom-k 20 --stratified-zoom --residual-l2 \
        --out-jsonl "${OUT_DIR}/longctx/${suite}_resl2_k20_shard${s}.jsonl" \
        > "${OUT_DIR}/longctx/${suite}_resl2_k20_shard${s}.log" 2>&1 &
      PIDS+=($!)
    done
    for p in "${PIDS[@]}"; do wait "$p"; done
    cat "${OUT_DIR}/longctx/${suite}_resl2_k20_shard"*.jsonl > "${OUT_DIR}/longctx/${suite}_resl2_k20_full.jsonl"
    echo "  FULL ${suite} complete: $(wc -l < "${OUT_DIR}/longctx/${suite}_resl2_k20_full.jsonl") rows"
  done
fi

if [[ "$STAGE" == "longbench" || "$STAGE" == "all" ]]; then
  echo "=== [STAGE 4/5] 4-GPU Sharded FULL LongBench External Grand Slam (2wikimqa, hotpotqa, multifieldqa_en, LB-v2) ==="
  for ds in 2wikimqa hotpotqa multifieldqa_en; do
    echo "  Running FULL LongBench ${ds} (4 shards, full + splice_all)..."
    PIDS=()
    for s in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$s python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
        --suite lb1 --dataset "$ds" --model-path "$MERGED_DIR" \
        --arms "full,splice_all" --max-new-tokens 256 --encode-batch-size 4 \
        --shard-idx "$s" --num-shards 4 \
        --out "${OUT_DIR}/longbench/lb1_${ds}_shard${s}.json" \
        > "${OUT_DIR}/longbench/lb1_${ds}_shard${s}.log" 2>&1 &
      PIDS+=($!)
    done
    for p in "${PIDS[@]}"; do wait "$p"; done
    python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
      --merge-shards "${OUT_DIR}/longbench/lb1_${ds}_shard"*.json \
      --out "${OUT_DIR}/longbench/lb1_${ds}_full.json"
  done

  echo "  Running FULL LongBench-v2 Multi-Document QA (n=56, 4 shards)..."
  PIDS=()
  for s in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$s python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
      --suite lb2 --domain "Multi-Document QA" --min-tokens 32768 --max-tokens 131072 \
      --model-path "$MERGED_DIR" --arms "full,splice_all" --max-new-tokens 512 --encode-batch-size 4 \
      --shard-idx "$s" --num-shards 4 \
      --out "${OUT_DIR}/longbench/lb2_mdqa_shard${s}.json" \
      > "${OUT_DIR}/longbench/lb2_mdqa_shard${s}.log" 2>&1 &
    PIDS+=($!)
  done
  for p in "${PIDS[@]}"; do wait "$p"; done
  python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
    --merge-shards "${OUT_DIR}/longbench/lb2_mdqa_shard"*.json \
    --out "${OUT_DIR}/longbench/lb2_mdqa_full.json"
fi

if [[ "$STAGE" == "controlled" || "$STAGE" == "all" ]]; then
  echo "=== [STAGE 5/5] Controlled Suites: ho250 3-seed (n=750) + AdvKV-120 (4 GPUs parallel) ==="
  PIDS=()
  if [[ -f "${WORK_DIR}/data/heldout_250.jsonl" ]]; then
    for idx_s in "0:17" "1:29" "2:43"; do
      g="${idx_s%%:*}"; sd="${idx_s##*:}"
      CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_splicemem_benchmark.py" \
        --data "${WORK_DIR}/data/heldout_250.jsonl" \
        --model-path "$MERGED_DIR" --revision "" \
        --max-new-tokens 384 --temperature 0.6 --top-p 0.95 --top-k 64 --seed "$sd" \
        --out "${OUT_DIR}/controlled/ho250_seed${sd}.json" \
        > "${OUT_DIR}/controlled/ho250_seed${sd}.log" 2>&1 &
      PIDS+=($!)
    done
  fi
  CUDA_VISIBLE_DEVICES=3 python3 -u "${REPO_DIR}/scripts/eval/eval_splicemem_adversarial_kv.py" \
    --model-path "$MERGED_DIR" --revision "" --seed 9901 \
    --out "${OUT_DIR}/controlled/advkv_120.json" \
    > "${OUT_DIR}/controlled/advkv_120.log" 2>&1 &
  PIDS+=($!)
  for p in "${PIDS[@]}"; do wait "$p"; done
fi

echo "=== FULL-SCALE ZERO-SHORTCUT EVALUATION (${MODEL_TAG}, stage=${STAGE}) COMPLETE! ==="

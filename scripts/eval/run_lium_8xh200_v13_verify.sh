#!/usr/bin/env bash
# Wave 13 Full 8x H200 Verification Suite on calm-fox-b3 (reuses warm /workspace/base!):
#   Phase 1 (~6 min, 8 GPUs parallel) — 6-Suite Zero-Regression Gate:
#     GPU 0: Dev-Splice-Hard-60 (exact parity check)
#     GPU 1: LongBench 2wikimqa (n=200, splice_all)
#     GPU 2: LongBench hotpotqa (n=200, splice_all)
#     GPU 3: LongBench multifieldqa_en (n=150, splice_all)
#     GPUs 4,5: Meta IFBench (n=300 full)
#     GPUs 6,7: Meta GPQA Diamond (n=198 full)
#   Phase 2 (~45 min, 8 GPUs parallel) — All 3 Meta Model-Card Boundary Suites:
#     GPUs 0,1: Two-Tier L1-SWA (1792 tok / 2 turns) OpenAI server (:40010) -> devdesk SWE-Bench Pro (n=10)
#     GPUs 2,3,4: AA-LCR (n=100, --block-headers, max_new=12288)
#     GPUs 5,6,7: BEAM-128K (8 matched convos = 160 Qs, --block-headers, max_new=8192)
set -euo pipefail

ADAPTER_DIR="${1:?Usage: $0 <adapter_checkpoint_dir> [port]}"
ROUTER_PORT="${2:-40010}"
REPO_DIR="/workspace/repo"
BASE_DIR="/workspace/base"
CAND_DIR="/workspace/cand_v13"
OUT_DIR="/workspace/out/v13_verify"
LB_DIR="/workspace/lb1_data"
EXTRACT_DIR="/workspace/aa_lcr_text"
mkdir -p "$OUT_DIR" "$LB_DIR" "$EXTRACT_DIR"

export HF_HOME=/workspace/hf_cache
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/scripts/eval:${REPO_DIR}/scripts/hf"

echo "=== [1/4] Install eval/server deps & merge winning v13-Omni LoRA -> BF16 ==="
pip install -q datasets fastapi uvicorn httpx nltk langdetect immutabledict 2>/dev/null || true
if [ ! -f "${CAND_DIR}/config.json" ]; then
  python3 -u "${REPO_DIR}/scripts/hf/merge_lora_to_bf16.py" \
    --base "$BASE_DIR" --lora "$ADAPTER_DIR" --out "$CAND_DIR"
fi

echo "=== [2/4] Pre-download LongBench, AA-LCR, BEAM-128K once ==="
python3 -u - "$LB_DIR" "$EXTRACT_DIR" << 'PY'
import pathlib, sys, zipfile
from huggingface_hub import hf_hub_download
from datasets import load_dataset

lb_dir, ex = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if not (lb_dir / "2wikimqa.jsonl").exists():
    zp = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
    with zipfile.ZipFile(zp, "r") as zf:
        for name in zf.namelist():
            for ds in ("2wikimqa.jsonl", "hotpotqa.jsonl", "multifieldqa_en.jsonl"):
                if name.endswith(ds):
                    (lb_dir / ds).write_bytes(zf.read(name))
    print("[data] LongBench extracted:", sorted(p.name for p in lb_dir.glob("*.jsonl")), flush=True)

hf_hub_download("ArtificialAnalysis/AA-LCR", "AA-LCR_Dataset.csv", repo_type="dataset")
if not (ex / ".extracted_ok").exists():
    zp = hf_hub_download("ArtificialAnalysis/AA-LCR", "extracted_text/AA-LCR_extracted-text.zip", repo_type="dataset")
    with zipfile.ZipFile(zp, "r") as zf:
        zf.extractall(ex)
    (ex / ".extracted_ok").write_text("ok")
ds = load_dataset("Mohammadta/BEAM", split="100K")
print(f"[data] AA-LCR + BEAM 100K ({len(ds)} convos) ready!", flush=True)
PY

echo "=== [3/4] PHASE 1: 6-Suite Zero-Regression Gate across ALL 8 H200s ==="
CUDA_VISIBLE_DEVICES=0 python3 -u "${REPO_DIR}/scripts/eval/eval_splicemem_benchmark.py" \
  --data "${REPO_DIR}/artifacts/splicemem/dev_splice_hard_60.jsonl" \
  --model-path "$CAND_DIR" --revision "" \
  --max-new-tokens 256 --temperature 0.0 --seed 17 \
  --out "${OUT_DIR}/dsh60_v13.json" > "${OUT_DIR}/dsh60.log" 2>&1 &

CUDA_VISIBLE_DEVICES=1 python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
  --suite lb1 --dataset 2wikimqa --data "${LB_DIR}/2wikimqa.jsonl" \
  --model-path "$CAND_DIR" --arms splice_all --max-new-tokens 256 \
  --out "${OUT_DIR}/lb1_2wikimqa_v13.json" > "${OUT_DIR}/lb1_2wiki.log" 2>&1 &

CUDA_VISIBLE_DEVICES=2 python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
  --suite lb1 --dataset hotpotqa --data "${LB_DIR}/hotpotqa.jsonl" \
  --model-path "$CAND_DIR" --arms splice_all --max-new-tokens 256 \
  --out "${OUT_DIR}/lb1_hotpotqa_v13.json" > "${OUT_DIR}/lb1_hotpot.log" 2>&1 &

CUDA_VISIBLE_DEVICES=3 python3 -u "${REPO_DIR}/scripts/eval/eval_longbench_external.py" \
  --suite lb1 --dataset multifieldqa_en --data "${LB_DIR}/multifieldqa_en.jsonl" \
  --model-path "$CAND_DIR" --arms splice_all --max-new-tokens 256 \
  --out "${OUT_DIR}/lb1_multifieldqa_v13.json" > "${OUT_DIR}/lb1_mfqa.log" 2>&1 &

for s in 0 1; do
  g=$((4 + s))
  CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_provider_benchmarks_splice.py" \
    --suite ifbench --model-path "$CAND_DIR" --model-tag v13_omni \
    --shard-idx $s --num-shards 2 --batch-size 32 --max-new-tokens 8192 \
    --out-jsonl "${OUT_DIR}/ifbench_v13_s${s}.jsonl" --out "${OUT_DIR}/ifbench_v13_s${s}.json" \
    > "${OUT_DIR}/ifbench_s${s}.log" 2>&1 &
done

for s in 0 1; do
  g=$((6 + s))
  CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_provider_benchmarks_splice.py" \
    --suite gpqa_diamond --model-path "$CAND_DIR" --model-tag v13_omni \
    --shard-idx $s --num-shards 2 --batch-size 32 --max-new-tokens 8192 \
    --out-jsonl "${OUT_DIR}/gpqa_v13_s${s}.jsonl" --out "${OUT_DIR}/gpqa_v13_s${s}.json" \
    > "${OUT_DIR}/gpqa_s${s}.log" 2>&1 &
done
wait

python3 -u "${REPO_DIR}/scripts/eval/eval_provider_benchmarks_splice.py" \
  --suite ifbench --merge-shards "${OUT_DIR}/ifbench_v13_s0.json" "${OUT_DIR}/ifbench_v13_s1.json" \
  --out "${OUT_DIR}/ifbench_v13_summary.json" || true
python3 -u "${REPO_DIR}/scripts/eval/eval_provider_benchmarks_splice.py" \
  --suite gpqa_diamond --merge-shards "${OUT_DIR}/gpqa_v13_s0.json" "${OUT_DIR}/gpqa_v13_s1.json" \
  --out "${OUT_DIR}/gpqa_v13_summary.json" || true

echo "=== PHASE 1 COMPLETE! Printing Zero-Regression Summary ==="
python3 -u - "$OUT_DIR" << 'PY'
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
for name in ("dsh60_v13.json", "lb1_2wikimqa_v13.json", "lb1_hotpotqa_v13.json", "lb1_multifieldqa_v13.json", "ifbench_v13_summary.json", "gpqa_v13_summary.json"):
    p = d / name
    if p.exists():
        j = json.loads(p.read_text())
        print(f"--- {name} ---", {k: v for k, v in j.items() if k not in ("items", "results", "records", "per_item")})
PY

echo "=== [4/4] PHASE 2: Launch Two-Tier SWE-Bench Server (:40010) + AA-LCR (GPUs 2-4) + BEAM-128K (GPUs 5-7) ==="
# GPUs 0,1: Two-Tier L1-SWA (1792 tok / 2 turns) + L2 13L-NoPE OpenAI workers + router on ROUTER_PORT
CUDA_VISIBLE_DEVICES=0 python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role worker --model-path "$CAND_DIR" --port 8100 \
  --two-tier-l1-tokens 1792 --two-tier-l1-turns 2 > "${OUT_DIR}/srv_w0.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role worker --model-path "$CAND_DIR" --port 8101 \
  --two-tier-l1-tokens 1792 --two-tier-l1-turns 2 > "${OUT_DIR}/srv_w1.log" 2>&1 &
python3 -u "${REPO_DIR}/scripts/hf/serve_splicemem_openai.py" \
  --role router --port "$ROUTER_PORT" \
  --workers "http://127.0.0.1:8100,http://127.0.0.1:8101" > "${OUT_DIR}/srv_router.log" 2>&1 &

# GPUs 2,3,4: AA-LCR (n=100, --block-headers, max_new=12288)
for s in 0 1 2; do
  g=$((2 + s))
  CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
    --suite aa_lcr --model-path "$CAND_DIR" --model-tag v13_omni \
    --extract-dir "$EXTRACT_DIR" --block-headers \
    --shard-idx $s --num-shards 3 --max-new-tokens 12288 \
    --out-jsonl "${OUT_DIR}/aa_lcr_v13_s${s}.jsonl" \
    > "${OUT_DIR}/aa_lcr_s${s}.log" 2>&1 &
done

# GPUs 5,6,7: BEAM-128K (exact matched 8 convos = 160 Qs, --block-headers, max_new=8192)
for s in 0 1 2; do
  g=$((5 + s))
  CUDA_VISIBLE_DEVICES=$g python3 -u "${REPO_DIR}/scripts/eval/eval_longctx_provider_splice.py" \
    --suite beam_128k --model-path "$CAND_DIR" --model-tag v13_omni \
    --block-headers --max-groups 8 \
    --shard-idx $s --num-shards 3 --max-new-tokens 8192 \
    --out-jsonl "${OUT_DIR}/beam_128k_v13_s${s}.jsonl" \
    > "${OUT_DIR}/beam_128k_s${s}.log" 2>&1 &
done

echo "PHASE 2 LAUNCHED ON ALL 8 H200s! Waiting for AA-LCR & BEAM shards..."
wait

#!/usr/bin/env bash
# Fast Bit-Exact VLM-Safe Merged-BF16 Dev-9 (180 items incl. VLM) Sweep on HF Jobs h200x4!
# Uses 1.04 GB/s Xet snapshot_download to local NVMe (/tmp/base, /tmp/loras) — ~12s per merge!
set -euo pipefail

CKPTS="${1:-checkpoint-200,checkpoint-250,checkpoint-300,checkpoint-350}"
LORA_REPO="${2:-Avifenesh/splicemem-v10-wonder-loras-private}"
OUT_TAG="${3:-v10_dev9_sweep}"
OUT_LOCAL="/tmp/dev9_sweep"
OUT_BUCKET="/mnt/halo/evals/${OUT_TAG}"
mkdir -p "$OUT_LOCAL" "$OUT_BUCKET" /tmp/vllm_logs

export HF_HOME=/tmp/hf_cache
python3 -u - "$LORA_REPO" "$CKPTS" << 'PY'
import sys, time
from huggingface_hub import snapshot_download
t0 = time.perf_counter()
lora_repo, ckpts = sys.argv[1], [c.strip() for c in sys.argv[2].split(",") if c.strip()]
print("[xet] Downloading pinned Muse-Glimmer-30B to local NVMe /tmp/base...", flush=True)
snapshot_download("meta-models/Muse-Glimmer-30B", revision="1297fd7dfeac4598948a5d15886968435c81c2b7", local_dir="/tmp/base")
print(f"[xet] Base ready in {time.perf_counter()-t0:.1f}s; fetching LoRAs {ckpts}...", flush=True)
t1 = time.perf_counter()
snapshot_download(lora_repo, local_dir="/tmp/loras", allow_patterns=[f"{c}/*" for c in ckpts])
print(f"[xet] LoRAs ready in {time.perf_counter()-t1:.1f}s", flush=True)
PY

TEMPLATE="/mnt/halo/repo/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
IFS=',' read -r -a CK_ARR <<< "$CKPTS"

for ck in "${CK_ARR[@]}"; do
  echo "============================================================"
  echo "=== [Dev-9 Sweep] Merging ${ck} into /tmp/merged_cur ==="
  echo "============================================================"
  rm -rf /tmp/merged_cur
  mkdir -p /tmp/merged_cur

  python3 -u - "/tmp/base" "/tmp/loras/${ck}" "/tmp/merged_cur" << 'PY'
import json, pathlib, shutil, sys, time
import torch
from safetensors.torch import load_file, save_file

t0 = time.perf_counter()
base_dir, lora_dir, out_dir = map(pathlib.Path, sys.argv[1:4])
cfg = json.loads((lora_dir / "adapter_config.json").read_text())
scale = float(cfg["lora_alpha"]) / float(cfg["r"])
lora_sd = load_file(str(lora_dir / "adapter_model.safetensors"), device="cuda:0")

pairs = {}
for k, v in lora_sd.items():
    if ".lora_A." in k:
        bk = k.removeprefix("base_model.model.").replace(".lora_A.weight", ".weight").replace(".original_attention.", ".")
        pairs.setdefault(bk, {})["A"] = v
    elif ".lora_B." in k:
        bk = k.removeprefix("base_model.model.").replace(".lora_B.weight", ".weight").replace(".original_attention.", ".")
        pairs.setdefault(bk, {})["B"] = v

assert len(pairs) > 0, "No LoRA pairs found!"
for p in base_dir.iterdir():
    if p.is_file() and not p.name.endswith(".safetensors"):
        shutil.copy2(p, out_dir / p.name)

matched = 0
for sf in sorted(base_dir.glob("*.safetensors")):
    sd = load_file(str(sf), device="cpu")
    for bk in list(sd.keys()):
        if bk in pairs:
            w = sd[bk].to("cuda:0", dtype=torch.float32)
            a = pairs[bk]["A"].to(torch.float32)
            b = pairs[bk]["B"].to(torch.float32)
            sd[bk] = (w + scale * (b @ a)).to(sd[bk].dtype).cpu()
            matched += 1
    save_file(sd, str(out_dir / sf.name), metadata={"format": "pt"})
    del sd
    torch.cuda.empty_cache()

assert matched == len(pairs), f"Matched {matched}/{len(pairs)} LoRA keys!"
print(f"[merge] {lora_dir.name}: bit-exact merged {matched} LoRA pairs (scale={scale}) in {time.perf_counter()-t0:.1f}s", flush=True)
PY

  PIDS=()
  for g in 0 1 2 3; do
    port=$((8001 + g))
    CUDA_VISIBLE_DEVICES=$g vllm serve /tmp/merged_cur \
      --host 127.0.0.1 --port "$port" \
      --served-model-name "meta-models/Muse-Glimmer-30B" \
      --dtype bfloat16 \
      --gpu-memory-utilization 0.88 \
      --max-model-len 16384 \
      --reasoning-parser muse_glimmer \
      --chat-template "$TEMPLATE" \
      > "/tmp/vllm_logs/${ck}_gpu${g}.log" 2>&1 &
    PIDS+=($!)
  done

  for idx in 0 1 2 3; do
    port=$((8001 + idx))
    pid="${PIDS[$idx]}"
    ready=0
    for i in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        ready=1
        break
      fi
      if ! kill -0 "$pid" 2>/dev/null; then
        echo "ERROR: vLLM process died immediately for ${ck} on GPU ${idx} (port ${port}):" >&2
        tail -n 60 "/tmp/vllm_logs/${ck}_gpu${idx}.log" >&2 || true
        for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
        exit 1
      fi
      sleep 2
    done
    if [[ "$ready" -ne 1 ]]; then
      echo "ERROR: vLLM timed out for ${ck} on port ${port}:" >&2
      tail -n 60 "/tmp/vllm_logs/${ck}_gpu${idx}.log" >&2 || true
      for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
      exit 1
    fi
  done
  echo "  4x vLLM ready for ${ck}! Running Dev-9 (180 items incl. VLM)..."

  python3 -u /mnt/halo/repo/scripts/eval/eval_ho9_vllm.py \
    --input /mnt/halo/data/eval_dev_fast.jsonl \
    --endpoints "http://127.0.0.1:8001,http://127.0.0.1:8002,http://127.0.0.1:8003,http://127.0.0.1:8004" \
    --model-id "meta-models/Muse-Glimmer-30B" \
    --image-dir /mnt/halo/data/images \
    --out-dir "$OUT_LOCAL" \
    --tag "dev9_v10_${ck}_seed17" \
    --effort medium --temperature 0.6 --max-tokens 3072 --seed 17 --workers 32

  cp -f "${OUT_LOCAL}/dev9_v10_${ck}_seed17_scorecard.json" "${OUT_BUCKET}/"
  cp -f "${OUT_LOCAL}/dev9_v10_${ck}_seed17_traces.jsonl" "${OUT_BUCKET}/"

  for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
  wait "${PIDS[@]}" 2>/dev/null || true
  sleep 2
done

rm -rf /tmp/merged_cur
echo "=== ALL DEV-9 CHECKPOINTS COMPLETE -> ${OUT_BUCKET} ==="
ls -lh "$OUT_BUCKET"

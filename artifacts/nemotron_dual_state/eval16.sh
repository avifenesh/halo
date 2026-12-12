#!/usr/bin/env bash
# Run one paired evaluation from the submission root on Halo 1.3.0.
set -euo pipefail
check_file() {
    python3 - "$1" "$2" <<'PYTHON'
import hashlib
import sys

with open(sys.argv[1], "rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != sys.argv[2]:
        raise SystemExit(f"Unexpected SHA-256 for {sys.argv[1]}")
PYTHON
}

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
check_file "artifacts/nemotron_dual_state/ultrachat_test_sft_16.jsonl" "45f1a2d5eb919ab39a4410a943649de8f9dac828f31443d386af0b3fd4b28a24"
model=$(python3 -c 'from huggingface_hub import snapshot_download
print(snapshot_download("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9", token=False))')
head=$(python3 -c 'from huggingface_hub import hf_hub_download
print(hf_hub_download("Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether", filename="model.safetensors", revision="81170f80ea4cfa4ba1673ca0183212a47ddf0fe7", token=False))')
check_file "$head" "838b871206457fda1231cc0e517e341a40d1672ab12fca2ed6c8245fa5a0fb87"
out=$(mktemp -d /tmp/nemotron-eval.XXXXXXXX)
python3 scripts/inference/run_k1_full_comparison.py \
    --model "$model" \
    --prompts-jsonl artifacts/nemotron_dual_state/ultrachat_test_sft_16.jsonl \
    --max-prompts 16 --max-new-tokens 128 --block-size 6 \
    --arm "v4_gqa_2200:$head:1:0" \
    --output-json "$out/result.json"
cat "$out/result.json"
printf '\nSaved %s\n' "$out/result.json"

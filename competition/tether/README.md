# Training Tether for Nemotron 3.5 Lightning 30B

I trained a separate draft head while the target stayed frozen. The submitted head has 61 tensors and 85,157,376 parameters. It reads the final hidden state and the target KV at layers 19, 26, 33 and 42. Token feedback reranks 64 candidates.

[Writeup](https://huggingface.co/spaces/Avifenesh/nemotron-tether) · [Measured head](https://huggingface.co/Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether/tree/81170f80ea4cfa4ba1673ca0183212a47ddf0fe7) · [Full training data](https://huggingface.co/datasets/Avifenesh/nemotron-tether-30b-replay)

## Score the released checkpoint

Use the public Halo Blackwell 1.3.0 image and one 96 GB RTX PRO 6000. Run from the root of the submission branch.

```bash
bash artifacts/nemotron_dual_state/eval16.sh
```

This downloads the pinned UltraChat test split, model and head without credentials. It scores Plain, release MTP, dynamic Tether and fixed K=6 in one process. The [three paired runs](../../artifacts/nemotron_dual_state/) used the same target, FP32 Mamba fix, prompts, greedy sampling and 128-token limit. The script took 255 seconds with cached downloads in a separate replay. The 2.016× result measures decode throughput. Fixed K=6 matched the entire Plain output on 6 of 16 prompts in each original run.

For fresh items, put one JSON object per line with a `prompt` string. The underlying scorer also accepts a newly retrained head. Set `TARGET` to the [target snapshot](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9), `PROMPTS` to the JSONL path and `HEAD_FILE` to the draft safetensors file.

```bash
PYTHONPATH="$PWD" python3 scripts/inference/run_k1_full_comparison.py \
  --model "$TARGET" --prompts-jsonl "$PROMPTS" --max-prompts 16 \
  --max-new-tokens 128 --block-size 6 --arm "v4_gqa_2200:$HEAD_FILE:1:0" \
  --output-json /tmp/tether-fresh.json
```

## Retrain the head

Use four 96 GB RTX PRO 6000 GPUs on one node with the same Halo image. Allow space for the 30B download and five full model checkpoints. Set `TETHER_WORK_DIR` to a large writable directory outside the checkout. It defaults to the system temporary directory. The launcher creates a new workspace there and keeps the checkpoints.

```bash
python3 competition/tether/train.py
```

The run starts from the frozen BF16 target. Each row below is a fresh launch of `PYTHONPATH=<source> torchrun --nproc_per_node=4 scripts/training/sft.py <config>`. The launcher substitutes local paths in the original configs. It loads the previous head weights and starts a new optimizer and cosine schedule each time. The global batch is 32, the training seed is 42, and reporting is off.

| Config and initial state | Updates | Peak LR | Warmup | Length | Train / validation | Trainer seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [A · six layers, target KV and SSM](arm_c_full_dual_state.yaml) | 350 | 0.001 | 30 | 2,048 | 4,014 / 82 | 371 |
| [B · A at 350](champion_v3_dual_state.yaml) | 1,100 | 0.00075 | 60 | 4,096 | 18,020 / 180 | 1,577 |
| [C · converted B at 1,100](v4_arm1_gqa_only.yaml) | 550 | 0.00055 | 35 | 4,096 | 18,020 / 180 | 796.1 |
| [D · C at 550](v4_arm1_gqa_only_2200.yaml) | 1,650 | 0.00028 | 60 | 4,096 | 18,020 / 180 | 2,277 |

The four trainer times total 5,021.1 seconds, about 84 minutes. Downloads, initialization, conversion and disk I/O add time. The two final stages account for 2,200 of the 3,650 updates. The single-stage example in `examples/sft` illustrates the architecture. The published checkpoint followed the four stages above.

Between B and C, [the conversion](train.py) keeps layers 2–5, renumbers them 0–3, removes the SSM readers and initializes the six token-feedback tensors with a CPU generator seeded at 42. I compared all 61 tensors against the original conversion using the saved B weights in the public image. They matched exactly. The launcher writes the final draft weights to `model.safetensors` in the new workspace.

### Source and limits

The implementation changed between stages. I reconstructed the source versions from the commit history and launch times. A uses [e08f369d](https://github.com/avifenesh/halo/commit/e08f369dd0e9c7837c9929e33e61c062398b52bf), B uses [e84d3b15](https://github.com/avifenesh/halo/commit/e84d3b1505ac111d2194724a6e2a5f2bc79ffbe3), and C and D use the Halo code at [f6335b5e](https://github.com/avifenesh/halo/commit/f6335b5e7db4b297e711838eff72580f58bf2759). The Halo source was unchanged at the next launch. Local patches recreate those versions in the temporary workspace and check [source hashes](source_checksums.json). No Git history, package installation or checkout changes are required.

[Training log excerpts](training.txt) show the four runs. The configs, input bytes and saved weights came from the training machine. The runs did not log a clean Git tree digest. I verified data reconstruction, source restoration and head conversion. I have not repeated all four training runs from a clean checkout. Hardware and kernel differences can affect the resulting weights.

Use `python3 competition/tether/train.py --prepare-only` to check the public data, code and rendered configs without GPUs. It skips model download and training.

## Training data

[The loader](../../scripts/data/prepare_tether_30b.py) verifies each original harvest, concatenates the rows in the order below, shuffles with Python seed 42 and checks the [input digests](data_checksums.json). It also restores the pilot input separately for A.

1. [Pilot generator](https://github.com/avifenesh/halo/blob/e08f369dd0e9c7837c9929e33e61c062398b52bf/scripts/data/harvest_nemotron_vllm_4gpu.py) collected 4,096 training prompts with 64 held out and a 640-token completion limit.
2. [Domain generator](https://github.com/avifenesh/halo/blob/e84d3b1505ac111d2194724a6e2a5f2bc79ffbe3/scripts/data/harvest_multidomain_nemotron_vllm.py) requested 12,000 examples with a 768-token completion limit and retained 11,998.
3. [Conversation generator](https://github.com/avifenesh/halo/blob/e84d3b1505ac111d2194724a6e2a5f2bc79ffbe3/scripts/data/harvest_multiturn_longctx_nemotron.py) added 1,600 multi-turn examples and 800 long prompts.

The target generated the assistant turns greedily in vLLM 0.32.0. The merged file has 18,494 rows and 15,352 distinct prompt hashes. Halo rejected 294 rows before splitting. The previous dataset export deduplicated prompt hashes and dropped the assistant reasoning field. The [replay dataset](https://huggingface.co/datasets/Avifenesh/nemotron-tether-30b-replay) preserves both. Its card gives prompt sources, versions and terms.

I selected the first 16 distinct user prompts between 48 and 3,000 characters from [UltraChat test_sft](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a). The [selection script](../../scripts/data/prepare_tether_eval.py) trims whitespace and checks for duplicates after lowercasing and collapsing whitespace. It checks the SHA-256 of the ordered JSONL file against the one I measured. I found no normalized exact match in the original training messages. The highest word five-gram Jaccard similarity to a training prompt was 0.077.

## Supporting experiments

The serving sweeps are separate measurements, one per cell. The server suite has 2,644 cells. The edge comparison has 738 paired or otherwise comparable cells. Four additional Tether cells had no matching Plain measurement under the simulated 24 GB cap. The three failed launches remain in the raw files. The 8B study is a transfer test with restricted weights under review. The 120B study used the [provider generator](../../scripts/data/harvest_120b_api_parallel.py), [request counts](api_counts.json) and [cached-state trainer](../../scripts/training/train_dual_state_cached_ddp.py). Neither extension is required for the 30B entry.

The [reference check](paper_checks.json) records my Firecrawl Research Index requests. The 120B generator takes a local seed directory through `TETHER_SEEDS_DIR` and provider credentials through environment variables. Those calls use paid services and are separate from training and scoring the entry.

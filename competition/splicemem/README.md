# SpliceMem training and evaluation notes

This directory packages the two-stage Halo 1.3.0 FSDP2 recipe for [`Avifenesh/Muse-Glimmer-30B-SpliceMem`](https://huggingface.co/Avifenesh/Muse-Glimmer-30B-SpliceMem/tree/b49bff3e54b3a9d676fec4a32c3653fe003959a0) and pins SHA-256 digests for the weights, training sets, and held-out evaluation files in `data_checksums.json`.

## Two-stage Halo 1.3.0 recipe

Both stages train a single rank-64, alpha-128 PEFT LoRA adapter on [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) at `1297fd7dfeac4598948a5d15886968435c81c2b7` through `scripts/training/distillation/self_distill.py` with `attn_implementation: splicemem_flex`. Each launch uses effective batch size 16 across four GPUs, BF16 precision, and `report_to: none`.

1. Stage 1 uses `competition/configs/splicemem_v10_wonder_fsdp2.yaml` on `train/train_v10_wonder_halo.jsonl.gz`, which contains `5,104` rows (`2,900` multi-format SpliceMem examples and `2,204` general replay examples) at `max_length: 9216` and `seed: 202610`. It runs `350` steps at peak learning rate `1.2e-5` with `sdpg_beta_base: 0.5`, `opd_exclude_eos: true`, and `reference_kl_coef: 0.30` via `disable_adapter()`.

2. Stage 2 uses `competition/configs/splicemem_v12_gold_fsdp2.yaml` warm-started from Stage 1 `checkpoint-350` on `train/train_v11_hidden_align_halo.jsonl.gz`, which holds `4,800` rows (`3,400` cross-block binding and multi-format examples plus `1,400` replay examples) at `seed: 202612`. It runs `250` steps in about 32 minutes on four B200 GPUs at peak learning rate `1.0e-5` with `sdpg_beta_base: 0.4`, `opd_exclude_eos: false`, `reference_kl_coef: 0.35`, and hidden-state alignment at global layers `15, 27, 39, 51`.

## Check inputs on CPU or launch training

~~~bash
# Verify dataset download, compressed + raw SHA-256 digests, row counts, and rendered configs on CPU:
python3 competition/splicemem/train.py --prepare-only

# Run both FSDP2 training stages on 4 GPUs inside halo:blackwell-1.3.0:
python3 competition/splicemem/train.py
~~~

## Paired evaluation

~~~bash
# Score both pinned Base Muse-Glimmer-30B and SpliceMem-v12-Gold on held-out ho250 (default seed 17):
bash artifacts/splicemem/eval_submission.sh

# Repeat across all three recorded seeds (17, 42, 137):
for s in 17 42 137; do
  bash artifacts/splicemem/eval_submission.sh --seed "$s"
done

# External THUDM/LongBench 2wikimqa (n=200, greedy BF16):
bash artifacts/splicemem/eval_submission.sh --suite lb1_2wikimqa
~~~

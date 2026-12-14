# Training SpliceMem for Muse-Glimmer-30B

I trained one rank-64, alpha-128 PEFT LoRA adapter on frozen [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) (`1297fd7dfeac4598948a5d15886968435c81c2b7`) in two Halo 1.3.0 FSDP2 runs. `data_checksums.json` pins SHA-256 hashes for the released weights, training inputs and held-out evaluation files.

[Writeup](https://huggingface.co/spaces/Avifenesh/muse-splicemem) · [Weights](https://huggingface.co/Avifenesh/Muse-Glimmer-30B-SpliceMem/tree/b49bff3e54b3a9d676fec4a32c3653fe003959a0) · [Data](https://huggingface.co/datasets/Avifenesh/splicemem-muse-glimmer-data) · [X post](https://x.com/avi_fenesh/status/2132341923494895736)

## Score the released adapter

Use `halo:blackwell-1.3.0` from the root of the submission branch.

~~~bash
bash artifacts/splicemem/eval_submission.sh
~~~

This downloads the pinned `Muse-Glimmer-30B` snapshot, the adapter and `heldout_250.jsonl` without credentials, checks their SHA-256 hashes and scores both models on seed `17`. Run it with `--seed 42` and `--seed 137` for the other two repeats, or pass `--suite lb1_2wikimqa` for external `THUDM/LongBench 2wikimqa` (`200` items, greedy BF16).

## Two-stage Halo 1.3.0 training

Both runs launch `scripts/training/distillation/self_distill.py` with `attn_implementation: splicemem_flex`, effective batch size `16` across four GPUs, BF16 and `report_to: none`.

1. Stage 1 runs `competition/configs/splicemem_v10_wonder_fsdp2.yaml` on `train/train_v10_wonder_halo.jsonl.gz` (`5,104` rows: `2,900` multi-format SpliceMem rows and `2,204` replay rows) at `max_length: 9216` and `seed: 202610`. It trains for `350` steps at peak learning rate `1.2e-5` with `sdpg_beta_base: 0.5`, `opd_exclude_eos: true` and `reference_kl_coef: 0.30` via `disable_adapter()`.
2. Stage 2 runs `competition/configs/splicemem_v12_gold_fsdp2.yaml` starting from Stage 1 `checkpoint-350` on `train/train_v11_hidden_align_halo.jsonl.gz` (`4,800` rows: `3,400` cross-block binding rows and `1,400` replay rows) at `seed: 202612`. It trains for `250` steps (about 32 minutes on four B200 GPUs) at peak learning rate `1.0e-5` with `sdpg_beta_base: 0.4`, `opd_exclude_eos: false`, `reference_kl_coef: 0.35` and hidden-state alignment at global layers `15, 27, 39, 51`.

~~~bash
# Check downloads, hashes, row counts and rendered configs on CPU:
python3 competition/splicemem/train.py --prepare-only

# Run both FSDP2 stages on four GPUs inside halo:blackwell-1.3.0:
python3 competition/splicemem/train.py
~~~

# Tether for Nemotron 3.5 Lightning

- Team lead: @avifenesh
- Track: `ft-nemotron` · Partner tracks: `firecrawl`, `nebius`, `baseten`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Public fork branch: [ft-nemotron-dualstate](https://github.com/avifenesh/halo/tree/ft-nemotron-dualstate)

[Interactive results and reproduction guide](https://huggingface.co/spaces/Avifenesh/nemotron-tether) · [X thread](https://x.com/avi_fenesh/status/2131683060290564376)

## What changed and why

A drafter that keeps its own KV cache takes memory from every request I serve. At high concurrency I wanted that space for more requests. Nemotron 3.5 Lightning 30B already stores the context, and it runs nine more layers after its last attention layer.

I froze Nemotron and trained Tether in Halo. It starts with the final hidden state and the latest token. Each of its four layers learns to query one of Nemotron’s attention caches at layers 19, 26, 33 and 42. Tether drafts in parallel and uses the preceding guess to rerank 64 candidates at each later position. The 85.16M head needs no separate KV cache.

## Result

I ran Halo 1.3.0 on one 96 GB RTX PRO 6000 Blackwell. I used greedy BF16 decoding, batch size one, 16 held-out UltraChat prompts and up to 128 new tokens. The training seed was 42.

| Method | Mean decode tok/s ± SD over three runs | Full matches to Plain per run |
|---|---:|---:|
| Plain | 40.585 ± 0.158 | 16/16 |
| Release MTP | 49.400 ± 0.147 | 4/16 |
| Tether dynamic | 72.266 ± 0.160 | 5/16 |
| Tether K=6 | 81.818 ± 0.529 | 6/16 |

K=6 reached 2.016× Plain. Its largest first-split log-probability gap was 1.25, above the test threshold of 1.0. The outputs differ even with the [FP32 Mamba fix](https://github.com/huggingface/transformers/pull/51892).

## How to reproduce

From the submission root, run this once per repeat on one RTX PRO 6000 in the Halo 1.3.0 Blackwell image.

```bash
bash artifacts/nemotron_dual_state/eval16.sh
```

The [evaluation script](../artifacts/nemotron_dual_state/eval16.sh) pins the target and the head. It [rebuilds the 16 prompts](../scripts/data/prepare_tether_eval.py) from [UltraChat test_sft](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/blob/8049631c405ae6576f93f445c6b8166f76f5505a/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet) and checks their SHA-256 before loading the model. In a separate InstaBox replay with cached downloads, stock Halo ran Plain at 31.08 tok/s. The submitted checkout ran Plain at 30.42 and K=6 at 62.22 with 7/16 full matches in 255 seconds.

To retrain on four RTX PRO 6000 GPUs, run `python3 competition/tether/train.py`. I trained a six-layer precursor for 350 and 1,100 steps. I kept its last four draft layers, removed the SSM readers, added token feedback and trained for 550 and 1,650 more steps. The [full inputs](https://huggingface.co/datasets/Avifenesh/nemotron-tether-30b-replay) preserve 18,494 rows with 15,352 distinct prompt hashes. The [recipe and logs](tether/README.md) document the two learning-rate schedules for the final head, the data checks and the limits of my reconstruction.

## Limits

In the separate vLLM 0.32.0 sweep, dynamic Tether averaged 688.83 tok/s geometrically over 116 workloads. DSpark reached 666.89 and Plain 531.44. At 512 prompt tokens DSpark led for one client. At 128 clients fixed K=2 reached 3,334.90 tok/s against 2,644.06 for dynamic. The 8B and 120B numbers are transfer tests. I restricted 8B weight access while I check the base license.

## Sources

[Prior work, data sources and partner usage](submission.yaml) · [Session excerpts](tether/trajectories.tar.gz) · [Serving runs](../artifacts/nemotron_dual_state/)

## Acknowledgment

- Rules read and accepted by: `@avifenesh`, `2026-12-09`

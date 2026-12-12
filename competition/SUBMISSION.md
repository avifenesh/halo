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

The command pins the [target](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) and [drafter](https://huggingface.co/Avifenesh/Nemotron-3.5-Lightning-30B-A3B-Tether/tree/81170f80ea4cfa4ba1673ca0183212a47ddf0fe7). The [manifest](submission.yaml) also includes a Plain-only path for stock Halo. The table uses the paired measurements with the FP32 fix.

In a separate check on an InstaBox RTX PRO 6000 Server Edition, stock Halo ran Plain at 31.08 tok/s. The submitted checkout ran Plain at 30.42 and Tether K=6 at 62.22 tok/s (2.05×), with 7/16 full matches. The submitted command took 4.25 minutes with the downloads cached. The table above uses the original three runs.

## Limits

In the separate vLLM 0.32.0 sweep, dynamic Tether averaged 688.83 tok/s geometrically over 116 workloads. DSpark reached 666.89 and Plain 531.44. At 512 prompt tokens DSpark led for one client. At 128 clients fixed K=2 reached 3,334.90 tok/s against 2,644.06 for dynamic. The third reserved slot may have forced a second wave.

## What it builds on

[DFlash](https://arxiv.org/abs/2602.06036) · [Adjacent causal injection](https://arxiv.org/abs/2609.36173) · [AngelSpec](https://arxiv.org/abs/2607.25852) · [D-PACE](https://arxiv.org/abs/2605.18810) · [Multi-token prediction](https://arxiv.org/abs/2610.38331) · [HybridSpec](https://arxiv.org/abs/2611.04055) · [ReplaySSM](https://arxiv.org/abs/2610.13778) · [MoE-Spec](https://arxiv.org/abs/2602.16052)

## Acknowledgment

- Rules read and accepted by: `@avifenesh`, `2026-12-09`

---
title: SpliceMem — Live 13L-NoPE Zero-RoPE KV Splicing Playground
emoji: ⚡
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
---

# #3 SpliceMem — Live Zero-RoPE 13L-NoPE KV Splicing Playground

Interactive live GPU playground for **SpliceMem-v12-Gold** (`meta-models/Muse-Glimmer-30B`, White Circle Halo Post-Training Competition, track `ft-meta`, team lead `@avifenesh`).

Demonstrates live on GPU:
- **4.0× Block KV Compression** (retaining ONLY Glimmer's 13 literal NoPE global layers `{3,7,...,51}`, dropping all 39 local SWA-RoPE layers)
- **Order-Free Permutation Invariance** (side-by-side Full 52L vs SpliceMem 13L Order A vs Reversed Order B with zero re-encoding)
- **Live O(1) Single-Block KV Hot-Swap** (mutate any single block and re-encode only that block while leaving the other `N-1` blocks untouched)

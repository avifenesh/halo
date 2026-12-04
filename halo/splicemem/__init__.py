"""Native Halo 1.3.0 integration for #3 SpliceMem: Zero-RoPE, SWA-Dropped, Order-Free Global-KV Memory Splicing.

Implements Architectural Privileged Self-Distillation on top of Halo's DistributedSelfDistillationTrainer + FSDP2:
  - Student branch: independent per-block Global-NoPE FlexAttention BlockMask + SWA block-KV drop + restarted positions
  - Teacher branch: Full 52-layer causal + SWA FlexAttention BlockMask + monotonic positions (privileged full context)
  - Replay KL anchor: adapter-disabled base forward on general/coding/VLM replay rows (zero extra model VRAM)
"""

from halo.splicemem.collator import SpliceMemSelfDistillCollator
from halo.splicemem.flex_attention import (
    build_full_flex_masks,
    build_position_ids_splice,
    build_splice_flex_masks,
    build_splicemem_batch_masks,
    register_splicemem_flex,
)

__all__ = [
    "SpliceMemSelfDistillCollator",
    "build_full_flex_masks",
    "build_position_ids_splice",
    "build_splice_flex_masks",
    "build_splicemem_batch_masks",
    "register_splicemem_flex",
]

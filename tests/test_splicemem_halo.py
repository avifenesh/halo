"""Unit & CUDA integration tests for native Halo 1.3.0 SpliceMem (HALO_SPLICEMEM=1)."""

from __future__ import annotations

import os
import unittest

import torch

from halo.data.collators.self_distill import require_aligned_responses
from halo.env import (
    env_pinned,
    splicemem_adapter_ref_kl,
    splicemem_concise_opd_scale,
    splicemem_enabled,
    splicemem_perm_aug,
)
from halo.splicemem.collator import SpliceMemSelfDistillCollator
from halo.splicemem.flex_attention import (
    build_full_flex_masks,
    build_position_ids_splice,
    build_splice_flex_masks,
    build_splicemem_batch_masks,
    register_splicemem_flex,
)


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [10 + (ord(c) % 200) for c in text]
        return type("TokOut", (), {"input_ids": ids})()


class TestSpliceMemHalo(unittest.TestCase):
    def test_env_defaults_off(self):
        with env_pinned("HALO_SPLICEMEM", ""):
            self.assertFalse(splicemem_enabled())
        with env_pinned("HALO_SPLICEMEM", "1"):
            self.assertTrue(splicemem_enabled())
        self.assertEqual(splicemem_concise_opd_scale(), 0.0)
        self.assertTrue(splicemem_perm_aug())
        self.assertTrue(splicemem_adapter_ref_kl())

    def test_position_ids_restarted_per_block(self):
        pos = build_position_ids_splice(prefix_len=4, block_lens=[3, 5], total_len=15)
        self.assertEqual(pos, [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 4, 5, 6])

    def test_collator_splice_and_replay_aligned(self):
        tok = _DummyTokenizer()
        col = SpliceMemSelfDistillCollator(tok, max_length=512, perm_aug=True, concise_opd_scale=0.0, seed=42)
        self.assertTrue(col.builds_teacher_branch)

        sp_row = {
            "prefix": "SYS:",
            "blocks": ["BLK_A_111", "BLK_B_222", "BLK_C_333"],
            "question": "Which?",
            "raw_completion": " to=user<|message|>BLK_B<|eot|>",
            "concise_target": True,
        }
        b_sp = col([sp_row])
        require_aligned_responses(b_sp)
        self.assertEqual(int(b_sp["splicemem_meta"][0, 0]), 1)
        self.assertEqual(float(b_sp["splicemem_opd_scale"][0]), 0.0)
        self.assertEqual(float(b_sp["splicemem_ref_scale"][0]), 0.0)
        # Student restarts positions at blocks; teacher is monotonic
        self.assertEqual(b_sp["teacher_position_ids"][0].tolist(), list(range(b_sp["input_ids"].size(1))))
        self.assertNotEqual(b_sp["position_ids"][0].tolist(), b_sp["teacher_position_ids"][0].tolist())

        rp_row = {
            "blocks": None,
            "messages": [
                {"role": "user", "content": "Write smallest_num in Python."},
                {"role": "assistant", "reasoning_content": "Use min.", "content": "```python\ndef smallest_num(xs): return min(xs)\n```"},
            ],
        }
        b_rp = col([rp_row])
        require_aligned_responses(b_rp)
        self.assertEqual(int(b_rp["splicemem_meta"][0, 0]), 0)
        self.assertEqual(float(b_rp["splicemem_opd_scale"][0]), 0.0)
        self.assertEqual(float(b_rp["splicemem_ref_scale"][0]), 1.0)
        self.assertEqual(b_rp["position_ids"][0].tolist(), b_rp["teacher_position_ids"][0].tolist())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FlexAttention equivalence test")
    def test_flex_matches_dense_dual_masks_cuda(self):
        device = torch.device("cuda:0")
        register_splicemem_flex()
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        flex_fn = ALL_ATTENTION_FUNCTIONS["splicemem_flex"]
        prefix_len, block_lens, qc_len, sw = 32, [64, 48, 80], 40, 64
        total_len = prefix_len + sum(block_lens) + qc_len
        meta = torch.tensor([[1, prefix_len, *block_lens]], device=device, dtype=torch.long)
        st_masks, te_masks = build_splicemem_batch_masks(meta, total_len, sw, device)

        # Build dense reference masks
        block_id = [0] * prefix_len
        pos_list = list(range(prefix_len))
        for bi, bl in enumerate(block_lens, start=1):
            block_id.extend([bi] * bl)
            pos_list.extend(range(prefix_len, prefix_len + bl))
        q_bid = len(block_lens) + 1
        block_id.extend([q_bid] * qc_len)
        pos_list.extend(range(prefix_len, prefix_len + qc_len))
        bid = torch.tensor(block_id, device=device)
        pos = torch.tensor(pos_list, device=device)
        idx = torch.arange(total_len, device=device)
        q_i, k_i = idx[:, None], idx[None, :]
        g_allow = (q_i >= k_i) & ((bid[k_i] == 0) | (bid[q_i] == bid[k_i]) | (bid[q_i] == q_bid))
        l_allow = (q_i >= k_i) & ((pos[q_i] - pos[k_i]) < sw) & ((bid[k_i] == 0) | (bid[q_i] == bid[k_i]))

        torch.manual_seed(0)
        q = torch.randn(1, 8, total_len, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 2, total_len, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 2, total_len, 128, device=device, dtype=torch.bfloat16)
        dummy_mod = type("M", (), {"training": False})()

        for name, allow in [("full_attention", g_allow), ("sliding_attention", l_allow)]:
            out_flex, _ = flex_fn(dummy_mod, q, k, v, st_masks[name])
            dense_mask = torch.where(allow, 0.0, float("-inf")).to(torch.bfloat16)[None, None]
            out_ref = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=dense_mask, enable_gqa=True
            ).transpose(1, 2).contiguous()
            max_diff = (out_flex - out_ref).abs().max().item()
            self.assertLess(max_diff, 0.03, f"{name} Flex vs dense mismatch: {max_diff}")

        # Verify teacher full masks also run cleanly
        out_tg, _ = flex_fn(dummy_mod, q, k, v, te_masks["full_attention"])
        self.assertEqual(tuple(out_tg.shape), (1, total_len, 8, 128))


if __name__ == "__main__":
    unittest.main()

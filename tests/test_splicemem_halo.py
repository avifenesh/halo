"""Unit & CUDA integration tests for native Halo 1.3.0 SpliceMem (HALO_SPLICEMEM=1)."""

from __future__ import annotations

import os
import unittest

import torch

from halo.data.collators.self_distill import require_aligned_responses
from halo.data.collators.splicemem import SpliceMemSelfDistillCollator
from halo.env import (
    env_pinned,
    splicemem_adapter_ref_kl,
    splicemem_concise_opd_scale,
    splicemem_enabled,
    splicemem_hidden_align_coef,
    splicemem_hidden_align_layers,
    splicemem_init_adapter,
    splicemem_perm_aug,
    splicemem_residual_l2_prob,
)
from halo.models.attention.splicemem_flex import (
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
        self.assertEqual(splicemem_hidden_align_coef(), 0.0)
        self.assertEqual(splicemem_hidden_align_layers(), ())
        self.assertEqual(splicemem_init_adapter(), "")
        self.assertEqual(splicemem_residual_l2_prob(), 0.0)
        with env_pinned("HALO_SPLICEMEM_HIDDEN_ALIGN_COEF", "0.5"):
            self.assertAlmostEqual(splicemem_hidden_align_coef(), 0.5)
        with env_pinned("HALO_SPLICEMEM_HIDDEN_ALIGN_LAYERS", "15,27,39"):
            self.assertEqual(splicemem_hidden_align_layers(), (15, 27, 39))
        with env_pinned("HALO_SPLICEMEM_RESIDUAL_L2_PROB", "0.35"):
            self.assertAlmostEqual(splicemem_residual_l2_prob(), 0.35)

    def test_hidden_align_pair_and_decoder_layers(self):
        from halo.trainers.distillation.self_distillation import _find_decoder_layers, _hidden_align_pair

        torch.manual_seed(0)
        ht = torch.randn(1, 12, 64)
        loss_zero, cos_one = _hidden_align_pair(ht.clone(), ht)
        self.assertAlmostEqual(float(loss_zero.item()), 0.0, places=5)
        self.assertAlmostEqual(float(cos_one.item()), 1.0, places=5)

        hs = (ht + 0.3 * torch.randn_like(ht)).requires_grad_(True)
        loss_pos, cos_sub = _hidden_align_pair(hs, ht)
        self.assertGreater(float(loss_pos.item()), 0.0)
        self.assertLess(float(cos_sub.item()), 1.0)
        loss_pos.backward()
        self.assertIsNotNone(hs.grad)
        self.assertTrue(torch.isfinite(hs.grad).all())

        # Verify multimodal backbone wrapper discovery (model.language_model.layers)
        layers = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(4)])
        mm = type("MM", (), {"language_model": type("LM", (), {"layers": layers})()})()
        self.assertIs(_find_decoder_layers(mm), layers)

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

    def test_residual_l2_collator_and_exact_masks(self):
        tok = _DummyTokenizer()
        col = SpliceMemSelfDistillCollator(tok, max_length=512, perm_aug=True, residual_l2_prob=1.0, seed=7)
        sp_row = {
            "prefix": "SYS:",
            "blocks": ["BLK_0_AAAA", "BLK_1_BBBB", "BLK_2_CCCC", "BLK_3_DDDD"],
            "question": "Compare?",
            "raw_completion": " to=user<|message|>OK<|eot|>",
            "canonical_teacher_order": True,
            "evidence_block_indices": [1, 3],
        }
        b = col([sp_row])
        require_aligned_responses(b)
        self.assertEqual(int(b["splicemem_meta"][0, 0]), 2)
        prefix_len = int(b["splicemem_meta"][0, 1])
        l1_len = int(b["splicemem_meta"][0, 2])
        l2_lens = [int(x) for x in b["splicemem_meta"][0, 3:].tolist() if int(x) > 0]
        self.assertGreater(l1_len, 0)
        self.assertGreater(len(l2_lens), 0)
        total_len = b["input_ids"].size(1)
        st_masks, _ = build_splicemem_batch_masks(b["splicemem_meta"], total_len, sw=64, device=torch.device("cpu"))
        g_m = st_masks["full_attention"][0, 0]
        l_m = st_masks["sliding_attention"][0, 0]
        l2_end = prefix_len + sum(l2_lens)
        l1_end = l2_end + l1_len
        q_pos = l1_end
        # Query MUST see ALL L2 + L1 tokens in Global 13L, MUST see L1 in SWA, and MUST NOT see L2 in SWA!
        self.assertTrue(bool(g_m[q_pos, prefix_len:l2_end].all()))
        self.assertTrue(bool(g_m[q_pos, l2_end:l1_end].all()))
        self.assertFalse(bool(l_m[q_pos, prefix_len:l2_end].any()))
        self.assertTrue(bool(l_m[q_pos, l2_end:l1_end].all()))
        # L1 tokens MUST NOT see L2 tokens even in Global 13L (exact match to Full-52L L1 prefill before L2 splice!)
        self.assertFalse(bool(g_m[l2_end:l1_end, prefix_len:l2_end].any()))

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

        # Verify mode=2 (Mixed-Tier Residual-L2: L2 13L-NoPE + L1 Full-52L) FlexAttention matches exact dense mask!
        l2_lens, l1_len = [64, 48], 80
        meta_m2 = torch.tensor([[2, prefix_len, l1_len, *l2_lens]], device=device, dtype=torch.long)
        st_m2, _ = build_splicemem_batch_masks(meta_m2, total_len, sw, device)
        bid2 = [0] * prefix_len
        pos2 = list(range(prefix_len))
        for bi, bl in enumerate(l2_lens, start=1):
            bid2.extend([bi] * bl)
            pos2.extend(range(prefix_len, prefix_len + bl))
        l1_bid2 = len(l2_lens) + 1
        q_bid2 = len(l2_lens) + 2
        bid2.extend([l1_bid2] * l1_len)
        pos2.extend(range(prefix_len, prefix_len + l1_len))
        bid2.extend([q_bid2] * qc_len)
        pos2.extend(range(prefix_len + l1_len, prefix_len + l1_len + qc_len))
        bid2_t = torch.tensor(bid2, device=device)
        pos2_t = torch.tensor(pos2, device=device)
        g2_allow = (q_i >= k_i) & ((bid2_t[k_i] == 0) | (bid2_t[q_i] == bid2_t[k_i]) | (bid2_t[q_i] == q_bid2))
        l2_allow = (
            (q_i >= k_i)
            & ((pos2_t[q_i] - pos2_t[k_i]) < sw)
            & (
                (bid2_t[k_i] == 0)
                | (bid2_t[q_i] == bid2_t[k_i])
                | ((bid2_t[q_i] == q_bid2) & (bid2_t[k_i] == l1_bid2))
            )
        )
        for name, allow in [("full_attention", g2_allow), ("sliding_attention", l2_allow)]:
            out_flex2, _ = flex_fn(dummy_mod, q, k, v, st_m2[name])
            dense_mask2 = torch.where(allow, 0.0, float("-inf")).to(torch.bfloat16)[None, None]
            out_ref2 = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=dense_mask2, enable_gqa=True
            ).transpose(1, 2).contiguous()
            max_diff2 = (out_flex2 - out_ref2).abs().max().item()
            self.assertLess(max_diff2, 0.03, f"mode=2 {name} Flex vs dense mismatch: {max_diff2}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for short/long backward FlexAttention test")
    def test_short_and_long_gqa16_backward_cuda(self):
        """Regression test for PyTorch 2.11 Inductor flex_decoding NoValidChoicesError on L < 128 & GQA-16."""
        device = torch.device("cuda:0")
        register_splicemem_flex()
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        flex_fn = ALL_ATTENTION_FUNCTIONS["splicemem_flex"]
        dummy_mod = type("M", (), {"training": True})()

        for seq_len, sw in [(48, 2048), (96, 2048), (127, 2048), (128, 2048), (256, 2048), (320, 2048), (2176, 2048)]:
            # Test replay (0), pure splice (1), and mixed-tier residual-L2 (2) with Glimmer's GQA-16 (32Q, 2KV, 128D)
            for is_sp in (0, 1, 2):
                if is_sp == 1:
                    p = min(16, seq_len // 4)
                    b1 = max(8, (seq_len - p) // 3)
                    b2 = max(8, (seq_len - p) // 3)
                    meta = torch.tensor([[1, p, b1, b2]], device=device, dtype=torch.long)
                elif is_sp == 2:
                    p = min(16, seq_len // 4)
                    l1 = max(8, (seq_len - p) // 3)
                    b1 = max(8, (seq_len - p - l1) // 2)
                    meta = torch.tensor([[2, p, l1, b1]], device=device, dtype=torch.long)
                else:
                    meta = torch.tensor([[0, 0]], device=device, dtype=torch.long)
                st_masks, te_masks = build_splicemem_batch_masks(meta, seq_len, sw, device)
                for mdict in (st_masks, te_masks):
                    for layer_type in ("full_attention", "sliding_attention"):
                        q = torch.randn(1, 32, seq_len, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
                        k = torch.randn(1, 2, seq_len, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
                        v = torch.randn(1, 2, seq_len, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
                        out, _ = flex_fn(dummy_mod, q, k, v, mdict[layer_type])
                        self.assertEqual(tuple(out.shape), (1, seq_len, 32, 128))
                        out.float().square().mean().backward()
                        self.assertTrue(torch.isfinite(q.grad).all(), f"Non-finite q.grad L={seq_len} sp={is_sp} {layer_type}")
                        self.assertTrue(torch.isfinite(k.grad).all(), f"Non-finite k.grad L={seq_len} sp={is_sp} {layer_type}")
                        self.assertTrue(torch.isfinite(v.grad).all(), f"Non-finite v.grad L={seq_len} sp={is_sp} {layer_type}")


if __name__ == "__main__":
    unittest.main()

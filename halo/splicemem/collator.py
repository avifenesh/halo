"""SpliceMem collator for Halo 1.3.0 DistributedSelfDistillationTrainer.

Supports mixed JSONL corpora containing both:
  1. Independent multi-block SpliceMem rows (``blocks`` non-empty): dynamic per-epoch random block permutation,
     restarted per-block ``position_ids`` on the student branch, monotonic ``teacher_position_ids`` on the privileged
     full-context teacher branch, and exact ``splicemem_meta`` for on-device FlexAttention BlockMask construction.
  2. General / coding / 9-subject replay rows (``blocks`` empty/None): standard monotonic full-context causal+SWA on
     both branches, ``splicemem_opd_scale=0.0`` and ``splicemem_ref_scale=1.0`` so general capabilities stay anchored
     to the frozen base policy via Halo's reference KL term without interfering with SpliceMem adaptation.
"""

from __future__ import annotations

import random
from typing import Any

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.splicemem.flex_attention import build_position_ids_splice


def _render_replay_row(row: dict[str, Any]) -> tuple[str, str]:
    """Normalize any replay row (raw prompt+raw_completion, messages list, or prompt+content) into (prompt, ans)."""
    if row.get("prompt") and isinstance(row["prompt"], str) and row.get("raw_completion"):
        prompt = row["prompt"]
        ans = str(row["raw_completion"])
        if ans and not ans.endswith(("<|eot|>", "<|end_of_text|>")):
            ans = ans + "<|eot|>"
        return prompt, ans

    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        sys_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "system"), "")
        u_txt = next((str(m.get("content", "")) for m in msgs if m.get("role") == "user"), "")
        a_msg = next((m for m in msgs if m.get("role") == "assistant"), {})
        rc = str(a_msg.get("reasoning_content") or "").strip()
        ct = str(a_msg.get("content") or "").strip()
        eff = str(row.get("reasoning_effort") or "medium")
        if sys_txt:
            sys_block = (
                sys_txt
                if "# Valid recipients:" in sys_txt
                else f'{sys_txt}\n\n# Valid recipients: "self", "user".'
            )
        else:
            sys_block = f'Reasoning strength: {eff}.\n\n# Valid recipients: "self", "user".'
        prompt = (
            f"<|begin_of_text|><|start|>system<|message|>{sys_block}<|eot|>"
            f"<|start|>user<|message|>{u_txt}<|eot|><|start|>assistant"
        )
        ans = (
            f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{ct}<|eot|>"
            if rc
            else f" to=user<|message|>{ct}<|eot|>"
        )
        return prompt, ans

    prompt = str(row.get("prompt") or "")
    if not prompt.startswith("<|begin_of_text|>"):
        eff = str(row.get("reasoning_effort") or "medium")
        prompt = (
            f"<|begin_of_text|><|start|>system<|message|>Reasoning strength: {eff}.\n"
            '# Valid recipients: "self", "user".<|eot|>'
            f"<|start|>user<|message|>{prompt}<|eot|><|start|>assistant"
        )
    rc = str(row.get("reasoning_content") or "").strip()
    ct = str(
        row.get("content") or row.get("answer") or row.get("assistant_response") or row.get("completion") or ""
    ).strip()
    ans = str(row.get("raw_completion") or "") or (
        f" to=self<|message|>{rc}<|eom|><|start|>assistant to=user<|message|>{ct}<|eot|>"
        if rc
        else f" to=user<|message|>{ct}<|eot|>"
    )
    if ans and not ans.endswith(("<|eot|>", "<|end_of_text|>")):
        ans = ans + "<|eot|>"
    return prompt, ans


class SpliceMemSelfDistillCollator:
    """Dynamic SpliceMem dual-branch collator compatible with ``DistributedSelfDistillationTrainer``."""

    builds_teacher_branch: bool = True

    def __init__(
        self,
        tokenizer,
        *,
        max_length: int,
        perm_aug: bool = True,
        concise_opd_scale: float = 0.0,
        residual_l2_prob: float = 0.0,
        seed: int = 2026,
    ):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.perm_aug = bool(perm_aug)
        self.concise_opd_scale = float(concise_opd_scale)
        self.residual_l2_prob = float(residual_l2_prob)
        self._rng = random.Random(seed)

    def _encode_single(self, row: dict[str, Any]) -> dict[str, torch.Tensor]:
        blocks = row.get("blocks")
        has_blocks = isinstance(blocks, list) and len(blocks) > 0

        if has_blocks:
            prefix = str(row.get("prefix") or "")
            canon_blocks = [str(b) for b in blocks]
            q_str = str(row["query_suffix"]) if row.get("query_suffix") else f"\nQuestion: {row['question']}<|eot|><|start|>assistant"
            ans = str(row.get("raw_completion") or row.get("assistant_response") or "")
            if ans and not ans.endswith(("<|eot|>", "<|end_of_text|>")):
                ans = ans + "<|eot|>"

            p_ids = self.tokenizer(prefix, add_special_tokens=False).input_ids
            canon_b_ids = [self.tokenizer(b, add_special_tokens=False).input_ids for b in canon_blocks]
            q_ids = self.tokenizer(q_str, add_special_tokens=False).input_ids
            a_ids = self.tokenizer(ans, add_special_tokens=False).input_ids

            # Order-privileged self-distillation: when canonical_teacher_order=True, teacher sees the exact
            # same kept blocks in canonical chronological/document/turn order with monotonic RoPE + full 52L SWA,
            # while student sees them randomly permuted under restarted-RoPE 13L-NoPE. Because total block length
            # is invariant under permutation, q_start and every query_suffix+completion token stay 100% aligned!
            canon_teacher = bool(row.get("canonical_teacher_order", False))
            if canon_teacher:
                b_ids_for_fit = canon_b_ids
            else:
                b_ids_for_fit = list(canon_b_ids)
                if self.perm_aug and len(b_ids_for_fit) > 1:
                    self._rng.shuffle(b_ids_for_fit)

            # Fit within max_length while keeping prefix + query + completion intact (drop trailing overflow blocks if any)
            budget = self.max_length - len(p_ids) - len(q_ids) - len(a_ids)
            kept_canon: list[list[int]] = []
            used = 0
            for b_ids in b_ids_for_fit:
                if used + len(b_ids) <= budget:
                    kept_canon.append(b_ids)
                    used += len(b_ids)
                elif not kept_canon and budget > 32:
                    kept_canon.append(b_ids[:budget])
                    used += len(kept_canon[-1])
                    break

            use_res_l2 = (
                self.residual_l2_prob > 0.0
                and len(kept_canon) >= 3
                and self._rng.random() < self.residual_l2_prob
            )
            if use_res_l2:
                # Split kept blocks into canonical L1 zoomed Full-52L subset (~30-45%) + shuffled L2 13L-NoPE residual subset.
                n_kept = len(kept_canon)
                k_l1 = max(1, min(n_kept - 1, round(n_kept * self._rng.uniform(0.30, 0.45))))
                ev_raw = row.get("evidence_block_indices") or []
                ev_valid = [int(i) for i in ev_raw if isinstance(i, int) and 0 <= i < n_kept]
                all_idx = list(range(n_kept))
                # 35% of the time intentionally keep at least one evidence block in L2 cold residual so the model
                # learns seamless cross-tier L1+L2 attention (never ignoring L2 residual blocks!).
                if ev_valid and self._rng.random() < 0.35:
                    forced_l2 = self._rng.choice(ev_valid)
                    pool = [i for i in all_idx if i != forced_l2]
                    l1_idx = sorted(self._rng.sample(pool, min(k_l1, len(pool))))
                elif ev_valid:
                    seed_l1 = list(dict.fromkeys(ev_valid))[:k_l1]
                    rem = [i for i in all_idx if i not in seed_l1]
                    need = max(0, k_l1 - len(seed_l1))
                    l1_idx = sorted(seed_l1 + self._rng.sample(rem, min(need, len(rem))))
                else:
                    l1_idx = sorted(self._rng.sample(all_idx, k_l1))
                l1_set = set(l1_idx)
                l2_idx = [i for i in all_idx if i not in l1_set]
                if self.perm_aug and len(l2_idx) > 1:
                    self._rng.shuffle(l2_idx)
                l2_blocks = [kept_canon[i] for i in l2_idx]
                l1_blocks = [kept_canon[i] for i in l1_idx]
                kept_student = l2_blocks + l1_blocks
                kept_teacher = kept_canon
                prompt_ids = p_ids + [t for b in kept_student for t in b] + q_ids
                teacher_prompt_ids = p_ids + [t for b in kept_teacher for t in b] + q_ids
                full_ids = (prompt_ids + a_ids)[: self.max_length]
                teacher_full_ids = (teacher_prompt_ids + a_ids)[: self.max_length]
                prompt_len = min(len(prompt_ids), len(full_ids))
                l2_lens = [len(b) for b in l2_blocks]
                l1_len = sum(len(b) for b in l1_blocks)
                pos_student = build_position_ids_splice(len(p_ids), l2_lens, len(full_ids), l1_len=l1_len)
                pos_teacher = list(range(len(teacher_full_ids)))
                meta_vals = [2, len(p_ids), l1_len, *l2_lens]
            else:
                kept_student = list(kept_canon)
                if canon_teacher and self.perm_aug and len(kept_student) > 1:
                    self._rng.shuffle(kept_student)
                kept_teacher = kept_canon if canon_teacher else kept_student

                prompt_ids = p_ids + [t for b in kept_student for t in b] + q_ids
                teacher_prompt_ids = p_ids + [t for b in kept_teacher for t in b] + q_ids
                full_ids = (prompt_ids + a_ids)[: self.max_length]
                teacher_full_ids = (teacher_prompt_ids + a_ids)[: self.max_length]
                prompt_len = min(len(prompt_ids), len(full_ids))
                block_lens = [len(b) for b in kept_student]
                pos_student = build_position_ids_splice(len(p_ids), block_lens, len(full_ids))
                pos_teacher = list(range(len(teacher_full_ids)))
                meta_vals = [1, len(p_ids), *block_lens]

            is_concise = bool(row.get("concise_target")) or str(row.get("origin", "")).startswith("concise")
            opd_scale = self.concise_opd_scale if is_concise else 1.0
            ref_scale = 0.0
        else:
            prompt, ans = _render_replay_row(row)
            p_ids = self.tokenizer(prompt, add_special_tokens=False).input_ids
            a_ids = self.tokenizer(ans, add_special_tokens=False).input_ids
            if len(p_ids) + len(a_ids) > self.max_length:
                max_a = max(32, min(len(a_ids), self.max_length - min(len(p_ids), self.max_length - 64)))
                p_ids = p_ids[: self.max_length - max_a]
                a_ids = a_ids[:max_a]
            full_ids = (p_ids + a_ids)[: self.max_length]
            teacher_full_ids = full_ids
            prompt_len = min(len(p_ids), len(full_ids))
            pos_student = list(range(len(full_ids)))
            pos_teacher = pos_student
            meta_vals = [0, prompt_len]
            opd_scale = 0.0
            ref_scale = 1.0

        labels = [LABEL_IGNORE_INDEX] * prompt_len + full_ids[prompt_len:]
        if all(x == LABEL_IGNORE_INDEX for x in labels) and len(full_ids) >= 2:
            labels[-1] = full_ids[-1]

        ids_t = torch.tensor([full_ids], dtype=torch.long)
        t_ids_t = torch.tensor([teacher_full_ids], dtype=torch.long)
        lbl_t = torch.tensor([labels], dtype=torch.long)
        ones_t = torch.ones_like(ids_t)
        return {
            "input_ids": ids_t,
            "attention_mask": ones_t,
            "position_ids": torch.tensor([pos_student], dtype=torch.long),
            "labels": lbl_t,
            "teacher_input_ids": t_ids_t,
            "teacher_attention_mask": ones_t.clone(),
            "teacher_position_ids": torch.tensor([pos_teacher], dtype=torch.long),
            "teacher_labels": lbl_t.clone(),
            "splicemem_meta": torch.tensor([meta_vals], dtype=torch.long),
            "splicemem_opd_scale": torch.tensor([opd_scale], dtype=torch.float32),
            "splicemem_ref_scale": torch.tensor([ref_scale], dtype=torch.float32),
        }

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if len(examples) != 1:
            raise ValueError(
                f"SpliceMemSelfDistillCollator requires per_device_train_batch_size=1 (got {len(examples)}); "
                "use gradient_accumulation_steps to control global batch size."
            )
        return self._encode_single(examples[0])

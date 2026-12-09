#!/usr/bin/env python
"""Unit tests for the Zero-KV Dual-State block speculative drafter: trunk pair resolution, exact multi-document
Mamba-2 anchor state extraction, train/eval forward hooks across scopes, and lossless greedy speculative decoding."""

import json
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import CONFIG_MAPPING, NemotronHConfig, NemotronHForCausalLM

from halo.configs.sft import MtpArguments
from halo.model_loading.parallel.keyed_init import draw_from_scratch_
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.moe.family_specs import find_moe_family_spec_for_config
from halo.models.mtp.dual_state import (
    DualStateForwardTerm,
    ZeroKvDualStateHead,
    build_dual_state_head,
    extract_mamba2_anchor_states,
)
from halo.models.mtp.head import attach_mtp_head_module, freeze_trunk_for_head, mtp_head_path
from halo.models.mtp.spec import DualStatePair, MtpObjective, require_mtp_head_spec, resolve_dual_state_pairs
from halo.models.mtp.speculative import (
    select_dynamic_block_width,
    speculative_decode_dual_state,
    speculative_decode_dual_state_batched,
)
from tests.common.repo import REPO_ROOT


def _tiny_nemotron_config() -> NemotronHConfig:
    return NemotronHConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        layers_block_type=["mamba", "attention", "moe", "mamba", "attention", "moe"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=4,
        mamba_head_dim=16,
        ssm_state_size=16,
        n_groups=2,
        conv_kernel=4,
        chunk_size=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=32,
        use_cache=True,
    )


def _reference_mamba2_states(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    a_neg: torch.Tensor,
    b_ssm: torch.Tensor,
    *,
    dt_bias: torch.Tensor,
    dt_limit: tuple[float, float],
    doc_starts: torch.Tensor,
) -> torch.Tensor:
    """Step-by-step FP32 Mamba-2 recurrence across ``0..L-1`` with exact reset at ``doc_starts``."""
    batch, length, num_heads, head_dim = hidden_states.shape
    num_groups, state_size = b_ssm.shape[2:]
    heads_per_group = num_heads // num_groups

    dt_f = torch.clamp(F.softplus(dt.float() + dt_bias.float()), min=dt_limit[0], max=dt_limit[1])
    state = torch.zeros((batch, num_heads, head_dim, state_size), dtype=torch.float32, device=hidden_states.device)
    all_states = []
    for t in range(length):
        reset = (t == 0) | doc_starts[:, t]
        state = torch.where(reset.view(batch, 1, 1, 1), torch.zeros_like(state), state)
        decay = torch.exp(a_neg.float().view(1, num_heads, 1, 1) * dt_f[:, t].view(batch, num_heads, 1, 1))
        x_dt = hidden_states[:, t].float() * dt_f[:, t].unsqueeze(-1)
        b_t = b_ssm[:, t].float().repeat_interleave(heads_per_group, dim=1)
        state = state * decay + x_dt.unsqueeze(-1) * b_t.unsqueeze(2)
        all_states.append(state)
    return torch.stack(all_states, dim=1)


def test_nemotron_lightning_resolves_toptail_and_preceding_mamba_gqa_pairs():
    fixture = json.loads(
        (REPO_ROOT / "tests" / "common" / "nemotron_h_lightning_config.json").read_text(encoding="utf-8")
    )
    raw = {k: v for k, v in fixture.items() if k != "time_step_limit"}
    config = CONFIG_MAPPING["nemotron_h"](**raw)
    toptail_4 = resolve_dual_state_pairs(config)
    assert toptail_4 == (
        DualStatePair(44, 19),
        DualStatePair(46, 26),
        DualStatePair(48, 33),
        DualStatePair(50, 42),
    )
    preceding_4 = resolve_dual_state_pairs(config, max_pairs=4, ssm_pairing="preceding")
    assert preceding_4 == (
        DualStatePair(18, 19),
        DualStatePair(25, 26),
        DualStatePair(32, 33),
        DualStatePair(41, 42),
    )
    preceding_6 = resolve_dual_state_pairs(config, max_pairs=6, ssm_pairing="preceding")
    assert preceding_6 == (
        DualStatePair(4, 5),
        DualStatePair(11, 12),
        DualStatePair(18, 19),
        DualStatePair(25, 26),
        DualStatePair(32, 33),
        DualStatePair(41, 42),
    )


def test_extract_mamba2_anchor_states_matches_step_recurrence_across_packed_documents():
    torch.manual_seed(7)
    batch, length, num_heads, head_dim, num_groups, state_size = 2, 173, 4, 8, 2, 12
    x = torch.randn(batch, length, num_heads, head_dim)
    dt = torch.randn(batch, length, num_heads) * 0.5
    a_neg = -torch.exp(torch.linspace(-2.0, -0.2, steps=num_heads))
    b_ssm = torch.randn(batch, length, num_groups, state_size) * 0.25
    dt_bias = torch.randn(num_heads) * 0.1
    dt_limit = (0.0, 10.0)

    doc_starts = torch.zeros((batch, length), dtype=torch.bool)
    doc_starts[:, 0] = True
    doc_starts[0, 37] = True
    doc_starts[0, 64] = True
    doc_starts[0, 129] = True
    doc_starts[1, 19] = True
    doc_starts[1, 128] = True

    anchors = torch.tensor(
        [
            [0, 36, 37, 63, 64, 100, 129, 172],
            [0, 18, 19, 64, 127, 128, 150, 172],
        ],
        dtype=torch.long,
    )
    extracted = extract_mamba2_anchor_states(
        x,
        dt,
        a_neg,
        b_ssm,
        dt_bias=dt_bias,
        dt_limit=dt_limit,
        anchors=anchors,
        doc_starts=doc_starts,
        chunk_size=32,
    )
    ref_all = _reference_mamba2_states(x, dt, a_neg, b_ssm, dt_bias=dt_bias, dt_limit=dt_limit, doc_starts=doc_starts)
    batch_idx = torch.arange(batch).unsqueeze(1).expand_as(anchors)
    ref = ref_all[batch_idx, anchors]
    assert torch.allclose(extracted, ref, atol=1e-5, rtol=1e-5), (extracted - ref).abs().max().item()


@pytest.mark.parametrize("loss_type", ["soft", "hard"])
@pytest.mark.parametrize("scope", ["head_only", "detached", "joint"])
def test_dual_state_forward_term_gradients_and_eval_metrics(loss_type: str, scope: str):
    torch.manual_seed(11)
    model = NemotronHForCausalLM(_tiny_nemotron_config())
    objective = MtpObjective(
        weight=1.0,
        loss_type=loss_type,
        scope=scope,
        drafter_arch="zero_kv_dual_state",
        block_size=4,
        anchors_per_row=6,
        use_target_kv=True,
        use_ssm_state=True,
    )
    spec = require_mtp_head_spec(model.config, drafter_arch="zero_kv_dual_state")
    head = build_dual_state_head(model, spec, objective, device="cpu")
    assert isinstance(head, ZeroKvDualStateHead)
    assert mtp_head_path(model, spec) == "mtp"
    attach_mtp_head_module(model, head, spec)
    if scope == "head_only":
        freeze_trunk_for_head(model, head)
    DualStateForwardTerm(model, head, objective, init_seed=19)

    input_ids = torch.randint(0, 128, (2, 20))
    position_ids = torch.cat((torch.arange(10), torch.arange(10))).unsqueeze(0).expand(2, -1)
    labels = input_ids.clone()
    labels[:, 0] = -100
    labels[:, 10] = -100

    model.train()
    out = model(input_ids=input_ids, position_ids=position_ids, labels=labels)
    assert hasattr(out, "mtp_loss_split")
    assert torch.isfinite(out.loss)
    out.loss.backward()

    head_param_ids = {id(p) for p in head.parameters()}
    missing_head_grads = [name for name, p in head.named_parameters() if p.grad is None]
    assert not missing_head_grads, missing_head_grads

    if scope == "head_only":
        leaked = [name for name, p in model.named_parameters() if id(p) not in head_param_ids and p.grad is not None]
        assert not leaked, leaked
    elif scope == "detached":
        ref_model = NemotronHForCausalLM(_tiny_nemotron_config())
        ref_state = {k: v for k, v in model.state_dict().items() if not k.startswith("mtp.")}
        ref_model.load_state_dict(ref_state, strict=True)
        ref_out = ref_model(input_ids=input_ids, position_ids=position_ids, labels=labels)
        ref_out.loss.backward()
        assert torch.allclose(model.lm_head.weight.grad, ref_model.lm_head.weight.grad, atol=1e-6)

    model.zero_grad(set_to_none=True)
    model.eval()
    eval_out = model(input_ids=input_ids, position_ids=position_ids, labels=labels)
    assert hasattr(eval_out, "mtp_acceptance")
    assert hasattr(eval_out, "dual_state_block_metrics")
    assert int(eval_out.mtp_acceptance.positions.item()) > 0
    assert float(eval_out.dual_state_block_metrics.expected_tokens_tv_sum.item()) >= float(
        eval_out.dual_state_block_metrics.anchor_count.item()
    )


def test_mtp_arguments_validation_guards_dual_state_knobs():
    with pytest.raises(ValueError, match="mtp_drafter_arch: release"):
        MtpArguments(mtp_loss_weight=1.0, mtp_drafter_arch="release", mtp_block_size=12)
    with pytest.raises(ValueError, match="mtp_loss_weight: 0"):
        MtpArguments(mtp_loss_weight=0.0, mtp_drafter_arch="zero_kv_dual_state")
    cfg = MtpArguments(
        mtp_loss_weight=1.0,
        mtp_loss_type="soft",
        mtp_train_scope="head_only",
        mtp_drafter_arch="zero_kv_dual_state",
        mtp_block_size=8,
        mtp_anchors_per_row=32,
    )
    req = cfg.mtp_head_request
    assert req is not None and req.objective.drafter_arch == "zero_kv_dual_state"
    assert req.objective.block_size == 8 and req.objective.anchors_per_row == 32


def test_dynamic_width_selector_shrinks_on_low_confidence_and_widens_at_high_batch():
    high_conf = torch.tensor([0.92] * 12)
    low_conf = torch.tensor([0.42, 0.30, 0.25, 0.20, 0.15, 0.15, 0.15, 0.15])
    med_conf = torch.tensor([0.82, 0.78, 0.75, 0.72, 0.68, 0.65, 0.62, 0.58, 0.55, 0.52, 0.50, 0.48])

    gamma_easy_b1 = select_dynamic_block_width(high_conf, batch_size=1)
    gamma_hard_b1 = select_dynamic_block_width(low_conf, batch_size=1)
    gamma_med_b1 = select_dynamic_block_width(med_conf, batch_size=1)
    gamma_med_b24 = select_dynamic_block_width(med_conf, batch_size=24)

    assert gamma_hard_b1 <= 2
    assert gamma_easy_b1 > gamma_hard_b1
    assert gamma_med_b24 >= gamma_med_b1


def test_draw_from_scratch_initializes_every_dual_state_parameter_deterministically():
    model = NemotronHForCausalLM(_tiny_nemotron_config())
    spec = require_mtp_head_spec(model.config, drafter_arch="zero_kv_dual_state")
    objective = MtpObjective(weight=1.0, drafter_arch="zero_kv_dual_state", block_size=6)
    head_a = build_dual_state_head(model, spec, objective, device="cpu")
    head_b = build_dual_state_head(model, spec, objective, device="cpu")
    trunk_init = backbone_with_layers(model)._init_weights
    draw_from_scratch_(
        head_a,
        77,
        what="head_a",
        init_weights=partial(head_a.init_submodule_weights, trunk_init=trunk_init),
        prefix="mtp",
    )
    draw_from_scratch_(
        head_b,
        77,
        what="head_b",
        init_weights=partial(head_b.init_submodule_weights, trunk_init=trunk_init),
        prefix="mtp",
    )
    for (name, pa), (_, pb) in zip(head_a.named_parameters(), head_b.named_parameters(), strict=True):
        assert torch.isfinite(pa).all(), name
        assert torch.equal(pa, pb), name


def test_speculative_decode_dual_state_is_bit_exact_with_greedy_ar():
    torch.manual_seed(23)
    model = NemotronHForCausalLM(_tiny_nemotron_config()).eval()
    spec = require_mtp_head_spec(model.config, drafter_arch="zero_kv_dual_state")
    objective = MtpObjective(weight=1.0, drafter_arch="zero_kv_dual_state", block_size=5)
    head = build_dual_state_head(model, spec, objective, device="cpu").eval()
    for layer in head.core.layers:
        if layer.ssm_reader is not None:
            layer.ssm_reader.gate.data.fill_(0.5)
        if layer.ctx_attn is not None:
            layer.ctx_attn.gate.data.fill_(0.5)
    attach_mtp_head_module(model, head, spec)

    backbone = backbone_with_layers(model)
    project = partial(resolve_head_transform(model).project, model.get_output_embeddings())

    for prompt_seed in (101, 202, 303):
        torch.manual_seed(prompt_seed)
        prompt = torch.randint(0, 128, (1, 9))

        out = backbone(input_ids=prompt, use_cache=True)
        cache = out.past_key_values
        tok = project(out.last_hidden_state[:, -1, :]).argmax(dim=-1, keepdim=True)
        ar_tokens = [int(tok.item())]
        for _ in range(18):
            out = backbone(input_ids=tok, past_key_values=cache, use_cache=True)
            tok = project(out.last_hidden_state[:, -1, :]).argmax(dim=-1, keepdim=True)
            ar_tokens.append(int(tok.item()))
        ar_full = torch.cat((prompt, torch.tensor([ar_tokens], dtype=prompt.dtype)), dim=1)

        spec_fixed = speculative_decode_dual_state(
            model, prompt, head=head, max_new_tokens=19, max_block_size=5, dynamic_width=False, temperature=0.0
        )
        spec_dyn = speculative_decode_dual_state(
            model, prompt, head=head, max_new_tokens=19, max_block_size=5, dynamic_width=True, temperature=0.0
        )
        assert torch.equal(ar_full, spec_fixed.token_ids), (ar_full, spec_fixed.token_ids)
        assert torch.equal(ar_full, spec_dyn.token_ids), (ar_full, spec_dyn.token_ids)


def test_batched_speculative_decode_dual_state_matches_per_row_greedy_ar():
    torch.manual_seed(91)
    model = NemotronHForCausalLM(_tiny_nemotron_config()).eval()
    spec = require_mtp_head_spec(model.config, drafter_arch="zero_kv_dual_state")
    objective = MtpObjective(weight=1.0, drafter_arch="zero_kv_dual_state", block_size=4)
    head = build_dual_state_head(model, spec, objective, device="cpu").eval()
    attach_mtp_head_module(model, head, spec)

    raw_prompts = [
        torch.randint(1, 128, (6,)),
        torch.randint(1, 128, (11,)),
        torch.randint(1, 128, (8,)),
        torch.randint(1, 128, (11,)),
    ]
    max_len = max(p.numel() for p in raw_prompts)
    padded_ids = torch.zeros((len(raw_prompts), max_len), dtype=torch.long)
    attn_mask = torch.zeros((len(raw_prompts), max_len), dtype=torch.long)
    for b, p in enumerate(raw_prompts):
        pad = max_len - p.numel()
        padded_ids[b, pad:] = p
        attn_mask[b, pad:] = 1

    batched_fixed = speculative_decode_dual_state_batched(
        model, padded_ids, attn_mask, head=head, max_new_tokens=15, max_block_size=4, dynamic_width=False
    )
    batched_dyn = speculative_decode_dual_state_batched(
        model, padded_ids, attn_mask, head=head, max_new_tokens=15, max_block_size=4, dynamic_width=True
    )

    for b, p in enumerate(raw_prompts):
        single = speculative_decode_dual_state(
            model, p.unsqueeze(0), head=head, max_new_tokens=15, max_block_size=4, dynamic_width=False, temperature=0.0
        )
        assert torch.equal(single.token_ids[0], batched_fixed.sequences[b]), (
            b,
            single.token_ids[0],
            batched_fixed.sequences[b],
        )
        assert torch.equal(single.token_ids[0], batched_dyn.sequences[b]), (
            b,
            single.token_ids[0],
            batched_dyn.sequences[b],
        )


def test_dense_nemotron_h_pattern_resolves_pairs_and_skips_moe_spec() -> None:
    dense_cfg = SimpleNamespace(
        model_type="nemotron_h",
        num_hidden_layers=52,
        hybrid_override_pattern="M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M*-M-M-M-M-M-",
    )
    assert find_moe_family_spec_for_config(dense_cfg) is None
    assert resolve_dual_state_pairs(dense_cfg, max_pairs=4, ssm_pairing="preceding") == (
        DualStatePair(6, 7),
        DualStatePair(17, 18),
        DualStatePair(28, 29),
        DualStatePair(39, 40),
    )
    assert resolve_dual_state_pairs(dense_cfg, max_pairs=4, ssm_pairing="kv_blind_tail") == (
        DualStatePair(44, 7),
        DualStatePair(46, 18),
        DualStatePair(48, 29),
        DualStatePair(50, 40),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

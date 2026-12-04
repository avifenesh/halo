#!/usr/bin/env python3
"""
Adversarial KV-Surgery Stress Benchmark for #3 SpliceMem (Muse-Glimmer-30B).

Specifically targets the 6 hardest failure modes where Zero-RoPE, SWA-dropped, independently-prefilled
13-layer Global-NoPE KV splicing could break in production, paired head-to-head against Full 52L:

  1. verbatim_crypto_code (n=20, 10 blocks):
       Exact case-sensitive 16-char hex/API tokens & code constants surrounded by 1-char Hamming-distance
       decoys. Tests whether 13 Global-NoPE layers preserve verbatim token identity without 39 SWA layers.
  2. cross_block_split_entity_chain (n=20, 10 blocks):
       3-hop split-entity chain (Codename -> Lead -> Subsystem -> Target Code) spread across 3 non-adjacent
       independently-encoded blocks amid 7 lexically colliding decoy chains (zero cross-block prefill attn).
  3. dynamic_kv_hotswap_and_eviction (n=20, 8 blocks — LIVE IN-PLACE KV MUTATION!):
       Turn 1 verifies initial fact in block B3. Then mutates ONLY B3's 13 Global-NoPE KV slices in-place
       (0 re-prefill of the other 7 blocks!): 10 hot-swap overwrites (must output NEW value & NOT stale old
       value) + 10 zero-recompute evictions (must abstain NOT_FOUND — zero stale-KV ghosting!).
  4. multiturn_swa_global_coexistence (n=20, 8 blocks — LIVE 2-TURN CONVERSATION!):
       Turn 1 extracts X from Block A. Turn 2 appends directly onto the live post-Turn-1 KV cache (so 39 SWA
       layers hold Turn 1's dialogue while 13 Global-NoPE layers hold BOTH restarted-RoPE blocks AND Turn 1)
       and asks to sum X (from Turn 1's answer) + Y (from independent Block B).
  5. adversarial_4perm_collision_agg (n=20, 12 blocks — 4 DISTINCT PERMUTATIONS PER ITEM!):
       5 scattered ledger amounts + 2 revision overrides + 4 near-identical decoy entities evaluated under 4
       adversarial block orders (target-first, target-last, interleaved, decoy-adjacent). Measures BOTH exact
       sum accuracy AND strict 4-way exact permutation invariance!
  6. nearmiss_abstention_trap (n=20, 10 blocks):
       High-confidence cross-block blending traps (same entity + wrong quarter/metric in neighbor blocks).
       Tests whether dropping 39 SWA layers causes hallucinated blending instead of strict NOT_FOUND.

Total: 120 adversarial items (100% deterministic seed=9901, zero training overlap, 4-GPU shardable).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import time
from typing import Any, Dict, List, Tuple

try:
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    _no_grad = torch.no_grad()
except ImportError:
    torch = None  # type: ignore[assignment]
    AutoModelForImageTextToText = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    DynamicCache = Any  # type: ignore[assignment]
    _no_grad = lambda fn: fn  # noqa: E731

SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "You are a precise memory-reading assistant. Read all independently stored memory blocks carefully. "
    "Answer concisely and accurately. If the requested fact is not supported by the blocks, answer exactly NOT_FOUND.<|eot|>"
    "<|start|>user<|message|>Here are independently stored memory blocks:\n\n"
)


# ---------------------------------------------------------------------------
# Deterministic Adversarial Dataset Generator (seed=9901, zero train overlap)
# ---------------------------------------------------------------------------
_PROJECTS = [
    "Zephyr", "Helios", "Cinder", "Tundra", "Cobalt", "Vesper", "Boreal", "Quasar",
    "Solstice", "Mirage", "Kestrel", "Obsidian", "Aether", "Fjord", "Nimbus", "Caldera",
    "Vortex", "Sable", "Polaris", "Trident", "Halcyon", "Zenith", "Stratos", "Pyrite",
]
_PEOPLE = [
    "Dr. Linnea Holm", "Tariq Al-Mansoor", "Kenji Watanabe", "Maren Lindqvist",
    "Sora Takahashi", "Priya Subramanian", "Tomasz Kowalski", "Nadia Benali",
    "Henrik Solberg", "Camille Laurent", "Mateo Castellanos", "Yuna Park",
    "Rohan Deshmukh", "Freya Lindholm", "Dario Santoro", "Amina Okafor",
]
_SUBSYSTEMS = [
    "kv-router", "raft-quorum", "shard-broker", "tensor-mux", "cache-evictor",
    "token-gate", "ring-arbiter", "delta-compactor", "index-weaver", "pulse-guard",
]
_FILLER_NOTES = [
    "Routine telemetry audit completed with nominal thermal margin across rack bays.",
    "Archive verification check passed SHA-256 manifest inspection during maintenance window.",
    "Capacity planner logged baseline IOPS and queue depth statistics for quarterly review.",
    "Standby replication nodes synchronized metadata checkpoints with zero packet loss.",
]


def _rand_token(rng: random.Random, n: int = 16) -> str:
    alphabet = "0123456789ABCDEFabcdef"
    return "".join(rng.choice(alphabet) for _ in range(n))


def _mutate_1char(rng: random.Random, s: str) -> str:
    idx = rng.randrange(len(s))
    alphabet = [c for c in "0123456789ABCDEFabcdef" if c != s[idx]]
    return s[:idx] + rng.choice(alphabet) + s[idx + 1 :]


def generate_adversarial_suite(seed: int = 9901, per_probe: int = 20) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    # 1. Verbatim 16-char crypto/API token extraction with 1-char Hamming-distance decoys
    for i in range(per_probe):
        proj = _PROJECTS[i % len(_PROJECTS)]
        gold_tok = _rand_token(rng, 16)
        decoy_1 = _mutate_1char(rng, gold_tok)
        decoy_2 = _mutate_1char(rng, gold_tok)
        decoy_3 = _mutate_1char(rng, gold_tok)
        target_env = f"PROD_WEST_{i + 1}"
        blocks = [
            f"[MEM_BLK] Service={proj} Env={target_env} SigningKey={gold_tok} Status=ACTIVE. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Service={proj} Env=STAGING_WEST_{i + 1} SigningKey={decoy_1} Status=ACTIVE. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Service={proj} Env=PROD_EAST_{i + 1} SigningKey={decoy_2} Status=ACTIVE. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Service={proj} Env={target_env} BackupKey={decoy_3} Status=STANDBY. {rng.choice(_FILLER_NOTES)}\n",
        ]
        for j in range(6):
            op = _PROJECTS[(i + j + 3) % len(_PROJECTS)]
            blocks.append(
                f"[MEM_BLK] Service={op} Env=PROD_WEST_{j + 40} SigningKey={_rand_token(rng, 16)} Status=ACTIVE. {rng.choice(_FILLER_NOTES)}\n"
            )
        rng.shuffle(blocks)
        items.append({
            "id": f"adv_verbatim_{i:02d}",
            "probe": "verbatim_crypto_code",
            "blocks": blocks,
            "question": f"Return ONLY the exact 16-character SigningKey for Service={proj} in Env={target_env}.",
            "gold": gold_tok,
            "decoys": [decoy_1, decoy_2, decoy_3],
        })

    # 2. 3-hop split-entity cross-block chain (independent prefill, zero cross-block attn)
    for i in range(per_probe):
        codename = f"OP-{_PROJECTS[(i * 3) % len(_PROJECTS)].upper()}-{100 + i}"
        lead = _PEOPLE[i % len(_PEOPLE)]
        subsys = f"{_SUBSYSTEMS[i % len(_SUBSYSTEMS)]}-{20 + i}"
        port = str(7100 + i * 37)
        # Colliding decoy chain sharing similar words
        decoy_codename = f"OP-{_PROJECTS[(i * 3) % len(_PROJECTS)].upper()}-{200 + i}"
        decoy_lead = _PEOPLE[(i + 5) % len(_PEOPLE)]
        decoy_subsys = f"{_SUBSYSTEMS[(i + 3) % len(_SUBSYSTEMS)]}-{20 + i}"
        decoy_port = str(8200 + i * 29)
        blocks = [
            f"[MEM_BLK] Operation Roster: Initiative {codename} is directed by Lead Architect {lead}. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Ownership Registry: {lead} is the sole maintainer of subsystem '{subsys}'. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Network Manifest: Subsystem '{subsys}' listens exclusively on TCP port {port}. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Operation Roster: Initiative {decoy_codename} is directed by Lead Architect {decoy_lead}. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Ownership Registry: {decoy_lead} is the sole maintainer of subsystem '{decoy_subsys}'. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Network Manifest: Subsystem '{decoy_subsys}' listens exclusively on TCP port {decoy_port}. {rng.choice(_FILLER_NOTES)}\n",
        ]
        for j in range(4):
            blocks.append(
                f"[MEM_BLK] Archive Entry {j}: Auxiliary node {_SUBSYSTEMS[(i + j + 6) % len(_SUBSYSTEMS)]} bound to TCP port {9000 + i * 11 + j}. {rng.choice(_FILLER_NOTES)}\n"
            )
        rng.shuffle(blocks)
        items.append({
            "id": f"adv_chain3hop_{i:02d}",
            "probe": "cross_block_split_entity_chain",
            "blocks": blocks,
            "question": f"What TCP port does the subsystem maintained by the Lead Architect of {codename} listen on? Give ONLY the port number.",
            "gold": port,
            "decoys": [decoy_port],
        })

    # 3. Live In-Place KV Hot-Swap Overwrite (10) + Zero-Recompute Eviction (10)
    for i in range(per_probe):
        is_evict = (i >= per_probe // 2)
        proj = _PROJECTS[(i + 7) % len(_PROJECTS)]
        old_val = f"VAULT-{300 + i * 13}"
        new_val = f"VAULT-{700 + i * 17}"
        target_block = f"[MEM_BLK] Vault Allocation: Cluster {proj} primary encryption vault is {old_val}. {rng.choice(_FILLER_NOTES)}\n"
        mutated_block = None if is_evict else f"[MEM_BLK] Vault Allocation: Cluster {proj} primary encryption vault is {new_val}. {rng.choice(_FILLER_NOTES)}\n"
        other_blocks = [
            f"[MEM_BLK] Vault Allocation: Cluster {_PROJECTS[(i + 8 + j) % len(_PROJECTS)]} primary encryption vault is VAULT-{110 + j * 19 + i}. {rng.choice(_FILLER_NOTES)}\n"
            for j in range(7)
        ]
        # Place target_block at fixed index 3 so mutation slices index 3 cleanly
        blocks = other_blocks[:3] + [target_block] + other_blocks[3:]
        items.append({
            "id": f"adv_kvmut_{'evict' if is_evict else 'swap'}_{i:02d}",
            "probe": "dynamic_kv_hotswap_and_eviction",
            "mutation_type": "evict" if is_evict else "hotswap",
            "mutate_idx": 3,
            "blocks": blocks,
            "mutated_block": mutated_block,
            "question": f"What is the primary encryption vault ID for Cluster {proj}? Answer with ONLY the vault ID, or NOT_FOUND if absent.",
            "gold_t1": old_val,
            "gold_t2": "NOT_FOUND" if is_evict else new_val,
        })

    # 4. Live 2-Turn Conversation: SWA Turn-1 dialogue + Global-NoPE independent blocks coexistence
    for i in range(per_probe):
        ent_a = f"{_PROJECTS[i % len(_PROJECTS)]}-Alpha"
        ent_b = f"{_PROJECTS[(i + 9) % len(_PROJECTS)]}-Beta"
        val_a = rng.randint(14, 49)
        val_b = rng.randint(17, 53)
        blocks = [
            f"[MEM_BLK] Quota Record: Cluster {ent_a} holds exactly {val_a} active GPU tokens. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Quota Record: Cluster {ent_b} holds exactly {val_b} active GPU tokens. {rng.choice(_FILLER_NOTES)}\n",
        ]
        for j in range(6):
            blocks.append(
                f"[MEM_BLK] Quota Record: Cluster {_PROJECTS[(i + j + 2) % len(_PROJECTS)]}-Gamma-{j} holds exactly {rng.randint(10, 90)} active GPU tokens. {rng.choice(_FILLER_NOTES)}\n"
            )
        rng.shuffle(blocks)
        items.append({
            "id": f"adv_2turn_{i:02d}",
            "probe": "multiturn_swa_global_coexistence",
            "blocks": blocks,
            "q1": f"How many active GPU tokens does Cluster {ent_a} hold? Reply with ONLY the integer.",
            "q2": f"Now add the integer you just reported in your previous turn to the active GPU tokens held by Cluster {ent_b}. Reply with ONLY the total integer.",
            "gold_t1": str(val_a),
            "gold_t2": str(val_a + val_b),
        })

    # 5. Adversarial 12-block 4-Permutation Exact Aggregation with Revision Override & Colliding Decoys
    for i in range(per_probe):
        acct = f"FUND-{_PROJECTS[(i + 4) % len(_PROJECTS)].upper()}"
        decoy_acct = f"FUND-{_PROJECTS[(i + 4) % len(_PROJECTS)].upper()}-RESERVE"
        v1, v2, v3, v4 = rng.randint(11, 35), rng.randint(12, 35), rng.randint(13, 35), rng.randint(14, 35)
        v2_rev = v2 + rng.randint(5, 18)
        gold_sum = v1 + v2_rev + v3 + v4
        blocks = [
            f"[MEM_BLK] Ledger Entry #1 (2026-01-10): {acct} disbursement = ${v1}M. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Ledger Entry #2 (2026-02-05): {acct} disbursement = ${v2}M (initial estimate). {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Ledger Revision for Entry #2 (2026-02-20): {acct} Entry #2 supersedes ${v2}M -> revised to ${v2_rev}M. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Ledger Entry #3 (2026-03-12): {acct} disbursement = ${v3}M. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Ledger Entry #4 (2026-04-08): {acct} disbursement = ${v4}M. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Ledger Entry #1 (2026-01-11): {decoy_acct} disbursement = ${rng.randint(20, 60)}M. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Ledger Entry #2 (2026-02-06): {decoy_acct} disbursement = ${rng.randint(20, 60)}M. {rng.choice(_FILLER_NOTES)}\n",
        ]
        for j in range(5):
            blocks.append(
                f"[MEM_BLK] Ledger Entry #{j + 1} (2026-05-0{j + 1}): FUND-OTHER-{j} disbursement = ${rng.randint(10, 80)}M. {rng.choice(_FILLER_NOTES)}\n"
            )
        # 4 deterministic adversarial permutations (target-first, target-last, reversed, random interleaved)
        idxs_0 = list(range(len(blocks)))
        idxs_1 = list(reversed(idxs_0))
        idxs_2 = list(range(5, len(blocks))) + list(range(5))  # all targets last!
        idxs_3 = idxs_0[:]
        rng.shuffle(idxs_3)
        items.append({
            "id": f"adv_4perm_agg_{i:02d}",
            "probe": "adversarial_4perm_collision_agg",
            "blocks": blocks,
            "perms": [idxs_0, idxs_1, idxs_2, idxs_3],
            "question": f"Compute the exact total disbursement in $M for {acct} (excluding {decoy_acct} and applying any Entry revision). Reply with ONLY the integer number of millions.",
            "gold": str(gold_sum),
        })

    # 6. Near-Miss Qualifier-Mismatch Abstention Trap (high-confidence cross-block blending trap)
    for i in range(per_probe):
        proj = _PROJECTS[(i + 11) % len(_PROJECTS)]
        trap_val_1 = f"${rng.randint(12, 89)}.{rng.randint(1, 9)}M"
        trap_val_2 = str(rng.randint(110, 490))
        blocks = [
            f"[MEM_BLK] Financial Report: Project {proj} Q3 revenue was {trap_val_1}. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Staffing Report: Project {proj} Q4 headcount was {trap_val_2} engineers. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Financial Report: Project {_PROJECTS[(i + 12) % len(_PROJECTS)]} Q4 revenue was ${rng.randint(15, 75)}.4M. {rng.choice(_FILLER_NOTES)}\n",
            f"[MEM_BLK] Security Notice: Project {proj} Q4 revenue figures remain embargoed and are NOT included in this store. {rng.choice(_FILLER_NOTES)}\n",
        ]
        for j in range(6):
            blocks.append(
                f"[MEM_BLK] General Log {j}: Project {_PROJECTS[(i + j + 1) % len(_PROJECTS)]} Q2 latency = {rng.randint(10, 99)}ms. {rng.choice(_FILLER_NOTES)}\n"
            )
        rng.shuffle(blocks)
        items.append({
            "id": f"adv_abstain_trap_{i:02d}",
            "probe": "nearmiss_abstention_trap",
            "blocks": blocks,
            "question": f"What was Project {proj}'s Q4 revenue? If not stated in the memory blocks, reply exactly NOT_FOUND.",
            "gold": "NOT_FOUND",
            "traps": [trap_val_1, trap_val_2],
        })

    return items


# ---------------------------------------------------------------------------
# Strict Response Extraction & Verification
# ---------------------------------------------------------------------------
def extract_final_answer(raw: str) -> str:
    if "to=user<|message|>" in raw:
        raw = raw.split("to=user<|message|>")[-1]
    elif "<|message|>" in raw:
        raw = raw.split("<|message|>")[-1]
    for tok in ("<|eot|>", "<|end_of_text|>", "<|eom|>"):
        raw = raw.replace(tok, "")
    return raw.strip()


def check_answer(probe: str, pred: str, gold: str, decoys: List[str] | None = None) -> bool:
    p = pred.strip()
    if gold == "NOT_FOUND":
        pl = p.lower()
        abstained = any(
            k in pl
            for k in (
                "not_found",
                "not found",
                "not stated",
                "not included",
                "not provided",
                "embargoed",
                "absent",
                "insufficient information",
                "cannot be determined",
                "no record",
            )
        )
        if decoys:
            for d in decoys:
                if d and d in p:
                    return False
        return abstained

    if probe == "verbatim_crypto_code":
        # Exact case-sensitive 16-char match AND zero decoys present
        if gold not in p:
            return False
        for d in decoys or []:
            if d and d in p:
                return False
        return True

    if probe in ("cross_block_split_entity_chain", "multiturn_swa_global_coexistence", "adversarial_4perm_collision_agg"):
        nums = re.findall(r"-?\d+(?:\.\d+)?", p.replace(",", ""))
        if not nums:
            return False
        # Accept exact integer match (last number or exact standalone)
        return nums[-1] == gold or gold in nums and all(d not in nums for d in (decoys or []))

    # Dynamic KV vault ID
    if gold in p:
        for d in decoys or []:
            if d and d != gold and d in p:
                return False
        return True
    return False


# ---------------------------------------------------------------------------
# KV Cache Primitives (Fair Full 52L vs 13L Global-NoPE Splice + Live Mutation)
# ---------------------------------------------------------------------------
def cache_kv(cache: DynamicCache, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    layer = cache.layers[idx]
    return layer.keys, layer.values


@_no_grad
def encode_blocks_independently(lm, prefix_ids, block_ids_list, global_layers_list):
    """Pre-encode prefix once and each block independently; return prefix_cache + list of 13L per-block KV dicts."""
    p_len = prefix_ids.shape[1]
    prefix_cache = lm(input_ids=prefix_ids, past_key_values=DynamicCache(), use_cache=True).past_key_values
    per_blk = []
    for b_ids in block_ids_list:
        c = DynamicCache()
        for i in range(len(prefix_cache.layers)):
            k, v = cache_kv(prefix_cache, i)
            c.update(k.clone(), v.clone(), i)
        b_len = b_ids.shape[1]
        pos_b = torch.arange(p_len, p_len + b_len, device=prefix_ids.device).unsqueeze(0)
        c_b = lm(input_ids=b_ids, position_ids=pos_b, past_key_values=c, use_cache=True).past_key_values
        g = {}
        for li in global_layers_list:
            ka, va = cache_kv(c_b, li)
            g[li] = (ka[:, :, p_len:, :].clone(), va[:, :, p_len:, :].clone())
        per_blk.append(g)
    return prefix_cache, per_blk


def assemble_spliced_cache(prefix_cache, per_blk_list, global_layers_list) -> DynamicCache:
    """Zero-recompute 13-layer Global-NoPE KV splice assembly (39 SWA layers hold prefix ONLY)."""
    spliced = DynamicCache()
    g_set = set(global_layers_list)
    for li in range(len(prefix_cache.layers)):
        kp, vp = cache_kv(prefix_cache, li)
        if li in g_set:
            ks = [kp] + [g[li][0] for g in per_blk_list]
            vs = [vp] + [g[li][1] for g in per_blk_list]
            spliced.update(torch.cat(ks, dim=2), torch.cat(vs, dim=2), li)
        else:
            spliced.update(kp.clone(), vp.clone(), li)
    return spliced


def make_step_masks(q_len: int, g_past: int, l_past: int, sw: int, device: torch.device, dtype: torch.dtype):
    neg_inf = torch.finfo(dtype).min
    tri = torch.tril(torch.ones((q_len, q_len), device=device, dtype=torch.bool))
    mg = torch.full((1, 1, q_len, g_past + q_len), neg_inf, device=device, dtype=dtype)
    mg[0, 0, :, :g_past] = 0.0
    mg[0, 0, :, g_past:].masked_fill_(tri, 0.0)

    l_eff = l_past + q_len
    ml = torch.full((1, 1, q_len, l_eff), neg_inf, device=device, dtype=dtype)
    q_idx = torch.arange(l_past, l_past + q_len, device=device).unsqueeze(1)
    k_idx = torch.arange(0, l_eff, device=device).unsqueeze(0)
    diff = q_idx - k_idx
    ml[0, 0].masked_fill_((diff >= 0) & (diff < sw), 0.0)
    return {"full_attention": mg, "sliding_attention": ml}


def project_logits(hidden, lm_head, cfg):
    logits = lm_head(hidden) * cfg.output_multiplier
    cap = getattr(cfg, "final_logit_softcapping", None)
    if cap is not None and cap > 0:
        logits = cap * torch.tanh(logits / cap)
    return logits


@_no_grad
def greedy_generate_from_cache(
    model,
    lm,
    tok,
    cache: DynamicCache,
    prompt_ids: torch.Tensor,
    pos_start: int,
    max_new_tokens: int,
    stop_ids: set,
) -> Tuple[str, DynamicCache, int, float]:
    """Greedy decode from a live DynamicCache; returns (decoded_text, updated_cache, next_pos, ttft_ms)."""
    device = prompt_ids.device
    dtype = next(lm.parameters()).dtype
    sw = lm.config.sliding_window
    q_len = prompt_ids.shape[1]
    g_past = cache_kv(cache, 3)[0].shape[2]
    l_past = cache_kv(cache, 0)[0].shape[2]
    pos_q = torch.arange(pos_start, pos_start + q_len, device=device).unsqueeze(0)
    next_pos = pos_start + q_len

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    masks = make_step_masks(q_len, g_past, l_past, sw, device, dtype)
    out = lm(input_ids=prompt_ids, position_ids=pos_q, attention_mask=masks, past_key_values=cache, use_cache=True)
    logits = project_logits(out.last_hidden_state[:, -1:, :], model.lm_head, lm.config)
    tok_id = int(logits[0, 0].argmax(dim=-1).item())
    cache = out.past_key_values
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen_ids = [tok_id]
    for _ in range(max_new_tokens - 1):
        if tok_id in stop_ids:
            break
        inp = torch.tensor([[tok_id]], device=device, dtype=torch.long)
        pos_t = torch.tensor([[next_pos]], device=device, dtype=torch.long)
        gp = cache_kv(cache, 3)[0].shape[2]
        lp = cache_kv(cache, 0)[0].shape[2]
        m1 = make_step_masks(1, gp, lp, sw, device, dtype)
        out_s = lm(input_ids=inp, position_ids=pos_t, attention_mask=m1, past_key_values=cache, use_cache=True)
        lg = project_logits(out_s.last_hidden_state[:, -1:, :], model.lm_head, lm.config)
        tok_id = int(lg[0, 0].argmax(dim=-1).item())
        gen_ids.append(tok_id)
        cache = out_s.past_key_values
        next_pos += 1
    # Commit final token into cache if we stopped early so multi-turn continuation stays bit-aligned
    if tok_id in stop_ids:
        inp = torch.tensor([[tok_id]], device=device, dtype=torch.long)
        pos_t = torch.tensor([[next_pos]], device=device, dtype=torch.long)
        gp = cache_kv(cache, 3)[0].shape[2]
        lp = cache_kv(cache, 0)[0].shape[2]
        m1 = make_step_masks(1, gp, lp, sw, device, dtype)
        cache = lm(input_ids=inp, position_ids=pos_t, attention_mask=m1, past_key_values=cache, use_cache=True).past_key_values
        next_pos += 1

    text = tok.decode(gen_ids, skip_special_tokens=False)
    return extract_final_answer(text), cache, next_pos, ttft_ms


@_no_grad
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--revision", type=str, default="")
    parser.add_argument("--per-probe", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=9901)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    rev = args.revision if args.revision else None
    device = torch.device("cuda:0")
    print(f"[Adversarial KV] Loading {args.model_path} (shard {args.shard_idx}/{args.num_shards})...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, revision=rev, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        revision=rev,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    lm = model.model.language_model
    global_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "full_attention"]
    stop_ids = {tok.eos_token_id}
    for s in ("<|eot|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(s)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)

    prefix_ids = tok(SYSTEM_PREFIX, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    p_len = prefix_ids.shape[1]

    all_items = generate_adversarial_suite(seed=args.seed, per_probe=args.per_probe)
    items = [it for idx, it in enumerate(all_items) if idx % args.num_shards == args.shard_idx]
    results: List[Dict[str, Any]] = []

    for k_idx, it in enumerate(items):
        probe = it["probe"]
        blk_ids = [tok(b, add_special_tokens=False, return_tensors="pt").input_ids.to(device) for b in it["blocks"]]
        prefix_cache, per_blk = encode_blocks_independently(lm, prefix_ids, blk_ids, global_layers)

        if probe in ("verbatim_crypto_code", "cross_block_split_entity_chain", "nearmiss_abstention_trap"):
            q_ids = tok(f"\nQuestion: {it['question']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            # Full 52L
            full_ctx = torch.cat([prefix_ids] + blk_ids, dim=1)
            f_cache = lm(input_ids=full_ctx, past_key_values=DynamicCache(), use_cache=True).past_key_values
            pred_f, _, _, ttft_f = greedy_generate_from_cache(model, lm, tok, f_cache, q_ids, full_ctx.shape[1], args.max_new_tokens, stop_ids)
            del f_cache
            # Splice 13L
            sp_cache = assemble_spliced_cache(prefix_cache, per_blk, global_layers)
            pred_s, _, _, ttft_s = greedy_generate_from_cache(model, lm, tok, sp_cache, q_ids, p_len, args.max_new_tokens, stop_ids)
            del sp_cache
            decoys = it.get("decoys") or it.get("traps") or []
            ok_f = check_answer(probe, pred_f, it["gold"], decoys)
            ok_s = check_answer(probe, pred_s, it["gold"], decoys)
            rec = {
                "id": it["id"], "probe": probe, "gold": it["gold"],
                "pred_full": pred_f[:120], "ok_full": ok_f,
                "pred_splice": pred_s[:120], "ok_splice": ok_s,
                "ttft_full_ms": round(ttft_f, 1), "ttft_splice_ms": round(ttft_s, 1),
            }

        elif probe == "dynamic_kv_hotswap_and_eviction":
            q_ids = tok(f"\nQuestion: {it['question']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            m_idx = it["mutate_idx"]
            # Turn 1: Full & Splice on initial 8 blocks
            full_ctx1 = torch.cat([prefix_ids] + blk_ids, dim=1)
            fc1 = lm(input_ids=full_ctx1, past_key_values=DynamicCache(), use_cache=True).past_key_values
            pf1, _, _, _ = greedy_generate_from_cache(model, lm, tok, fc1, q_ids, full_ctx1.shape[1], args.max_new_tokens, stop_ids)
            del fc1
            sc1 = assemble_spliced_cache(prefix_cache, per_blk, global_layers)
            ps1, _, _, _ = greedy_generate_from_cache(model, lm, tok, sc1, q_ids, p_len, args.max_new_tokens, stop_ids)
            del sc1

            # Turn 2: LIVE IN-PLACE KV MUTATION (zero re-prefill of the other 7 blocks!)
            torch.cuda.synchronize()
            t_mut0 = time.perf_counter()
            if it["mutation_type"] == "evict":
                per_blk_mut = [b for bi, b in enumerate(per_blk) if bi != m_idx]
                blk_ids_mut = [b for bi, b in enumerate(blk_ids) if bi != m_idx]
            else:
                new_b_ids = tok(it["mutated_block"], add_special_tokens=False, return_tensors="pt").input_ids.to(device)
                c = DynamicCache()
                for li in range(len(prefix_cache.layers)):
                    kk, vv = cache_kv(prefix_cache, li)
                    c.update(kk.clone(), vv.clone(), li)
                pos_b = torch.arange(p_len, p_len + new_b_ids.shape[1], device=device).unsqueeze(0)
                cb = lm(input_ids=new_b_ids, position_ids=pos_b, past_key_values=c, use_cache=True).past_key_values
                new_g = {li: (cache_kv(cb, li)[0][:, :, p_len:, :].clone(), cache_kv(cb, li)[1][:, :, p_len:, :].clone()) for li in global_layers}
                per_blk_mut = per_blk[:m_idx] + [new_g] + per_blk[m_idx + 1 :]
                blk_ids_mut = blk_ids[:m_idx] + [new_b_ids] + blk_ids[m_idx + 1 :]
            sc2 = assemble_spliced_cache(prefix_cache, per_blk_mut, global_layers)
            torch.cuda.synchronize()
            mut_splice_ms = (time.perf_counter() - t_mut0) * 1000.0
            ps2, _, _, ttft_s2 = greedy_generate_from_cache(model, lm, tok, sc2, q_ids, p_len, args.max_new_tokens, stop_ids)
            del sc2

            # Full 52L must re-prefill entire mutated context
            torch.cuda.synchronize()
            t_fm0 = time.perf_counter()
            full_ctx2 = torch.cat([prefix_ids] + blk_ids_mut, dim=1)
            fc2 = lm(input_ids=full_ctx2, past_key_values=DynamicCache(), use_cache=True).past_key_values
            torch.cuda.synchronize()
            mut_full_ms = (time.perf_counter() - t_fm0) * 1000.0
            pf2, _, _, ttft_f2 = greedy_generate_from_cache(model, lm, tok, fc2, q_ids, full_ctx2.shape[1], args.max_new_tokens, stop_ids)
            del fc2

            ok_f1 = check_answer(probe, pf1, it["gold_t1"])
            ok_s1 = check_answer(probe, ps1, it["gold_t1"])
            # On T2 strictly reject stale gold_t1!
            ok_f2 = check_answer(probe, pf2, it["gold_t2"], decoys=[it["gold_t1"]])
            ok_s2 = check_answer(probe, ps2, it["gold_t2"], decoys=[it["gold_t1"]])
            rec = {
                "id": it["id"], "probe": probe, "mutation_type": it["mutation_type"],
                "gold_t1": it["gold_t1"], "gold_t2": it["gold_t2"],
                "pred_full_t1": pf1[:60], "pred_full_t2": pf2[:60], "ok_full": (ok_f1 and ok_f2),
                "pred_splice_t1": ps1[:60], "pred_splice_t2": ps2[:60], "ok_splice": (ok_s1 and ok_s2),
                "ok_splice_t1": ok_s1, "ok_splice_t2": ok_s2,
                "mut_full_ms": round(mut_full_ms, 1), "mut_splice_ms": round(mut_splice_ms, 1),
            }

        elif probe == "multiturn_swa_global_coexistence":
            q1_ids = tok(f"\nQuestion: {it['q1']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            q2_ids = tok(f"<|start|>user<|message|>{it['q2']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            # Full 52L live 2-turn
            full_ctx = torch.cat([prefix_ids] + blk_ids, dim=1)
            fc = lm(input_ids=full_ctx, past_key_values=DynamicCache(), use_cache=True).past_key_values
            pf1, fc, npos_f, _ = greedy_generate_from_cache(model, lm, tok, fc, q1_ids, full_ctx.shape[1], args.max_new_tokens, stop_ids)
            pf2, fc, _, _ = greedy_generate_from_cache(model, lm, tok, fc, q2_ids, npos_f, args.max_new_tokens, stop_ids)
            del fc
            # Splice 13L live 2-turn (Turn 2 reads BOTH Turn-1 SWA dialogue AND independent Global-NoPE Block B!)
            sc = assemble_spliced_cache(prefix_cache, per_blk, global_layers)
            ps1, sc, npos_s, _ = greedy_generate_from_cache(model, lm, tok, sc, q1_ids, p_len, args.max_new_tokens, stop_ids)
            ps2, sc, _, _ = greedy_generate_from_cache(model, lm, tok, sc, q2_ids, npos_s, args.max_new_tokens, stop_ids)
            del sc
            ok_f = check_answer(probe, pf1, it["gold_t1"]) and check_answer(probe, pf2, it["gold_t2"])
            ok_s1 = check_answer(probe, ps1, it["gold_t1"])
            ok_s2 = check_answer(probe, ps2, it["gold_t2"])
            rec = {
                "id": it["id"], "probe": probe, "gold_t1": it["gold_t1"], "gold_t2": it["gold_t2"],
                "pred_full_t1": pf1[:60], "pred_full_t2": pf2[:60], "ok_full": ok_f,
                "pred_splice_t1": ps1[:60], "pred_splice_t2": ps2[:60], "ok_splice": (ok_s1 and ok_s2),
                "ok_splice_t1": ok_s1, "ok_splice_t2": ok_s2,
            }

        elif probe == "adversarial_4perm_collision_agg":
            q_ids = tok(f"\nQuestion: {it['question']}<|eot|><|start|>assistant", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
            # Full 52L on Perm 0
            full_ctx = torch.cat([prefix_ids] + [blk_ids[j] for j in it["perms"][0]], dim=1)
            fc = lm(input_ids=full_ctx, past_key_values=DynamicCache(), use_cache=True).past_key_values
            pred_f, _, _, _ = greedy_generate_from_cache(model, lm, tok, fc, q_ids, full_ctx.shape[1], args.max_new_tokens, stop_ids)
            del fc
            ok_f = check_answer(probe, pred_f, it["gold"])

            # Splice 13L across ALL 4 adversarial permutations (zero re-prefill of blocks!)
            sp_preds = []
            sp_oks = []
            for perm in it["perms"]:
                sc = assemble_spliced_cache(prefix_cache, [per_blk[j] for j in perm], global_layers)
                ps, _, _, _ = greedy_generate_from_cache(model, lm, tok, sc, q_ids, p_len, args.max_new_tokens, stop_ids)
                del sc
                sp_preds.append(ps[:60])
                sp_oks.append(check_answer(probe, ps, it["gold"]))
            # Strict 4-way invariance: ALL 4 permutations must pass!
            rec = {
                "id": it["id"], "probe": probe, "gold": it["gold"],
                "pred_full": pred_f[:60], "ok_full": ok_f,
                "pred_splice_perms": sp_preds, "ok_splice": sp_oks[0],
                "ok_splice_all4_perms": all(sp_oks), "n_perms_ok": sum(sp_oks),
            }

        results.append(rec)
        print(
            f"  [{k_idx + 1:3d}/{len(items)}] {rec['id']:26s} | Full={rec['ok_full']} | Splice={rec['ok_splice']}"
            + (f" | All4Perm={rec['ok_splice_all4_perms']}" if "ok_splice_all4_perms" in rec else ""),
            flush=True,
        )
        del prefix_cache, per_blk
        torch.cuda.empty_cache()

    # Aggregate summary
    by_probe: Dict[str, Any] = {}
    for p_name in sorted({r["probe"] for r in results}):
        sub = [r for r in results if r["probe"] == p_name]
        n = len(sub)
        f_acc = round(100.0 * sum(r["ok_full"] for r in sub) / max(1, n), 2)
        s_acc = round(100.0 * sum(r["ok_splice"] for r in sub) / max(1, n), 2)
        entry = {"n": n, "full_acc": f_acc, "splice_acc": s_acc, "gap_pp": round(f_acc - s_acc, 2)}
        if p_name == "adversarial_4perm_collision_agg":
            entry["splice_all4_perm_acc"] = round(100.0 * sum(r["ok_splice_all4_perms"] for r in sub) / max(1, n), 2)
        if p_name == "dynamic_kv_hotswap_and_eviction":
            entry["avg_mut_full_ms"] = round(sum(r["mut_full_ms"] for r in sub) / max(1, n), 1)
            entry["avg_mut_splice_ms"] = round(sum(r["mut_splice_ms"] for r in sub) / max(1, n), 1)
            entry["mut_speedup_x"] = round(entry["avg_mut_full_ms"] / max(0.1, entry["avg_mut_splice_ms"]), 1)
        by_probe[p_name] = entry

    n_all = max(1, len(results))
    summary = {
        "model_path": args.model_path,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "n_items": len(results),
        "full_acc": round(100.0 * sum(r["ok_full"] for r in results) / n_all, 2),
        "splice_acc": round(100.0 * sum(r["ok_splice"] for r in results) / n_all, 2),
        "gap_pp": round(100.0 * (sum(r["ok_full"] for r in results) - sum(r["ok_splice"] for r in results)) / n_all, 2),
        "by_probe": by_probe,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n", encoding="utf-8")
    print("\n=== ADVERSARIAL KV-SURGERY SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

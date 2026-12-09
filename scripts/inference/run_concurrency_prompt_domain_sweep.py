"""Comprehensive concurrency (C=1 to high C), prompt-size (64 to 8,192 tokens), and prompt-domain (prose, code,
structured JSON/YAML/SQL) lossless greedy speculative benchmark on Nemotron-3.5-Lightning-30B-A3B.

Compares:
1. Batched Plain Autoregressive (AR) decoding at matching concurrency C
2. Batched NVIDIA Shipped 1.30B 1-step MoE Release MTP head (gamma = 1) at matching concurrency C
3. Batched Zero-KV Dual-State parallel block drafter (dynamic & fixed block width) at matching concurrency C."""

from __future__ import annotations

import argparse
import json
import logging
import time
from functools import partial
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.mtp.speculative import (
    _advance_mamba2_state_from_projected,
    _compact_gqa_caches_left,
    _mamba2_mixers,
    _snapshot_recurrent_caches,
    speculative_decode_dual_state_batched,
)
from scripts.inference.nemotron_dual_state_verify import (
    _first_split_logprob_gap,
    _load_dual_state_head_from_dir,
)
from scripts.inference.run_k1_full_comparison import _load_release_mtp_head

logger = logging.getLogger(__name__)


_PROSE_CORPUS: tuple[str, ...] = (
    "In distributed storage engines, consensus protocols such as Raft and Multi-Paxos separate leader election from log replication so quorum writes survive minority node failures without split-brain corruption. ",
    "When network partitions heal, followers reconcile divergent uncommitted suffixes by locating the highest term-matching log index and replaying committed state-machine transitions idempotently. ",
    "Modern NVMe SSD controllers complicate latency predictability because garbage collection and wear-leveling background tasks create tail-latency spikes unless hedged reads and admission control bound queue depth. ",
    "By combining deterministic simulation testing with fault injection across virtualized clocks, systems engineers uncover subtle liveness bugs where leader leases expire mid-compaction. ",
)

_CODE_CORPUS: tuple[str, ...] = (
    "class WorkStealingDeque:\n"
    "    def __init__(self, capacity: int = 1024) -> None:\n"
    "        self._cap = capacity\n"
    "        self._buf = [None] * capacity\n"
    "        self._top = 0\n"
    "        self._bottom = 0\n\n"
    "    def push_bottom(self, task: object) -> bool:\n"
    "        b = self._bottom\n"
    "        t = self._top\n"
    "        if b - t >= self._cap:\n"
    "            return False\n"
    "        self._buf[b % self._cap] = task\n"
    "        self._bottom = b + 1\n"
    "        return True\n\n"
    "    def steal_top(self) -> object | None:\n"
    "        t = self._top\n"
    "        b = self._bottom\n"
    "        if t >= b:\n"
    "            return None\n"
    "        item = self._buf[t % self._cap]\n"
    "        self._top = t + 1\n"
    "        return item\n\n",
    "def tarjan_strongly_connected(adj: dict[int, list[int]]) -> list[list[int]]:\n"
    "    index = 0\n"
    "    indices: dict[int, int] = {}\n"
    "    lowlink: dict[int, int] = {}\n"
    "    stack: list[int] = []\n"
    "    on_stack: set[int] = set()\n"
    "    sccs: list[list[int]] = []\n"
    "    for root in adj:\n"
    "        if root in indices:\n"
    "            continue\n"
    "        call_stack: list[tuple[int, int]] = [(root, 0)]\n"
    "        indices[root] = lowlink[root] = index\n"
    "        index += 1\n"
    "        stack.append(root)\n"
    "        on_stack.add(root)\n"
    "        while call_stack:\n"
    "            u, ei = call_stack[-1]\n"
    "            neighbors = adj.get(u, [])\n"
    "            if ei < len(neighbors):\n"
    "                call_stack[-1] = (u, ei + 1)\n"
    "                v = neighbors[ei]\n"
    "                if v not in indices:\n"
    "                    indices[v] = lowlink[v] = index\n"
    "                    index += 1\n"
    "                    stack.append(v)\n"
    "                    on_stack.add(v)\n"
    "                    call_stack.append((v, 0))\n"
    "                elif v in on_stack:\n"
    "                    lowlink[u] = min(lowlink[u], indices[v])\n"
    "            else:\n"
    "                call_stack.pop()\n"
    "                if call_stack:\n"
    "                    parent = call_stack[-1][0]\n"
    "                    lowlink[parent] = min(lowlink[parent], lowlink[u])\n"
    "                if lowlink[u] == indices[u]:\n"
    "                    comp: list[int] = []\n"
    "                    while True:\n"
    "                        w = stack.pop()\n"
    "                        on_stack.remove(w)\n"
    "                        comp.append(w)\n"
    "                        if w == u:\n"
    "                            break\n"
    "                    sccs.append(comp)\n"
    "    return sccs\n\n",
)

_STRUCTURED_CORPUS: tuple[str, ...] = (
    '{"service":"checkout-gateway","region":"eu-central-1","slo_p99_ms":45,"dependencies":[{"name":"inventory-ledger","protocol":"grpc","retry_budget":0.15,"timeout_ms":18},{"name":"fraud-scorer","protocol":"http2","retry_budget":0.05,"timeout_ms":22}],"shards":[{"id":0,"primaries":["10.4.1.11","10.4.1.12"],"quorum":2},{"id":1,"primaries":["10.4.2.11","10.4.2.12"],"quorum":2}]}\n',
    "CREATE TABLE ledger_postings (\n"
    "    posting_id BIGINT PRIMARY KEY,\n"
    "    tenant_id UUID NOT NULL,\n"
    "    account_code VARCHAR(32) NOT NULL,\n"
    "    amount_minor BIGINT NOT NULL,\n"
    "    currency CHAR(3) NOT NULL,\n"
    "    created_at TIMESTAMPTZ NOT NULL\n"
    ");\n"
    "CREATE INDEX idx_ledger_tenant_account ON ledger_postings (tenant_id, account_code, created_at DESC);\n",
)

_DOMAIN_TASKS: dict[str, tuple[str, ...]] = {
    "prose": (
        "Summarize the architectural trade-offs above in three crisp paragraphs and recommend an operational mitigation checklist.",
        "Analyze how tail-latency amplification propagates across quorum reads in the system above and explain two concrete remedies.",
        "Write an executive post-mortem section explaining why lease expiration during background compaction caused availability loss and how to prevent recurrence.",
        "Compare leader-based consensus against leaderless quorum replication for the workload above, covering consistency, latency, and recovery.",
    ),
    "code": (
        "Extend the Python module above with a thread-safe ` BatchedWorkPool ` class including type annotations, docstrings, and unit assertions.",
        "Write an iterative cycle-aware topological scheduler in Python that consumes the strongly connected components above and handles dynamic task insertion.",
        "Refactor the implementation above to track per-worker contention counters and add a deterministic property test suite using standard library `unittest`.",
        "Implement an async backpressure wrapper in Python around the data structures above with bounded memory, timeout cancellation, and clean shutdown.",
    ),
    "structured": (
        'Output ONLY a valid JSON document matching the schema `{ "service_plan": [...], "sql_migrations": [...], "alerts": [...] }` derived from the specification above.',
        "Convert the service topology and SQL DDL above into a strict YAML Kubernetes + Prometheus alerting manifest with explicit resource limits and quorum rules.",
        "Generate a normalized JSON Schema (Draft 2020-12) and three synthetic JSON test records validating edge cases of the ledger postings and shard topology above.",
        "Produce a structured SQL query plan analysis + JSON capacity table computing IOPS, storage growth, and retry amplification per shard.",
    ),
}


def build_domain_prompt_batch(
    tokenizer,
    *,
    domain: str,
    target_tokens: int,
    concurrency: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``concurrency`` left-padded prompts of ``domain`` calibrated to ``target_tokens`` rendered tokens each."""
    corpora = {
        "prose": _PROSE_CORPUS,
        "code": _CODE_CORPUS,
        "structured": _STRUCTURED_CORPUS,
    }[domain]
    tasks = _DOMAIN_TASKS[domain]

    encoded_rows: list[torch.Tensor] = []
    for idx in range(concurrency):
        task = tasks[idx % len(tasks)] + f" (Request #{idx + 1})"
        base_rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": task}], tokenize=False, add_generation_prompt=True
        )
        base_ids = tokenizer(base_rendered, add_special_tokens=False).input_ids
        if len(base_ids) >= target_tokens:
            # Trim user task slightly if target_tokens is tiny (e.g. 64)
            short_task = tasks[idx % len(tasks)][:120] + f" (#{idx + 1})"
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": short_task}], tokenize=False, add_generation_prompt=True
            )
            ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids[0]
            encoded_rows.append(ids)
            continue

        # Grow context block from domain corpus to reach exact target_tokens
        chunks: list[str] = []
        step = 0
        while True:
            chunks.append(corpora[(idx + step) % len(corpora)])
            step += 1
            body = "".join(chunks) + "\n\nTask: " + task
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True
            )
            cand_ids = tokenizer(rendered, add_special_tokens=False).input_ids
            if len(cand_ids) >= target_tokens:
                # Trim prefix tokens inside body so total rendered length is within ~2 tokens of target_tokens
                overshoot = len(cand_ids) - target_tokens
                if overshoot > 4:
                    prefix_ids = tokenizer("".join(chunks), add_special_tokens=False).input_ids
                    keep_n = max(8, len(prefix_ids) - overshoot)
                    trimmed_ctx = tokenizer.decode(prefix_ids[:keep_n], skip_special_tokens=True)
                    body = trimmed_ctx + "\n\nTask: " + task
                    rendered = tokenizer.apply_chat_template(
                        [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True
                    )
                ids = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids[0]
                encoded_rows.append(ids)
                break

    max_len = max(int(r.numel()) for r in encoded_rows)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((concurrency, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((concurrency, max_len), dtype=torch.long, device=device)
    for b, row in enumerate(encoded_rows):
        pad_left = max_len - int(row.numel())
        input_ids[b, pad_left:] = row.to(device)
        attn_mask[b, pad_left:] = 1
    return input_ids, attn_mask


@torch.no_grad()
def batched_greedy_ar_decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> tuple[list[torch.Tensor], int, float]:
    """Batched ``C >= 1`` plain autoregressive greedy decoding."""
    backbone = backbone_with_layers(model)
    project = partial(resolve_head_transform(model).project, model.get_output_embeddings())
    batch_c = input_ids.shape[0]
    device = input_ids.device

    if input_ids.is_cuda:
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()

    valid_mask = attention_mask.to(device=device, dtype=torch.bool)
    out = backbone(input_ids=input_ids, attention_mask=valid_mask.long(), use_cache=True)
    cache = out.past_key_values
    next_tok = project(out.last_hidden_state[:, -1, :]).float().argmax(dim=-1, keepdim=True)

    generated: list[list[int]] = [[int(next_tok[b, 0].item())] for b in range(batch_c)]
    finished = [
        len(generated[b]) >= max_new_tokens or (eos_token_id is not None and generated[b][-1] == eos_token_id)
        for b in range(batch_c)
    ]

    while not all(finished):
        valid_mask = torch.cat((valid_mask, torch.ones((batch_c, 1), dtype=torch.bool, device=device)), dim=1)
        out = backbone(input_ids=next_tok, attention_mask=valid_mask.long(), past_key_values=cache, use_cache=True)
        next_tok = project(out.last_hidden_state[:, -1, :]).float().argmax(dim=-1, keepdim=True)
        for b in range(batch_c):
            if finished[b]:
                continue
            tok_b = int(next_tok[b, 0].item())
            generated[b].append(tok_b)
            if len(generated[b]) >= max_new_tokens or (eos_token_id is not None and tok_b == eos_token_id):
                finished[b] = True

    if input_ids.is_cuda:
        torch.cuda.synchronize(device)
    elapsed = max(1e-9, time.perf_counter() - t_start)

    seqs: list[torch.Tensor] = []
    tot_tokens = 0
    for b in range(batch_c):
        p_unpadded = input_ids[b][attention_mask[b].to(device=device, dtype=torch.bool)]
        g_slice = generated[b][:max_new_tokens]
        tot_tokens += len(g_slice)
        seqs.append(torch.cat((p_unpadded, torch.tensor(g_slice, dtype=input_ids.dtype, device=device)), dim=0))
    return seqs, tot_tokens, elapsed


@torch.no_grad()
def batched_release_1step_decode(
    model: torch.nn.Module,
    release_head: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> tuple[list[torch.Tensor], int, int, int, float]:
    """Batched ``C >= 1`` 1-step speculative decoding using NVIDIA's shipped 1.30B MoE release MTP head."""
    backbone = backbone_with_layers(model)
    input_emb = model.get_input_embeddings()
    project = partial(resolve_head_transform(model).project, model.get_output_embeddings())
    mixers = _mamba2_mixers(model)
    batch_c = input_ids.shape[0]
    device = input_ids.device

    captured_proj: dict[int, torch.Tensor] = {}
    capturing = False
    handles = []

    def make_hook(idx: int):
        def _hook(_mod, _args, out: torch.Tensor) -> None:
            if capturing:
                captured_proj[idx] = out

        return _hook

    for idx, mixer in mixers.items():
        handles.append(mixer.in_proj.register_forward_hook(make_hook(idx)))

    try:
        if input_ids.is_cuda:
            torch.cuda.synchronize(device)
        t_start = time.perf_counter()

        valid_mask = attention_mask.to(device=device, dtype=torch.bool)
        prefill = backbone(input_ids=input_ids, attention_mask=valid_mask.long(), use_cache=True)
        cache = prefill.past_key_values
        anchor_hidden = prefill.last_hidden_state[:, -1:, :]
        bonus_tok = project(anchor_hidden[:, 0, :]).float().argmax(dim=-1, keepdim=True)

        generated: list[list[int]] = [[int(bonus_tok[b, 0].item())] for b in range(batch_c)]
        finished = [
            len(generated[b]) >= max_new_tokens or (eos_token_id is not None and generated[b][-1] == eos_token_id)
            for b in range(batch_c)
        ]

        active_row_steps = 0
        accepted_total = 0

        while not all(finished):
            e_next = input_emb(bonus_tok)
            draft_h = release_head(e_next, anchor_hidden)
            draft_tok = project(draft_h[:, 0, :]).float().argmax(dim=-1, keepdim=True)

            verify_in = torch.cat((bonus_tok, draft_tok), dim=1)
            verify_mask = torch.cat((valid_mask, torch.ones((batch_c, 2), dtype=torch.bool, device=device)), dim=1)

            snap = _snapshot_recurrent_caches(cache)
            captured_proj.clear()
            capturing = True
            v_out = backbone(
                input_ids=verify_in, attention_mask=verify_mask.long(), past_key_values=cache, use_cache=True
            )
            capturing = False

            v_hid = v_out.last_hidden_state
            v_greedy = project(v_hid).float().argmax(dim=-1)

            accepted_per_row = torch.zeros((batch_c,), dtype=torch.long, device=device)
            next_bonus = bonus_tok.clone()

            for b in range(batch_c):
                if finished[b]:
                    continue
                active_row_steps += 1
                cand = int(draft_tok[b, 0].item())
                gold0 = int(v_greedy[b, 0].item())
                if cand == gold0:
                    accepted_total += 1
                    accepted_per_row[b] = 1
                    generated[b].append(cand)
                    if len(generated[b]) >= max_new_tokens or (eos_token_id is not None and cand == eos_token_id):
                        finished[b] = True
                        continue
                    b_tok = int(v_greedy[b, 1].item())
                    next_bonus[b, 0] = b_tok
                    generated[b].append(b_tok)
                    if len(generated[b]) >= max_new_tokens or (eos_token_id is not None and b_tok == eos_token_id):
                        finished[b] = True
                else:
                    accepted_per_row[b] = 0
                    next_bonus[b, 0] = gold0
                    generated[b].append(gold0)
                    if len(generated[b]) >= max_new_tokens or (eos_token_id is not None and gold0 == eos_token_id):
                        finished[b] = True

            if all(finished):
                break

            if bool((accepted_per_row == 1).all()):
                valid_mask = verify_mask
            else:
                valid_mask, _ = _compact_gqa_caches_left(cache, valid_mask, accepted_per_row, 1)
                for l_idx, (s_conv, s_rec) in snap.items():
                    mixer = mixers[l_idx]
                    proj_all = captured_proj[l_idx]
                    for b in range(batch_c):
                        if int(accepted_per_row[b].item()) == 1:
                            continue
                        new_c, new_r = _advance_mamba2_state_from_projected(
                            mixer, s_conv[b : b + 1], s_rec[b : b + 1], proj_all[b : b + 1, :1, :]
                        )
                        cache.layers[l_idx].conv_states[0][b : b + 1].copy_(new_c)
                        cache.layers[l_idx].recurrent_states[0][b : b + 1].copy_(new_r)

            row_idx = torch.arange(batch_c, device=device)
            anchor_hidden = v_hid[row_idx, accepted_per_row, :].unsqueeze(1)
            bonus_tok = next_bonus

        if input_ids.is_cuda:
            torch.cuda.synchronize(device)
        elapsed = max(1e-9, time.perf_counter() - t_start)

        seqs: list[torch.Tensor] = []
        tot_tokens = 0
        for b in range(batch_c):
            p_unpadded = input_ids[b][attention_mask[b].to(device=device, dtype=torch.bool)]
            g_slice = generated[b][:max_new_tokens]
            tot_tokens += len(g_slice)
            seqs.append(torch.cat((p_unpadded, torch.tensor(g_slice, dtype=input_ids.dtype, device=device)), dim=0))
        return seqs, tot_tokens, active_row_steps, accepted_total, elapsed
    finally:
        for h in handles:
            h.remove()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--head-checkpoint", required=True)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--concurrencies", default="1,2,4,8,16,32,64")
    parser.add_argument("--prompt-sizes", default="64,512,2048,8192")
    parser.add_argument("--domains", default="prose,code,structured")
    parser.add_argument("--mode", choices=["concurrency", "prompt_size", "domain_matrix", "all"], default="all")
    parser.add_argument("--skip-release-mtp", action="store_true")
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    apply_nemotron_h_patches()
    device = torch.device("cuda")
    dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()

    rel_head = None if args.skip_release_mtp else _load_release_mtp_head(model, args.model, dtype=dtype, device=device)
    ds_head = _load_dual_state_head_from_dir(
        model,
        args.head_checkpoint,
        block_size=args.block_size,
        use_target_kv=True,
        use_ssm_state=True,
        dtype=dtype,
        device=device,
    )

    concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    prompt_sizes = [int(x) for x in args.prompt_sizes.split(",") if x.strip()]
    domains = [x.strip() for x in args.domains.split(",") if x.strip()]

    # Build experiment cells (domain, prompt_tokens, concurrency)
    cells: list[tuple[str, int, int]] = []
    if args.mode in ("concurrency", "all"):
        for dom in domains:
            for c in concurrencies:
                cells.append((dom, 256, c))
    if args.mode in ("prompt_size", "all"):
        for dom in domains:
            for p_sz in prompt_sizes:
                for c in (1, 8):
                    if (dom, p_sz, c) not in cells:
                        cells.append((dom, p_sz, c))
    if args.mode == "domain_matrix":
        for dom in domains:
            for p_sz in prompt_sizes:
                for c in concurrencies:
                    if (dom, p_sz, c) not in cells:
                        cells.append((dom, p_sz, c))

    # Warmup
    w_ids, w_mask = build_domain_prompt_batch(
        tokenizer, domain="prose", target_tokens=64, concurrency=2, device=device
    )
    batched_greedy_ar_decode(model, w_ids, w_mask, max_new_tokens=8, eos_token_id=tokenizer.eos_token_id)
    if rel_head is not None:
        batched_release_1step_decode(
            model, rel_head, w_ids, w_mask, max_new_tokens=8, eos_token_id=tokenizer.eos_token_id
        )
    speculative_decode_dual_state_batched(
        model,
        w_ids,
        w_mask,
        head=ds_head,
        max_new_tokens=8,
        max_block_size=args.block_size,
        dynamic_width=True,
        eos_token_id=tokenizer.eos_token_id,
    )

    records: list[dict] = []
    for dom, p_sz, c in cells:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        inp_ids, attn_mask = build_domain_prompt_batch(
            tokenizer, domain=dom, target_tokens=p_sz, concurrency=c, device=device
        )
        actual_mean_prompt_len = float(attn_mask.sum().item() / c)

        # 1. Plain AR
        ar_seqs, ar_tok, ar_dt = batched_greedy_ar_decode(
            model, inp_ids, attn_mask, max_new_tokens=args.max_new_tokens, eos_token_id=tokenizer.eos_token_id
        )
        ar_agg_tps = ar_tok / ar_dt
        ar_stream_tps = (ar_tok / c) / ar_dt

        cell_rec: dict = {
            "domain": dom,
            "target_prompt_tokens": p_sz,
            "actual_mean_prompt_tokens": round(actual_mean_prompt_len, 1),
            "concurrency": c,
            "max_new_tokens": args.max_new_tokens,
            "plain_ar": {
                "aggregate_tok_per_s": round(ar_agg_tps, 3),
                "per_stream_tok_per_s": round(ar_stream_tps, 3),
                "total_tokens": ar_tok,
                "elapsed_s": round(ar_dt, 3),
            },
        }

        # 2. Shipped 1.30B Release MTP
        if rel_head is not None:
            rel_seqs, rel_tok, rel_steps, rel_acc, rel_dt = batched_release_1step_decode(
                model,
                rel_head,
                inp_ids,
                attn_mask,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )
            rel_agg_tps = rel_tok / rel_dt
            rel_tau = (rel_acc + rel_steps) / max(1, rel_steps)
            check_n = min(c, 4)
            rel_gaps = []
            for b in range(check_n):
                _, g = _first_split_logprob_gap(model, ar_seqs[b].unsqueeze(0), rel_seqs[b].unsqueeze(0))
                rel_gaps.append(g)
            cell_rec["release_mtp_1p3b"] = {
                "aggregate_tok_per_s": round(rel_agg_tps, 3),
                "per_stream_tok_per_s": round((rel_tok / c) / rel_dt, 3),
                "speedup_vs_ar": round(rel_agg_tps / ar_agg_tps, 4),
                "mean_tau": round(rel_tau, 4),
                "max_checked_split_logprob_gap": round(max(rel_gaps, default=0.0), 4),
            }

        # 3. Zero-KV Dual-State (Dynamic width & Fixed K=8, plus K=4 at high C)
        modes: list[tuple[bool, int, str]] = [
            (True, args.block_size, "dual_state_dynamic"),
            (False, args.block_size, f"dual_state_fixed_k{args.block_size}"),
            (False, 4, "dual_state_fixed_k4"),
        ]
        for dyn_flag, k_cap, tag in modes:
            res = speculative_decode_dual_state_batched(
                model,
                inp_ids,
                attn_mask,
                head=ds_head,
                max_new_tokens=args.max_new_tokens,
                max_block_size=k_cap,
                dynamic_width=dyn_flag,
                eos_token_id=tokenizer.eos_token_id,
            )
            check_n = min(c, 4)
            gaps = []
            exact_cnt = 0
            for b in range(check_n):
                ex, g = _first_split_logprob_gap(model, ar_seqs[b].unsqueeze(0), res.sequences[b].unsqueeze(0))
                exact_cnt += int(ex)
                gaps.append(g)
            cell_rec[tag] = {
                "aggregate_tok_per_s": round(res.aggregate_tokens_per_second, 3),
                "per_stream_tok_per_s": round(res.per_stream_tokens_per_second, 3),
                "speedup_vs_ar": round(res.aggregate_tokens_per_second / ar_agg_tps, 4),
                "mean_tau": round(res.mean_accepted_tokens_per_row_step, 4),
                "mean_gamma": round(res.mean_chosen_block_size, 3),
                "checked_exact_match_rate": round(exact_cnt / max(1, check_n), 4),
                "max_checked_split_logprob_gap": round(max(gaps, default=0.0), 4),
            }

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        cell_rec["peak_vram_gib"] = round(peak_gb, 2)
        records.append(cell_rec)
        logger.info(
            f"[{dom} | P={int(actual_mean_prompt_len)} | C={c} | VRAM={peak_gb:.1f}GiB] "
            f"AR={ar_agg_tps:.1f} tok/s | "
            + (
                f"Rel1.3B={cell_rec['release_mtp_1p3b']['aggregate_tok_per_s']:.1f} ({cell_rec['release_mtp_1p3b']['speedup_vs_ar']:.2f}x) | "
                if rel_head is not None
                else ""
            )
            + f"DS_dyn={cell_rec['dual_state_dynamic']['aggregate_tok_per_s']:.1f} ({cell_rec['dual_state_dynamic']['speedup_vs_ar']:.2f}x, tau={cell_rec['dual_state_dynamic']['mean_tau']:.2f}, g={cell_rec['dual_state_dynamic']['mean_gamma']:.1f}) | "
            + f"DS_k4={cell_rec['dual_state_fixed_k4']['aggregate_tok_per_s']:.1f} ({cell_rec['dual_state_fixed_k4']['speedup_vs_ar']:.2f}x, tau={cell_rec['dual_state_fixed_k4']['mean_tau']:.2f}) | "
            + f"DS_k8={cell_rec[f'dual_state_fixed_k{args.block_size}']['aggregate_tok_per_s']:.1f} ({cell_rec[f'dual_state_fixed_k{args.block_size}']['speedup_vs_ar']:.2f}x, tau={cell_rec[f'dual_state_fixed_k{args.block_size}']['mean_tau']:.2f})"
        )
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps({"records": records}, indent=2) + "\n", encoding="utf-8")

    logger.info(f"Completed sweep ({len(records)} cells) -> {args.output_json}")


if __name__ == "__main__":
    main()

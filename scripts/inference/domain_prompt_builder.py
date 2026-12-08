"""Domain (`prose`, `code`, `structured`), prompt-size (`64..8192+` tokens), and concurrency (`C=1..128+`) prompt builder
with zero training-stack (`peft`/`trl`) dependencies so both `halo:vllm-0.32.0` / `SGLang` serving containers and
`halo:blackwell-1.3.0` share identical calibrated evaluation prompts."""

from __future__ import annotations

from typing import Any

import torch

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
        "Extend the Python module above with a thread-safe `BatchedWorkPool` class including type annotations, docstrings, and unit assertions.",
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


def build_domain_prompt_token_lists(
    tokenizer: Any,
    *,
    domain: str,
    target_tokens: int,
    concurrency: int,
) -> list[list[int]]:
    """Build ``concurrency`` unpadded prompt token-ID lists of ``domain`` calibrated to ``target_tokens`` tokens each."""
    corpora = {
        "prose": _PROSE_CORPUS,
        "code": _CODE_CORPUS,
        "structured": _STRUCTURED_CORPUS,
    }[domain]
    tasks = _DOMAIN_TASKS[domain]

    encoded_rows: list[list[int]] = []
    for idx in range(concurrency):
        task = tasks[idx % len(tasks)] + f" (Request #{idx + 1})"
        base_rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": task}], tokenize=False, add_generation_prompt=True
        )
        base_ids = list(tokenizer(base_rendered, add_special_tokens=False).input_ids)
        if len(base_ids) >= target_tokens:
            short_task = tasks[idx % len(tasks)][:120] + f" (#{idx + 1})"
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": short_task}], tokenize=False, add_generation_prompt=True
            )
            encoded_rows.append(list(tokenizer(rendered, add_special_tokens=False).input_ids))
            continue

        chunks: list[str] = []
        step = 0
        while True:
            chunks.append(corpora[(idx + step) % len(corpora)])
            step += 1
            body = "".join(chunks) + "\n\nTask: " + task
            rendered = tokenizer.apply_chat_template(
                [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True
            )
            cand_ids = list(tokenizer(rendered, add_special_tokens=False).input_ids)
            if len(cand_ids) >= target_tokens:
                overshoot = len(cand_ids) - target_tokens
                if overshoot > 4:
                    prefix_ids = list(tokenizer("".join(chunks), add_special_tokens=False).input_ids)
                    keep_n = max(8, len(prefix_ids) - overshoot)
                    trimmed_ctx = tokenizer.decode(prefix_ids[:keep_n], skip_special_tokens=True)
                    body = trimmed_ctx + "\n\nTask: " + task
                    rendered = tokenizer.apply_chat_template(
                        [{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True
                    )
                    cand_ids = list(tokenizer(rendered, add_special_tokens=False).input_ids)
                encoded_rows.append(cand_ids)
                break
    return encoded_rows


def build_domain_prompt_batch(
    tokenizer: Any,
    *,
    domain: str,
    target_tokens: int,
    concurrency: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``concurrency`` left-padded prompt tensors of ``domain`` calibrated to ``target_tokens`` tokens each."""
    encoded_rows = build_domain_prompt_token_lists(
        tokenizer, domain=domain, target_tokens=target_tokens, concurrency=concurrency
    )
    max_len = max(len(r) for r in encoded_rows)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    input_ids = torch.full((concurrency, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((concurrency, max_len), dtype=torch.long, device=device)
    for b, row in enumerate(encoded_rows):
        pad_left = max_len - len(row)
        input_ids[b, pad_left:] = torch.tensor(row, dtype=torch.long, device=device)
        attn_mask[b, pad_left:] = 1
    return input_ids, attn_mask

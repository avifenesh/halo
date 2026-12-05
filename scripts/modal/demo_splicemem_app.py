#!/usr/bin/env python3
"""
Live Interactive Modal B200 Playground for #3 SpliceMem (White Circle Halo Post-Training Competition).

Demonstrates LIVE on real NVIDIA B200 hardware with merged SpliceMem-v12-Gold (`meta-models/Muse-Glimmer-30B`):
  1. 4.0x Block KV Cache Compression (retaining ONLY Glimmer's 13 literal NoPE global layers {3,7,...,51},
     dropping all 39 sliding-window RoPE layers for cached blocks).
  2. Order-Free Permutation Invariance: Live side-by-side Full 52L Prefill vs SpliceMem 13L Order A vs
     SpliceMem 13L Reversed Order B (zero re-encoding of cached blocks!).
  3. Live In-Place O(1) Block KV Hot-Swap: Edit any single document block and re-query by re-encoding ONLY
     that 1 mutated block while leaving the other N-1 blocks' 13L KV tensors untouched in GPU memory.

Deploy:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy scripts/modal/demo_splicemem_app.py

Scales to zero after 180s idle (max_containers=1) so idle cost is $0.
"""
from __future__ import annotations

import pathlib
import time
import uuid
from typing import Any, Dict, List, Optional

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/work")

app = modal.App("halo-splicemem-demo")

demo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .pip_install("fastapi[standard]>=0.115.0")
    .env(
        {
            "PYTHONPATH": "/work:/work/scripts/eval",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
if modal.is_local():
    demo_image = (
        demo_image
        .add_local_dir(str(REPO_ROOT / "scripts" / "eval"), remote_path="/work/scripts/eval")
    )

volume = modal.Volume.from_name("halo-splicemem", create_if_missing=False, version=2)

MODEL_DIR = "/mnt/halo/models/muse-glimmer-30b-splicemem-v12-c250"
SYSTEM_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: low.\n"
    '# Valid recipients: "self", "user".\n'
    "Answer the question based strictly on the provided memory blocks. "
    "Be concise and exact.<|eot|><|start|>user<|message|>Here are the archived memory blocks:\n\n"
)

PRESETS: List[Dict[str, Any]] = [
    {
        "id": "multihop_wiki",
        "title": "2-Hop Cross-Block Bridge (Real-Style)",
        "question": "What is the exact vault clearance code assigned to the chief architect of Project Solaria?",
        "blocks": [
            "=== MEMORY BLOCK 1 ===\nProject Solaria (est. 2024) is an orbital solar concentrator managed by Meridian Spaceworks. Its chief architect is Dr. Helena Vance, appointed following the Zurich Thermal Symposium.",
            "=== MEMORY BLOCK 2 ===\nProject Borealis is a deep-sea geothermal array led by Dr. Marcus Sterling. Its clearance vault uses code BL-4091-K8 under Maritime Directive 19.",
            "=== MEMORY BLOCK 3 ===\nSecurity Personnel Ledger (Q4 Revision): Dr. Marcus Sterling holds clearance code BL-4091-K8 (Sector 4). Dr. Helena Vance holds clearance code SL-8842-Q9 (Sector 9). Dr. Nadia Okafor holds clearance code NX-1120-R3 (Sector 2).",
            "=== MEMORY BLOCK 4 ===\nFacility Compliance Log: Meridian Spaceworks completed quarterly thermal calibration on 2025-09-14 with zero drift alerts across redundant mirror nodes.",
            "=== MEMORY BLOCK 5 ===\nProject Helios is a terrestrial fusion testbed overseen by Dr. Nadia Okafor. Routine coolant diagnostics verified stable plasma containment across all 12 coils.",
            "=== MEMORY BLOCK 6 ===\nArchive Checksum Report: Backup tapes #441 through #489 passed parity verification at the Geneva cold-storage annex without exception.",
        ],
    },
    {
        "id": "hamming1_verbatim",
        "title": "1-Char Hamming Verbatim Binding",
        "question": "Return ONLY the exact case-sensitive verification token assigned to Unit Kestrel-7.",
        "blocks": [
            "=== MEMORY BLOCK 1 ===\nTelemetry Credential — Unit Kestrel-6: verification token = 9aF4cE21bD8073eA (Primary relay, North Ridge).",
            "=== MEMORY BLOCK 2 ===\nTelemetry Credential — Unit Kestrel-7: verification token = 9aF4cE21BD8073eA (Primary relay, South Ridge).",
            "=== MEMORY BLOCK 3 ===\nTelemetry Credential — Unit Kestrel-8: verification token = 9aF4ce21BD8073eA (Standby relay, East Ridge).",
            "=== MEMORY BLOCK 4 ===\nTelemetry Credential — Unit Falcon-7: verification token = 9aF4cE21bD8073EA (Auxiliary relay, West Ridge).",
            "=== MEMORY BLOCK 5 ===\nAudit Note: All telemetry credentials are case-sensitive 16-character hexadecimal keys rotated every 90 days.",
        ],
    },
    {
        "id": "temporal_ledger",
        "title": "Order-Free Temporal Revision",
        "question": "What is the latest active monthly maintenance budget (in USD) for Observatory Gamma?",
        "blocks": [
            "=== MEMORY BLOCK 1 ===\n[Timestamp: 2025-03-10] Budget Bulletin: Observatory Gamma monthly maintenance allocation set to $42,500 following optical bench upgrade.",
            "=== MEMORY BLOCK 2 ===\n[Timestamp: 2025-11-02] Budget Bulletin: Observatory Gamma monthly maintenance allocation revised to $58,900 due to cryogenic sensor expansion.",
            "=== MEMORY BLOCK 3 ===\n[Timestamp: 2025-07-18] Budget Bulletin: Observatory Gamma monthly maintenance allocation adjusted to $49,200 after dome motor replacement.",
            "=== MEMORY BLOCK 4 ===\n[Timestamp: 2025-12-01] Budget Bulletin: Observatory Delta monthly maintenance allocation revised to $71,400 for radio array recalibration.",
            "=== MEMORY BLOCK 5 ===\n[Timestamp: 2025-01-15] Budget Bulletin: Observatory Gamma initial annual kickoff allocation set to $38,000 per month.",
        ],
    },
]


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SpliceMem — Live B200 Zero-RoPE 13L-NoPE KV Splicing Playground</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131924; --panel2: #1a2232; --border: #263147;
    --text: #e8eef7; --muted: #8fa1bf; --accent: #5eead4; --accent2: #60a5fa;
    --warn: #fbbf24; --good: #34d399; --bad: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    border-bottom: 1px solid var(--border); padding: 18px 28px;
    background: linear-gradient(135deg, #0f1624 0%, #111c2d 100%);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  }
  h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
  h1 span { color: var(--accent); }
  .sub { font-size: 13px; color: var(--muted); margin-top: 2px; }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; }
  .badge {
    font-size: 12px; padding: 4px 10px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--border); color: var(--accent);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  main { max-width: 1280px; margin: 0 auto; padding: 22px 24px 48px; }
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; align-items: center; }
  .presets label { font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); margin-right: 4px; }
  button {
    cursor: pointer; border-radius: 8px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--text); padding: 8px 14px; font-size: 13px; font-weight: 600;
    transition: all .15s ease;
  }
  button:hover { border-color: var(--accent); }
  button.primary {
    background: linear-gradient(135deg, #0d9488, #2563eb); border-color: transparent; color: #fff;
  }
  button.primary:hover { filter: brightness(1.1); }
  button.swap { background: #292012; border-color: #b45309; color: var(--warn); padding: 5px 10px; font-size: 12px; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 20px; }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }
  .card h2 {
    margin: 0 0 12px; font-size: 14px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
    display: flex; justify-content: space-between; align-items: center;
  }
  .qbox {
    width: 100%; background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; font-size: 14px; font-family: inherit; margin-bottom: 14px;
  }
  .blk {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; margin-bottom: 10px;
  }
  .blk-hdr {
    display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;
    font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace;
  }
  .blk textarea {
    width: 100%; min-height: 62px; resize: vertical; background: #0e1420; color: var(--text);
    border: 1px solid #222c40; border-radius: 6px; padding: 8px; font-size: 12.5px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 14px; }
  .metric {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px;
  }
  .metric .k { font-size: 11px; text-transform: uppercase; color: var(--muted); letter-spacing: .05em; }
  .metric .v { font-size: 22px; font-weight: 700; margin-top: 2px; color: var(--accent); font-family: ui-monospace, monospace; }
  .metric .s { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
  .arm {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; margin-bottom: 12px;
  }
  .arm-hdr { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
  .arm-title { font-weight: 700; font-size: 14px; }
  .arm-stats { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
  .ans {
    background: #0b1019; border: 1px solid #223047; border-radius: 6px; padding: 10px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; white-space: pre-wrap;
  }
  .pill-ok { background: #064e3b; color: #6ee7b7; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .pill-diff { background: #7f1d1d; color: #fca5a5; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .status { font-size: 13px; color: var(--accent2); margin: 10px 0; min-height: 20px; }
</style>
</head>
<body>
<header>
  <div>
    <h1><span>#3 SpliceMem</span> — Live NVIDIA B200 Playground</h1>
    <div class="sub">Zero-RoPE, SWA-Dropped, Order-Free 13L-NoPE Global KV Splicing on Muse-Glimmer-30B (White Circle Halo Competition)</div>
  </div>
  <div class="badges" id="hwBadges">
    <span class="badge">13/52 Global NoPE Layers</span>
    <span class="badge">4.0x Block KV Compression</span>
    <span class="badge" id="gpuBadge">Loading GPU telemetry...</span>
  </div>
</header>

<main>
  <div class="presets">
    <label>Presets:</label>
    <div id="presetBtns" style="display:flex;gap:8px;flex-wrap:wrap;"></div>
    <div style="flex:1"></div>
    <button class="primary" id="runBtn" onclick="runAll()">Run Live 3-Way Comparison on B200</button>
  </div>

  <div class="status" id="statusLine">Select a preset (or edit blocks below) and click Run to execute live on Modal B200.</div>

  <div class="grid">
    <div class="card">
      <h2>
        <span>Memory Blocks &amp; Query</span>
        <span style="font-size:11px;font-weight:500;">After running once, edit any block &amp; click ⚡ Hot-Swap!</span>
      </h2>
      <input class="qbox" id="questionInput" placeholder="Enter question..." />
      <div id="blocksContainer"></div>
    </div>

    <div class="card">
      <h2>
        <span>Live B200 Execution Results</span>
        <span id="permBadge"></span>
      </h2>
      <div class="metrics">
        <div class="metric">
          <div class="k">Warm TTFT Speedup</div>
          <div class="v" id="mSpeedup">—</div>
          <div class="s" id="mTtftSub">Full 52L vs Splice 13L</div>
        </div>
        <div class="metric">
          <div class="k">Block KV Memory</div>
          <div class="v" id="mKvRatio">4.00x</div>
          <div class="s" id="mKvSub">52L vs 13L NoPE</div>
        </div>
        <div class="metric">
          <div class="k">O(1) Hot-Swap Latency</div>
          <div class="v" id="mSwap">—</div>
          <div class="s" id="mSwapSub">Edit 1 block &amp; test live</div>
        </div>
      </div>

      <div class="arm">
        <div class="arm-hdr">
          <div class="arm-title">Arm 1 — Full 52-Layer Prefill (Baseline)</div>
          <div class="arm-stats" id="statFull">—</div>
        </div>
        <div class="ans" id="ansFull">Waiting for run...</div>
      </div>

      <div class="arm">
        <div class="arm-hdr">
          <div class="arm-title" style="color:var(--accent)">Arm 2 — SpliceMem 13L-NoPE (Order A: 1..N)</div>
          <div class="arm-stats" id="statSplA">—</div>
        </div>
        <div class="ans" id="ansSplA">Waiting for run...</div>
      </div>

      <div class="arm">
        <div class="arm-hdr">
          <div class="arm-title" style="color:var(--accent2)">Arm 3 — SpliceMem 13L-NoPE (Reversed Order B: N..1, Zero Re-Encode)</div>
          <div class="arm-stats" id="statSplB">—</div>
        </div>
        <div class="ans" id="ansSplB">Waiting for run...</div>
      </div>
    </div>
  </div>
</main>

<script>
let PRESETS = [];
let sessionId = null;

async function init() {
  const r = await fetch('/api/health');
  const h = await r.json();
  document.getElementById('gpuBadge').textContent = `${h.gpu_name} · ${h.model_tag}`;
  PRESETS = h.presets;
  const wrap = document.getElementById('presetBtns');
  PRESETS.forEach((p, idx) => {
    const b = document.createElement('button');
    b.textContent = p.title;
    b.onclick = () => loadPreset(idx);
    wrap.appendChild(b);
  });
  loadPreset(0);
}

function loadPreset(idx) {
  const p = PRESETS[idx];
  sessionId = null;
  document.getElementById('questionInput').value = p.question;
  renderBlocks(p.blocks);
  document.getElementById('mSwap').textContent = '—';
  document.getElementById('mSwapSub').textContent = 'Run once first, then edit any block';
}

function renderBlocks(blocks) {
  const c = document.getElementById('blocksContainer');
  c.innerHTML = '';
  blocks.forEach((txt, i) => {
    const div = document.createElement('div');
    div.className = 'blk';
    div.innerHTML = `
      <div class="blk-hdr">
        <span>Block ${i + 1} (Independent 13L-NoPE KV Slot)</span>
        <button class="swap" id="swapBtn_${i}" onclick="hotSwap(${i})" ${sessionId ? '' : 'disabled'}>
          ⚡ Hot-Swap Only Block ${i + 1}
        </button>
      </div>
      <textarea id="blk_${i}"></textarea>
    `;
    c.appendChild(div);
    document.getElementById(`blk_${i}`).value = txt;
  });
}

function getBlocks() {
  const out = [];
  let i = 0;
  while (document.getElementById(`blk_${i}`)) {
    out.push(document.getElementById(`blk_${i}`).value);
    i++;
  }
  return out;
}

async function runAll() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  document.getElementById('statusLine').textContent = 'Executing Full 52L + SpliceMem 13L (Order A & Reversed Order B) live on NVIDIA B200...';
  try {
    const res = await fetch('/api/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        question: document.getElementById('questionInput').value,
        blocks: getBlocks(),
      }),
    });
    const d = await res.json();
    sessionId = d.session_id;
    document.querySelectorAll('button.swap').forEach(b => b.disabled = false);

    document.getElementById('mSpeedup').textContent = `${d.ttft_speedup_x.toFixed(2)}x`;
    document.getElementById('mTtftSub').textContent = `${d.full_ttft_ms} ms -> ${d.splice_a_ttft_ms} ms`;
    document.getElementById('mKvRatio').textContent = `${d.kv_compression_x.toFixed(2)}x`;
    document.getElementById('mKvSub').textContent = `${d.kv_52l_mb} MB -> ${d.kv_13l_mb} MB`;

    document.getElementById('statFull').textContent = `TTFT ${d.full_ttft_ms} ms · KV ${d.kv_52l_mb} MB`;
    document.getElementById('ansFull').textContent = d.ans_full;

    document.getElementById('statSplA').textContent = `TTFT ${d.splice_a_ttft_ms} ms (Cold encode ${d.cold_encode_ms} ms) · KV ${d.kv_13l_mb} MB`;
    document.getElementById('ansSplA').textContent = d.ans_splice_a;

    document.getElementById('statSplB').textContent = `TTFT ${d.splice_b_ttft_ms} ms (0 ms block re-encode!)`;
    document.getElementById('ansSplB').textContent = d.ans_splice_b;

    const pb = document.getElementById('permBadge');
    pb.innerHTML = d.perm_exact_match
      ? '<span class="pill-ok">✓ EXACT ORDER-FREE MATCH (A == B)</span>'
      : '<span class="pill-diff">A != B</span>';
    document.getElementById('statusLine').textContent = `Live B200 run complete! Session ${sessionId.slice(0,8)} cached — edit any block and click ⚡ Hot-Swap to mutate 1 block with 0 re-encoding of the other ${d.n_blocks - 1} blocks.`;
  } catch (e) {
    document.getElementById('statusLine').textContent = 'Error: ' + e;
  } finally {
    btn.disabled = false;
  }
}

async function hotSwap(idx) {
  if (!sessionId) return;
  document.getElementById('statusLine').textContent = `⚡ Hot-swapping ONLY Block ${idx + 1} in GPU 13L-NoPE cache (0 re-encode of other blocks)...`;
  const res = await fetch('/api/hotswap', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      session_id: sessionId,
      block_idx: idx,
      new_text: document.getElementById(`blk_${idx}`).value,
      question: document.getElementById('questionInput').value,
    }),
  });
  const d = await res.json();
  document.getElementById('mSwap').textContent = `${d.hotswap_encode_ms} ms`;
  document.getElementById('mSwapSub').textContent = `vs ${d.full_reprefill_ms} ms Full (${d.hotswap_speedup_x}x faster)`;
  document.getElementById('statFull').textContent = `Full Re-Prefill ${d.full_reprefill_ms} ms · KV ${d.kv_52l_mb} MB`;
  document.getElementById('ansFull').textContent = d.ans_full;
  document.getElementById('statSplA').textContent = `Hot-Swap ${d.hotswap_encode_ms} ms + Query ${d.splice_ttft_ms} ms`;
  document.getElementById('ansSplA').textContent = d.ans_splice;
  document.getElementById('statusLine').textContent = `⚡ Mutated Block ${idx + 1} in ${d.hotswap_encode_ms} ms (re-encoded 1/${d.n_blocks} blocks; ${d.n_blocks - 1} blocks untouched in 13L KV cache)!`;
}

init();
</script>
</body>
</html>
"""


@app.cls(
    image=demo_image,
    gpu="B200:1",
    cpu=8.0,
    memory=65536,
    volumes={"/mnt/halo": volume},
    scaledown_window=180,
    max_containers=1,
    timeout=600,
)
class SpliceMemDemo:
    @modal.enter()
    def load_model(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.device = torch.device("cuda:0")
        self.gpu_name = torch.cuda.get_device_name(0)
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_DIR,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
            local_files_only=True,
        )
        self.model.eval()
        self.lm = self.model.model.language_model
        self.global_layers = [
            i for i, lt in enumerate(self.lm.config.layer_types) if lt == "full_attention"
        ]
        self.local_layers = [
            i for i, lt in enumerate(self.lm.config.layer_types) if lt != "full_attention"
        ]
        self.stop_ids = {self.tok.eos_token_id}
        for s in ("<|eot|>", "<|end_of_text|>"):
            tid = self.tok.convert_tokens_to_ids(s)
            if isinstance(tid, int) and tid >= 0:
                self.stop_ids.add(tid)
        self.prefix_ids = self.tok(
            SYSTEM_PREFIX, return_tensors="pt", add_special_tokens=False
        ).input_ids.to(self.device)
        self.p_len = int(self.prefix_ids.shape[1])
        self.sessions: Dict[str, Dict[str, Any]] = {}
        # Warmup forward pass
        with torch.no_grad():
            _ = self.lm(input_ids=self.prefix_ids, use_cache=True)
        torch.cuda.synchronize()

    def _extract_answer(self, raw: str) -> str:
        import re

        m = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw, re.S)
        seg = (m.group(1) if m else raw).replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()
        return seg or raw.strip()

    def _run_full_52l(self, blocks: List[str], q_ids) -> tuple[str, float, float]:
        import torch
        from eval_splicemem_longctx import greedy_decode_from_cache

        blk_ids = [
            self.tok(b + "\n\n", return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            for b in blocks
        ]
        full_ctx = torch.cat([self.prefix_ids] + blk_ids, dim=1)
        total_toks = int(full_ctx.shape[1])
        # Compute 52L block KV footprint (MB)
        blk_toks = sum(int(t.shape[1]) for t in blk_ids)
        h_kv = int(self.lm.config.num_key_value_heads)
        d_h = int(self.lm.config.head_dim)
        kv_52l_mb = (52 * 2 * h_kv * blk_toks * d_h * 2) / (1024.0 ** 2)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            f_cache = self.lm(input_ids=full_ctx, use_cache=True).past_key_values
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            gen_ids, q_ms = greedy_decode_from_cache(
                self.model,
                self.lm,
                q_ids,
                f_cache,
                total_toks,
                160,
                self.stop_ids,
                False,
            )
        del f_cache
        raw = self.tok.decode(gen_ids, skip_special_tokens=False)
        return self._extract_answer(raw), round(ttft_ms + q_ms, 1), round(kv_52l_mb, 2)

    def _run_splice_order(
        self, prefix_cache, per_blk: List[Any], order: List[int], q_ids
    ) -> tuple[str, float]:
        import torch
        from eval_splicemem_longctx import greedy_decode_from_cache, splice_blocks

        with torch.no_grad():
            sp_cache = splice_blocks(prefix_cache, per_blk, self.global_layers, order)
            gen_ids, q_ms = greedy_decode_from_cache(
                self.model,
                self.lm,
                q_ids,
                sp_cache,
                self.p_len,
                160,
                self.stop_ids,
                True,
            )
        del sp_cache
        raw = self.tok.decode(gen_ids, skip_special_tokens=False)
        return self._extract_answer(raw), round(q_ms, 1)

    @modal.asgi_app()
    def web(self):
        import torch
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse
        from pydantic import BaseModel
        from eval_splicemem_longctx import encode_blocks_fast

        api = FastAPI(title="SpliceMem Live B200 Playground")

        class RunReq(BaseModel):
            question: str
            blocks: List[str]

        class HotSwapReq(BaseModel):
            session_id: str
            block_idx: int
            new_text: str
            question: str

        @api.get("/", response_class=HTMLResponse)
        def index():
            return HTML_PAGE

        @api.get("/api/health")
        def health():
            return {
                "status": "ok",
                "gpu_name": self.gpu_name,
                "model_tag": "SpliceMem-v12-Gold (Muse-Glimmer-30B)",
                "global_nope_layers": self.global_layers,
                "n_global_layers": len(self.global_layers),
                "n_local_swa_dropped": len(self.local_layers),
                "kv_compression_x": round(52.0 / max(1, len(self.global_layers)), 2),
                "presets": PRESETS,
            }

        @api.post("/api/run")
        def run_compare(req: RunReq):
            blocks = [b.strip() for b in req.blocks if b.strip()]
            if not blocks or len(blocks) > 16:
                raise HTTPException(400, "Provide between 1 and 16 non-empty blocks.")
            q_suf = f"\nQuestion: {req.question.strip()}\nAnswer:<|eot|><|start|>assistant"
            q_ids = self.tok(q_suf, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

            # 1. Full 52L Prefill
            ans_full, full_ttft_ms, kv_52l_mb = self._run_full_52l(blocks, q_ids)

            # 2. Cold 13L Independent Block Encode (ONE-TIME)
            blk_ids = [
                self.tok(b + "\n\n", return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
                for b in blocks
            ]
            blk_toks = sum(int(t.shape[1]) for t in blk_ids)
            h_kv = int(self.lm.config.num_key_value_heads)
            d_h = int(self.lm.config.head_dim)
            kv_13l_mb = round((len(self.global_layers) * 2 * h_kv * blk_toks * d_h * 2) / (1024.0 ** 2), 2)

            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            with torch.no_grad():
                prefix_cache, per_blk = encode_blocks_fast(
                    self.lm, self.prefix_ids, blk_ids, self.global_layers, batch_size=8
                )
            torch.cuda.synchronize()
            cold_encode_ms = round((time.perf_counter() - tc0) * 1000.0, 1)

            # 3. Order A (1..N) and Reversed Order B (N..1) with ZERO block re-encoding!
            order_a = list(range(len(blocks)))
            order_b = list(reversed(order_a))
            ans_a, ttft_a = self._run_splice_order(prefix_cache, per_blk, order_a, q_ids)
            ans_b, ttft_b = self._run_splice_order(prefix_cache, per_blk, order_b, q_ids)

            # Keep latest 4 sessions bounded in GPU memory
            if len(self.sessions) >= 4:
                oldest = next(iter(self.sessions))
                del self.sessions[oldest]
                torch.cuda.empty_cache()
            sid = uuid.uuid4().hex
            self.sessions[sid] = {
                "blocks": blocks,
                "prefix_cache": prefix_cache,
                "per_blk": per_blk,
            }
            return {
                "session_id": sid,
                "n_blocks": len(blocks),
                "ans_full": ans_full,
                "ans_splice_a": ans_a,
                "ans_splice_b": ans_b,
                "perm_exact_match": (ans_a.strip() == ans_b.strip()),
                "full_ttft_ms": full_ttft_ms,
                "cold_encode_ms": cold_encode_ms,
                "splice_a_ttft_ms": ttft_a,
                "splice_b_ttft_ms": ttft_b,
                "ttft_speedup_x": round(full_ttft_ms / max(0.1, ttft_a), 2),
                "kv_52l_mb": kv_52l_mb,
                "kv_13l_mb": kv_13l_mb,
                "kv_compression_x": round(kv_52l_mb / max(0.01, kv_13l_mb), 2),
            }

        @api.post("/api/hotswap")
        def hotswap(req: HotSwapReq):
            sess = self.sessions.get(req.session_id)
            if not sess:
                raise HTTPException(404, "Session expired — click Run first.")
            idx = req.block_idx
            blocks = list(sess["blocks"])
            if idx < 0 or idx >= len(blocks):
                raise HTTPException(400, "Invalid block index.")
            blocks[idx] = req.new_text.strip()
            sess["blocks"] = blocks

            q_suf = f"\nQuestion: {req.question.strip()}\nAnswer:<|eot|><|start|>assistant"
            q_ids = self.tok(q_suf, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

            # Re-encode ONLY the single mutated block!
            one_ids = [
                self.tok(blocks[idx] + "\n\n", return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            ]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                _, new_one = encode_blocks_fast(
                    self.lm, self.prefix_ids, one_ids, self.global_layers, batch_size=1
                )
            torch.cuda.synchronize()
            swap_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            sess["per_blk"][idx] = new_one[0]

            ans_sp, sp_ttft = self._run_splice_order(
                sess["prefix_cache"], sess["per_blk"], list(range(len(blocks))), q_ids
            )
            ans_full, full_ms, kv_52l_mb = self._run_full_52l(blocks, q_ids)
            return {
                "n_blocks": len(blocks),
                "block_idx": idx,
                "hotswap_encode_ms": swap_ms,
                "splice_ttft_ms": sp_ttft,
                "full_reprefill_ms": full_ms,
                "hotswap_speedup_x": round(full_ms / max(0.1, swap_ms + sp_ttft), 2),
                "kv_52l_mb": kv_52l_mb,
                "ans_splice": ans_sp,
                "ans_full": ans_full,
            }

        return api

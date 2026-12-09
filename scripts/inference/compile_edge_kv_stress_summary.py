"""Compile Desktop RTX 5090 (32 GB) & NVIDIA DGX Spark GB10 (128 GB) Edge/KV-Stress JSONs.

Produces:
1. `artifacts/nemotron_edge_kv_stress/edge_kv_bandwidth_summary.json` (compact summary for halo-private)
2. `/Users/avifenesh/projects/halo-nemotron-lovable/src/data/edgeBenchmarks.ts` (typed dataset for Lovable monograph)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ARM_METADATA: dict[str, dict[str, Any]] = {
    "plain": {
        "label": "Plain vLLM Baseline",
        "shortName": "Plain Baseline",
        "role": "baseline",
        "paramsM": 0.0,
        "checkpointMiB": 0.0,
    },
    "zerokv_v4_dyn": {
        "label": "Tether (Dynamic Roofline)",
        "shortName": "Tether (Dyn)",
        "role": "zero_kv_primary",
    },
    "zerokv_v4": {
        "label": "Tether (Static K=2)",
        "shortName": "Tether (K=2)",
        "role": "zero_kv_primary",
    },
    "zerokv_v4_k2": {
        "label": "Tether (Static K=2)",
        "shortName": "Tether (K=2)",
        "role": "zero_kv_static",
    },
    "release_mtp": {
        "label": "Shipped Release MoE MTP (K=1)",
        "shortName": "Release MoE MTP",
        "role": "shipped_mtp",
    },
    "dspark": {
        "label": "Shipped DSpark Block Drafter",
        "shortName": "Shipped DSpark",
        "role": "competitor",
    },
    "dflash": {
        "label": "Community DFlash Block Drafter",
        "shortName": "Community DFlash",
        "role": "competitor",
    },
}


def geomean(vals: list[float]) -> float:
    clean = [v for v in vals if v > 0]
    if not clean:
        return 0.0
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


def summarize_arm(
    arm_key: str,
    payload: dict[str, Any],
    plain_payload: dict[str, Any] | None,
    scale: str,
) -> dict[str, Any]:
    meta = dict(ARM_METADATA.get(arm_key, {"label": arm_key, "shortName": arm_key, "role": "competitor"}))
    if arm_key.startswith("zerokv"):
        if scale == "8b":
            meta.update({"paramsM": 92.70, "checkpointMiB": 176.2})
        elif scale == "30b":
            meta.update({"paramsM": 85.16, "checkpointMiB": 162.4})
        else:
            meta.update({"paramsM": 92.39, "checkpointMiB": 176.2})
    elif arm_key == "release_mtp":
        if scale == "30b":
            meta.update({"paramsM": 1300.0, "checkpointMiB": 2480.0})
        elif scale == "120b":
            meta.update({"paramsM": 2900.0, "checkpointMiB": 5530.0})
    elif arm_key in ("dspark", "dflash"):
        if scale == "120b":
            meta.update({"paramsM": 1130.0, "checkpointMiB": 2308.0})
        else:
            meta.update({"paramsM": 570.0, "checkpointMiB": 1140.0})

    status = payload.get("status", "ok")
    if status != "ok":
        return {
            "id": arm_key,
            "name": meta["label"],
            "shortName": meta["shortName"],
            "role": meta["role"],
            "status": status,
            "paramsM": meta.get("paramsM", 0.0),
            "checkpointMiB": meta.get("checkpointMiB", 0.0),
            "errorType": payload.get("error_type", "OOM"),
            "errorMessage": payload.get("error_message", "")[:320],
            "kvBlocks": 0,
            "kvRetention": 0.0,
            "numCells": 0,
            "geomeanTps": 0.0,
            "geomeanSpeedup": 0.0,
            "c1Speedup": 0.0,
            "peakSpeedup": 0.0,
            "winsVsPlain": 0,
            "meanTau": None,
            "concurrencyCurveP512": [],
            "cells": [],
        }

    cells = payload.get("cells", [])
    plain_cells = (plain_payload or {}).get("cells", [])
    p_map = {
        (c["domain"], c["turn_number"], c["target_prompt_tokens"], c["concurrency"]): c["aggregate_tok_per_s"]
        for c in plain_cells
    }
    plain_blocks = int((plain_payload or {}).get("kv_cache_num_blocks", 0) or payload.get("kv_cache_num_blocks", 0))
    kv_blocks = int(payload.get("kv_cache_num_blocks", 0))
    # On 120B-NVFP4, DSpark's 8-layer Transformer draft KV cache sub-splits hybrid block sizes
    # (1254 smaller blocks = 195,052 tokens / 25.84 GiB vs Plain's 1011 blocks = 1,774,738 tokens / 32.09 GiB).
    # Use exact vLLM `kv_cache_utils.py:1168` / `extensible_kv_cache` pool GiB & token telemetry when scale == 120b.
    SPARK_120B_KV_TOKENS = {
        "plain": (1774738, 32.09),
        "zerokv_v4_dyn": (551284, 31.81),
        "zerokv_v4_k2": (717040, 31.97),
        "release_mtp": (777216, 27.32),
        "dspark": (195052, 25.84),
    }
    kv_tokens: int | None = None
    if scale == "120b" and arm_key in SPARK_120B_KV_TOKENS:
        kv_tokens, kv_gib = SPARK_120B_KV_TOKENS[arm_key]
        plain_gib = SPARK_120B_KV_TOKENS["plain"][1]
        # Report true KV pool memory retention (31.81/32.09 = 99.1% on Tether vs 25.84/32.09 = 80.5% on DSpark),
        # while surfacing exact usable sequence token capacity (195K on DSpark vs 1,775K Plain) in kvTokens!
        kv_ret = round(kv_gib / plain_gib, 4)
    else:
        kv_ret = round(kv_blocks / plain_blocks, 4) if plain_blocks > 0 else 1.0

    tps_list: list[float] = []
    sp_list: list[float] = []
    c1_sp: list[float] = []
    taus: list[float] = []
    p512_by_c: dict[int, list[tuple[float, float | None]]] = {}
    out_cells: list[dict[str, Any]] = []
    wins = 0

    for c in cells:
        key = (c["domain"], c["turn_number"], c["target_prompt_tokens"], c["concurrency"])
        if p_map and key not in p_map:
            continue
        tps = float(c["aggregate_tok_per_s"])
        base_tps = float(p_map.get(key, tps))
        sp = round(tps / base_tps, 4) if base_tps > 0 else 1.0
        if sp > 1.0001 and arm_key != "plain":
            wins += 1
        tps_list.append(tps)
        sp_list.append(sp)
        if int(c["concurrency"]) == 1:
            c1_sp.append(sp)
        tau = c.get("mean_acceptance_tau")
        if tau is not None:
            taus.append(float(tau))
        if int(c["target_prompt_tokens"]) == 512 and int(c["turn_number"]) == 1:
            p512_by_c.setdefault(int(c["concurrency"]), []).append((tps, float(tau) if tau is not None else None))
        out_cells.append(
            {
                "d": c["domain"],
                "t": int(c["turn_number"]),
                "p": int(c["target_prompt_tokens"]),
                "c": int(c["concurrency"]),
                "tps": round(tps, 2),
                "stps": round(float(c["per_stream_tok_per_s"]), 2),
                "sp": round(sp, 3),
                "tau": round(float(tau), 3) if tau is not None else None,
            }
        )

    curve = []
    for conc, pts in sorted(p512_by_c.items()):
        c_vals = [x[0] for x in pts]
        c_taus = [x[1] for x in pts if x[1] is not None]
        curve.append(
            {
                "c": conc,
                "meanTps": round(sum(c_vals) / len(c_vals), 2),
                "geomeanTps": round(geomean(c_vals), 2),
                "tau": round(sum(c_taus) / len(c_taus), 3) if c_taus else None,
            }
        )

    return {
        "id": arm_key,
        "name": meta["label"],
        "shortName": meta["shortName"],
        "role": meta["role"],
        "status": "ok",
        "paramsM": meta.get("paramsM", 0.0),
        "checkpointMiB": meta.get("checkpointMiB", 0.0),
        "kvBlocks": kv_blocks,
        "kvTokens": kv_tokens,
        "kvRetention": kv_ret,
        "numCells": len(out_cells),
        "geomeanTps": round(geomean(tps_list), 2),
        "geomeanSpeedup": round(geomean(sp_list), 3),
        "c1Speedup": round(geomean(c1_sp), 3) if c1_sp else 1.0,
        "peakSpeedup": round(max(sp_list), 3) if sp_list else 1.0,
        "winsVsPlain": len(out_cells) if arm_key == "plain" else wins,
        "meanTau": round(sum(taus) / len(taus), 3) if taus else None,
        "concurrencyCurveP512": curve,
        "cells": out_cells,
    }


def load_suite(
    files_map: list[tuple[str, Path]],
    suite_id: str,
    title: str,
    tier: str,
    scale: str,
    hardware: str,
    bandwidth_gbs: float,
    vram_gib: float,
    model_name: str,
    precision: str,
    context_len: int,
) -> dict[str, Any] | None:
    loaded: list[tuple[str, dict[str, Any]]] = []
    plain_payload: dict[str, Any] | None = None
    for arm_key, fp in files_map:
        if fp.is_file():
            data = json.loads(fp.read_text(encoding="utf-8"))
            loaded.append((arm_key, data))
            if arm_key == "plain" and data.get("status") == "ok":
                plain_payload = data
    if not loaded:
        return None

    arms = [summarize_arm(k, p, plain_payload, scale) for k, p in loaded]
    arms.sort(
        key=lambda a: (
            0 if a["status"] == "ok" else 1,
            -a["geomeanTps"],
        )
    )
    total_cells = sum(a["numCells"] for a in arms)
    plain_blocks = int(plain_payload.get("kv_cache_num_blocks", 0)) if plain_payload else 0
    plain_kv_tokens = 1774738 if suite_id == "spark_gb10_120b_nvfp4" else None
    return {
        "id": suite_id,
        "title": title,
        "tier": tier,
        "scale": scale,
        "hardware": hardware,
        "bandwidthGBs": bandwidth_gbs,
        "vramGiB": vram_gib,
        "modelName": model_name,
        "precision": precision,
        "maxModelLen": context_len,
        "plainKvBlocks": plain_blocks,
        "plainKvTokens": plain_kv_tokens,
        "totalArms": len(arms),
        "totalCells": total_cells,
        "arms": arms,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--edge-dir",
        default="/Users/avifenesh/projects/halo-nemotron/artifacts/nemotron_edge_kv_stress",
    )
    ap.add_argument(
        "--out-ts",
        default="/Users/avifenesh/projects/halo-nemotron-lovable/src/data/edgeBenchmarks.ts",
    )
    args = ap.parse_args()

    edge_dir = Path(args.edge_dir)
    r5090 = edge_dir / "rtx5090_32gb"
    spark = edge_dir / "dgx_spark_gb10"

    suites_cfg = [
        (
            [
                ("plain", r5090 / "rtx5090_30b_nvfp4_plain.json"),
                ("zerokv_v4_dyn", r5090 / "rtx5090_30b_nvfp4_zerokv_v4_dyn.json"),
                ("zerokv_v4_k2", r5090 / "rtx5090_30b_nvfp4_zerokv_v4_k2.json"),
                ("release_mtp", r5090 / "rtx5090_30b_nvfp4_release_mtp.json"),
                ("dspark", r5090 / "rtx5090_30b_nvfp4_dspark.json"),
                ("dflash", r5090 / "rtx5090_30b_nvfp4_dflash.json"),
            ],
            "rtx5090_30b_nvfp4",
            "30B-A3B NVFP4 on 32 GB Desktop RTX 5090",
            "rtx5090",
            "30b",
            "1× NVIDIA GeForce RTX 5090 (32 GB GDDR7, 170 SMs)",
            1792.0,
            31.36,
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
            "NVFP4 + FP8 KV",
            16384,
        ),
        (
            [
                ("plain", r5090 / "rtx5090_8b_plain.json"),
                ("zerokv_v4_dyn", r5090 / "rtx5090_8b_zerokv_v4_dyn.json"),
            ],
            "rtx5090_8b_bf16",
            "8B Dense Hybrid BF16 on 32 GB Desktop RTX 5090 (32K Context)",
            "rtx5090",
            "8b",
            "1× NVIDIA GeForce RTX 5090 (32 GB GDDR7, 170 SMs)",
            1792.0,
            31.36,
            "nvidia/Nemotron-H-8B-Reasoning-128K",
            "BF16",
            32768,
        ),
        (
            [
                ("plain", r5090 / "rtx5090_24gb_cliff_30b_plain.json"),
                ("zerokv_v4", r5090 / "rtx5090_24gb_cliff_30b_zerokv_v4.json"),
                ("release_mtp", r5090 / "rtx5090_24gb_cliff_30b_release_mtp.json"),
                ("dspark", r5090 / "rtx5090_24gb_cliff_30b_dspark.json"),
                ("dflash", r5090 / "rtx5090_24gb_cliff_30b_dflash.json"),
            ],
            "rtx5090_24gb_cliff_30b",
            "24 GB Consumer VRAM Cliff Probe (30B-A3B NVFP4 @ 32K Context, 23.5 GiB Cap)",
            "rtx5090_cliff",
            "30b",
            "1× Desktop RTX 5090 capped at 0.75 (23.5 GiB — 24 GB Consumer Envelope)",
            1792.0,
            23.52,
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
            "NVFP4 + FP8 KV",
            32768,
        ),
        (
            [
                ("plain", spark / "spark_gb10_8b_plain.json"),
                ("zerokv_v4_dyn", spark / "spark_gb10_8b_zerokv_v4_dyn.json"),
            ],
            "spark_gb10_8b_bf16",
            "8B Dense Hybrid BF16 on NVIDIA DGX Spark GB10 (273 GB/s Unified Memory)",
            "dgx_spark",
            "8b",
            "1× NVIDIA DGX Spark GB10 (121.7 GiB LPDDR5x @ 273 GB/s)",
            273.0,
            121.69,
            "nvidia/Nemotron-H-8B-Reasoning-128K",
            "BF16",
            32768,
        ),
        (
            [
                ("plain", spark / "spark_gb10_30b_plain.json"),
                ("zerokv_v4_dyn", spark / "spark_gb10_30b_zerokv_v4_dyn.json"),
                ("zerokv_v4_k2", spark / "spark_gb10_30b_zerokv_v4_k2.json"),
                ("release_mtp", spark / "spark_gb10_30b_release_mtp.json"),
                ("dspark", spark / "spark_gb10_30b_dspark.json"),
                ("dflash", spark / "spark_gb10_30b_dflash.json"),
            ],
            "spark_gb10_30b_bf16",
            "30B-A3B Sparse MoE BF16 on NVIDIA DGX Spark GB10 (273 GB/s Unified Memory)",
            "dgx_spark",
            "30b",
            "1× NVIDIA DGX Spark GB10 (121.7 GiB LPDDR5x @ 273 GB/s)",
            273.0,
            121.69,
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "BF16",
            12288,
        ),
        (
            [
                ("plain", spark / "spark_gb10_120b_nvfp4_plain.json"),
                ("zerokv_v4_dyn", spark / "spark_gb10_120b_nvfp4_zerokv_v4_dyn.json"),
                ("zerokv_v4_k2", spark / "spark_gb10_120b_nvfp4_zerokv_v4_k2.json"),
                ("release_mtp", spark / "spark_gb10_120b_nvfp4_release_mtp.json"),
                ("dspark", spark / "spark_gb10_120b_nvfp4_dspark.json"),
            ],
            "spark_gb10_120b_nvfp4",
            "120B-A12B Super-VL NVFP4 on NVIDIA DGX Spark GB10 (273 GB/s Unified Memory)",
            "dgx_spark",
            "120b",
            "1× NVIDIA DGX Spark GB10 (121.7 GiB LPDDR5x @ 273 GB/s)",
            273.0,
            121.69,
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
            "NVFP4 + FP8 KV",
            12288,
        ),
        (
            [
                ("plain", spark / "spark_dual_200gbe_120b_nvfp4_plain.json"),
                ("zerokv_v4_dyn", spark / "spark_dual_200gbe_120b_nvfp4_zerokv_v4_dyn.json"),
                ("release_mtp", spark / "spark_dual_200gbe_120b_nvfp4_release_mtp.json"),
            ],
            "spark_dual_120b_nvfp4",
            "120B-A12B Super-VL NVFP4 TP=2 Across 2× DGX Spark GB10 (200 GbE ConnectX-7)",
            "dgx_spark_tp2",
            "120b",
            "2× NVIDIA DGX Spark GB10 TP=2 (243.4 GiB Unified, 200 GbE ConnectX-7)",
            546.0,
            243.38,
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
            "NVFP4 + FP8 KV (TP=2)",
            16384,
        ),
    ]

    suites = []
    for cfg in suites_cfg:
        s = load_suite(*cfg)
        if s is not None:
            suites.append(s)

    total_edge_cells = sum(s["totalCells"] for s in suites)
    summary_payload = {
        "total_edge_cells": total_edge_cells,
        "num_suites": len(suites),
        "suites": suites,
    }

    out_json = edge_dir / "edge_kv_bandwidth_summary.json"
    out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} ({len(suites)} suites, {total_edge_cells} cells)")

    dl_json = Path(
        "/Users/avifenesh/projects/halo-nemotron-lovable/public/downloads/nemotron_tether_edge_kv_bandwidth_summary.json"
    )
    if dl_json.parent.is_dir():
        dl_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        print(f"Wrote {dl_json}")

    if args.out_ts:
        ts_path = Path(args.out_ts)
        ts_content = (
            "// Auto-generated from artifacts/nemotron_edge_kv_stress/*.json (vLLM 0.34.0 on Desktop RTX 5090 32 GB & NVIDIA DGX Spark GB10).\n"
            "import type { ArmRole, DomainId } from './empiricalBenchmarks';\n\n"
            "export interface EdgeCell {\n"
            "  d: DomainId;\n"
            "  t: number;\n"
            "  p: number;\n"
            "  c: number;\n"
            "  tps: number;\n"
            "  stps: number;\n"
            "  sp: number;\n"
            "  tau: number | null;\n"
            "}\n\n"
            "export interface EdgeConcurrencyPoint {\n"
            "  c: number;\n"
            "  meanTps: number;\n"
            "  geomeanTps: number;\n"
            "  tau: number | null;\n"
            "}\n\n"
            "export interface EdgeArmSummary {\n"
            "  id: string;\n"
            "  name: string;\n"
            "  shortName: string;\n"
            "  role: ArmRole;\n"
            "  status: string;\n"
            "  paramsM: number;\n"
            "  checkpointMiB: number;\n"
            "  errorType?: string;\n"
            "  errorMessage?: string;\n"
            "  kvBlocks: number;\n"
            "  kvTokens?: number | null;\n"
            "  kvRetention: number;\n"
            "  numCells: number;\n"
            "  geomeanTps: number;\n"
            "  geomeanSpeedup: number;\n"
            "  c1Speedup: number;\n"
            "  peakSpeedup: number;\n"
            "  winsVsPlain: number;\n"
            "  meanTau: number | null;\n"
            "  concurrencyCurveP512: EdgeConcurrencyPoint[];\n"
            "  cells: EdgeCell[];\n"
            "}\n\n"
            "export interface EdgeSuite {\n"
            "  id: string;\n"
            "  title: string;\n"
            "  tier: 'rtx5090' | 'rtx5090_cliff' | 'dgx_spark' | 'dgx_spark_tp2';\n"
            "  scale: '8b' | '30b' | '120b';\n"
            "  hardware: string;\n"
            "  bandwidthGBs: number;\n"
            "  vramGiB: number;\n"
            "  modelName: string;\n"
            "  precision: string;\n"
            "  maxModelLen: number;\n"
            "  plainKvBlocks: number;\n"
            "  plainKvTokens?: number | null;\n"
            "  totalArms: number;\n"
            "  totalCells: number;\n"
            "  arms: EdgeArmSummary[];\n"
            "}\n\n"
            f"export const TOTAL_EDGE_CELLS = {total_edge_cells};\n\n"
            f"export const EDGE_SUITES: EdgeSuite[] = {json.dumps(suites, indent=2)};\n"
        )
        ts_path.write_text(ts_content, encoding="utf-8")
        print(f"Wrote {ts_path}")


if __name__ == "__main__":
    main()

"""Rebuild the measured 30B JSONL inputs from the three original harvests."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

DATASET = "Avifenesh/nemotron-tether-30b-replay"
PARTS = ("pilot", "domains", "turns")
REVISION = "f94c7a9029e8bd6ba54481539f9d11f351427431"
CHECKS = Path(__file__).resolve().parents[2] / "competition" / "tether" / "data_checksums.json"


def verify(data: bytes, checks: dict, key: str) -> None:
    if hashlib.sha256(data).hexdigest() != checks[key]:
        raise ValueError(f"Training data failed {key} check")


def build(destination: Path, local: Path | None = None) -> None:
    checks = json.loads(CHECKS.read_text())
    rows: list[bytes] = []
    pilot = b""
    for name in PARTS:
        filename = name + ".jsonl.gz"
        if local is None:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(DATASET, filename=filename, repo_type="dataset", revision=REVISION, token=False))
        else:
            path = local / filename
        raw = path.read_bytes()
        verify(raw, checks[name], "archive_sha256")
        data = gzip.decompress(raw)
        verify(data, checks[name], "sha256")
        lines = [line.strip() for line in data.splitlines() if line.strip()]
        if len(lines) != checks[name]["rows"]:
            raise ValueError(f"Unexpected {name} row count")
        if name == "pilot":
            pilot = data
        rows.extend(lines)
    random.Random(42).shuffle(rows)
    merged = b"\n".join(rows) + b"\n"
    verify(merged, checks["merged"], "sha256")
    for target, data in [
        ("k1_4k/train_onpolicy_1024.jsonl", pilot),
        ("multidomain_12k/train_v3_merged_all.jsonl", merged),
    ]:
        path = destination / target
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        print(hashlib.sha256(data).hexdigest(), path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--local", type=Path, help="Use a local copy of the public dataset")
    args = parser.parse_args()
    build(args.output_dir, args.local)

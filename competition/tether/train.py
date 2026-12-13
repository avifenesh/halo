"""Replay the four Halo SFT launches for the submitted 30B draft head."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
STAGES = (
    ("v2", "arm_c_full_dual_state.yaml"),
    ("v3", "champion_v3_dual_state.yaml"),
    ("v4", "v4_arm1_gqa_only.yaml"),
    ("v4", "v4_arm1_gqa_only_2200.yaml"),
)


def sources(work: Path) -> None:
    """Restore the training revisions in scratch space, including in a shallow checkout."""
    for name, meta in json.loads((HERE / "source_checksums.json").read_text()).items():
        target = work / name
        shutil.copytree(ROOT / "halo", target / "halo", ignore=shutil.ignore_patterns("__pycache__"))
        (target / "scripts" / "training").mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/training/sft.py", target / "scripts/training/sft.py")
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / (name + ".patch"))], cwd=target, check=True)
        for relative, digest in meta["sha256"].items():
            if hashlib.sha256((target / relative).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected source for {name} {relative}")
        print(name, meta["commit"], flush=True)


def extract(checkpoint: Path, count: int) -> dict:
    from safetensors import safe_open

    head = {}
    for path in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.startswith("mtp.dual_state."):
                    if key in head:
                        raise ValueError(f"Duplicate head tensor {key}")
                    head[key] = reader.get_tensor(key)
    if len(head) != count:
        raise ValueError(f"Expected {count} head tensors in {checkpoint}, found {len(head)}")
    return head


def convert(v3: dict) -> dict:
    """Keep draft layers 2 to 5, omit their SSM readers and initialize token feedback."""
    import torch

    head = {}
    for key, value in v3.items():
        if not key.startswith("mtp.dual_state.layers."):
            head[key] = value.clone()
            continue
        fields = key.split(".")
        if int(fields[3]) >= 2 and fields[4] != "ssm_reader":
            fields[3] = str(int(fields[3]) - 2)
            head[".".join(fields)] = value.clone()

    generator = torch.Generator(device="cpu").manual_seed(42)
    draft, hidden = 1024, 2688
    residual = 0.02 / math.sqrt(8.0)

    def weights(rows: int, cols: int, std: float):
        w = torch.empty((rows, cols), dtype=torch.float32)
        return w.normal_(mean=0.0, std=std, generator=generator).to(torch.bfloat16)

    prefix = "mtp.dual_state.token_feedback."
    head[prefix + "u_norm.weight"] = torch.ones((draft,), dtype=torch.bfloat16)
    head[prefix + "tok_proj.weight"] = weights(draft, hidden, 0.02)
    head[prefix + "gate_up.weight"] = weights(2 * draft, 3 * draft, 0.02)
    head[prefix + "state_proj.weight"] = weights(draft, draft, residual)
    head[prefix + "out_proj.weight"] = weights(hidden, draft, residual)
    head[prefix + "gate"] = torch.full((hidden,), 0.05, dtype=torch.bfloat16)
    if len(head) != 61 or sum(v.numel() for v in head.values()) != 85_157_376:
        raise ValueError("The converted head has an unexpected size")
    return head


def seed_v4(checkpoint: Path, model: Path, work: Path) -> None:
    from safetensors.torch import save_file

    target = work / "checkpoints_v4/seed_gqa_only"
    target.mkdir(parents=True)
    shutil.copyfile(model / "config.json", target / "config.json")
    save_file(convert(extract(checkpoint, 109)), str(target / "model.safetensors"))


def config(filename: str, work: Path, model: Path) -> dict:
    cfg = yaml.safe_load((HERE / filename).read_text())
    if Path(cfg["model_name_or_path"]).name != REVISION:
        raise ValueError("Unexpected target model revision")
    cfg["model_name_or_path"] = str(model)
    for key in ("mtp_head_source", "output_dir"):
        if key in cfg:
            cfg[key] = str(work / Path(cfg[key]).relative_to("/work"))
    cfg["dataset"] = [str(work / Path(path).relative_to("/work")) for path in cfg["dataset"]]
    (work / filename).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-data", type=Path, help="Use a local copy of the three .jsonl.gz files")
    parser.add_argument("--prepare-only", action="store_true", help="Check inputs, source and configs on CPU")
    args = parser.parse_args()
    base = Path(os.environ.get("TETHER_WORK_DIR", tempfile.gettempdir())).resolve()
    if base == ROOT or ROOT in base.parents:
        raise ValueError("Choose a TETHER_WORK_DIR outside the checkout")
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=base, prefix="tether-30b-"))
    print("Training workspace", work, flush=True)
    sources(work)
    data = [sys.executable, str(ROOT / "scripts/data/prepare_tether_30b.py"), str(work / "data")]
    if args.local_data:
        data += ["--local", str(args.local_data.resolve())]
    subprocess.run(data, check=True)
    if args.prepare_only:
        model = work / REVISION
    else:
        from huggingface_hub import snapshot_download

        model = Path(snapshot_download(MODEL, revision=REVISION, token=False))

    for version, filename in STAGES:
        cfg = config(filename, work, model)
        if not Path(cfg["dataset"][0]).is_file():
            raise FileNotFoundError(cfg["dataset"][0])
        command = ["torchrun", "--nproc_per_node=4", "scripts/training/sft.py", str(work / filename)]
        print(*command, flush=True)
        if args.prepare_only:
            continue
        if "mtp_head_source" in cfg and not Path(cfg["mtp_head_source"]).is_dir():
            raise FileNotFoundError(cfg["mtp_head_source"])
        source = work / version
        env = dict(os.environ, PYTHONPATH=str(source), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        subprocess.run(command, cwd=source, env=env, check=True)
        checkpoint = Path(cfg["output_dir"]) / f"checkpoint-{cfg['max_steps']}"
        if version == "v3":
            seed_v4(checkpoint, model, work)
        if filename == STAGES[-1][1]:
            from safetensors.torch import save_file

            result = work / "model.safetensors"
            save_file(extract(checkpoint, 61), str(result))
            print("Trained draft head", result, flush=True)


if __name__ == "__main__":
    main()

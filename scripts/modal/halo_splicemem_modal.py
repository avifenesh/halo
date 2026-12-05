#!/usr/bin/env python3
"""
Modal B200 Cloud Runner for #3 SpliceMem (Native Halo 1.3.0 FSDP2 + Dense Dev Sweeps + External Evals).

Uses Halo's official `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` image on Modal B200s (SM100, 180 GB/GPU, NVLink),
overlays our modified `halo/`, `scripts/`, `competition/`, and `tests/` cleanly onto `/work`, and persists
HF caches, checkpoints, and eval JSONs on Modal Volume v2 (`halo-splicemem`).

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal/halo_splicemem_modal.py --action prefetch
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal/halo_splicemem_modal.py --action train-v10
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal/halo_splicemem_modal.py --action sweep-v10
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/modal/halo_splicemem_modal.py --action shell --cmd "..."
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import modal

_HERE = pathlib.Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else pathlib.Path("/work")

app = modal.App("halo-splicemem-b200")

# Official Halo 1.3.0 Blackwell image + local SpliceMem checkout overlay onto /work
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/work:/work/scripts/eval",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_IN_CONTAINER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
if modal.is_local():
    image = (
        image
        .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/work/halo")
        .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/work/scripts")
        .add_local_dir(str(REPO_ROOT / "competition"), remote_path="/work/competition")
        .add_local_dir(str(REPO_ROOT / "tests"), remote_path="/work/tests")
        .add_local_dir(str(REPO_ROOT / "agent-docs"), remote_path="/work/agent-docs")
    )

volume = modal.Volume.from_name("halo-splicemem", create_if_missing=True, version=2)
HF_SECRET = modal.Secret.from_name("huggingface-secret")
BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DFLASH_MODEL = "meta-models/Muse-Glimmer-30B-assistant"


@app.function(
    image=image,
    cpu=8.0,
    memory=16384,
    volumes={"/mnt/halo": volume},
    secrets=[HF_SECRET],
    timeout=3600,
)
def prefetch_models_and_external_evals() -> str:
    """Cheap CPU-only prefetch of pinned Muse-Glimmer-30B, DFlash assistant, and external LongBench v1/v2."""
    import time
    import urllib.request
    import zipfile
    from huggingface_hub import hf_hub_download, snapshot_download

    t0 = time.perf_counter()
    for sub in ("hf", "hf/datasets", "tmp", "runs", "models", "evals", "external_evals"):
        (pathlib.Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    print(f"[prefetch] Downloading {BASE_MODEL} @ {BASE_REV}...", flush=True)
    snap = snapshot_download(BASE_MODEL, revision=BASE_REV)
    print(f"[prefetch] Base ready at {snap} ({time.perf_counter()-t0:.1f}s)", flush=True)
    volume.commit()

    print(f"[prefetch] Downloading {DFLASH_MODEL}...", flush=True)
    try:
        dsnap = snapshot_download(DFLASH_MODEL)
        print(f"[prefetch] DFlash ready at {dsnap} ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"[prefetch] DFlash optional skip: {e}", flush=True)

    ext_dir = pathlib.Path("/mnt/halo/external_evals")
    lb1_zip = ext_dir / "longbench_data.zip"
    if not (ext_dir / "data" / "2wikimqa.jsonl").exists():
        print("[prefetch] Downloading THUDM/LongBench data.zip...", flush=True)
        zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(ext_dir)
    if not (ext_dir / "longbench_v2.json").exists():
        print("[prefetch] Downloading THUDM/LongBench-v2 data.json...", flush=True)
        v2p = hf_hub_download("THUDM/LongBench-v2", "data.json", repo_type="dataset")
        pathlib.Path(v2p).rename(ext_dir / "longbench_v2.json") if False else None
        import shutil
        shutil.copy2(v2p, ext_dir / "longbench_v2.json")

    volume.commit()
    msg = f"PREFETCH_COMPLETE in {time.perf_counter()-t0:.1f}s | snap={snap}"
    print(msg, flush=True)
    return msg


@app.function(
    image=image,
    gpu="B200:4",
    volumes={"/mnt/halo": volume},
    secrets=[HF_SECRET],
    timeout=4 * 3600,
)
def train_v10_wonder_b200() -> int:
    """Run 5/5 CUDA check + Native Halo 1.3.0 FSDP2 SpliceMem-v10-Wonder (350 steps, save_steps=50) on B200:4."""
    import shutil
    import yaml

    os.chdir("/work")
    for sub in ("hf", "hf/datasets", "tmp", "runs", "models", "evals"):
        (pathlib.Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify 5/5 SpliceMem Blackwell CUDA regression tests with HALO_SPLICEMEM unset
    clean_env = os.environ.copy()
    for k in ("HALO_SPLICEMEM", "HALO_SPLICEMEM_CONCISE_OPD_SCALE", "HALO_SPLICEMEM_PERM_AUG", "HALO_SPLICEMEM_ADAPTER_REF_KL"):
        clean_env.pop(k, None)
    clean_env["CUDA_VISIBLE_DEVICES"] = "0"
    print("=== [Modal B200:4 1/2] CUDA Regression Check (tests/test_splicemem_halo.py) ===", flush=True)
    subprocess.run([sys.executable, "-m", "unittest", "tests/test_splicemem_halo.py", "-v"], env=clean_env, check=True)

    # 2. Rewrite Modal paths cleanly from canonical competition/configs/splicemem_v10_wonder_fsdp2.yaml
    cfg_src = pathlib.Path("/work/competition/configs/splicemem_v10_wonder_fsdp2.yaml")
    cfg = yaml.safe_load(cfg_src.read_text(encoding="utf-8"))
    cfg["dataset"] = "/mnt/halo/data/train_v10_wonder_halo.jsonl"
    cfg["output_dir"] = "/mnt/halo/runs/splicemem_v10_wonder_fsdp2"
    cfg_modal = pathlib.Path("/mnt/halo/tmp/splicemem_v10_wonder_modal.yaml")
    cfg_modal.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    out_dir = pathlib.Path(cfg["output_dir"])
    if out_dir.exists():
        shutil.rmtree(out_dir)

    train_env = os.environ.copy()
    train_env.update(
        {
            "PYTHONPATH": "/work",
            "HF_HUB_OFFLINE": "1",
            "HALO_SPLICEMEM": "1",
            "HALO_SPLICEMEM_CONCISE_OPD_SCALE": "1.0",
            "HALO_SPLICEMEM_PERM_AUG": "1",
            "HALO_SPLICEMEM_ADAPTER_REF_KL": "1",
        }
    )

    print("=== [Modal B200:4 2/2] Native Halo 1.3.0 FSDP2 SpliceMem-v10-Wonder (350 steps, lr=1.2e-5, ref_kl=0.30, save_steps=50) ===", flush=True)
    proc = subprocess.run(
        ["torchrun", "--nproc_per_node=4", "scripts/training/distillation/self_distill.py", str(cfg_modal)],
        env=train_env,
        check=False,
    )
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed with exit code {proc.returncode}")
    print("=== MODAL B200:4 v10-WONDER TRAINING COMPLETE & COMMITTED TO VOLUME ===", flush=True)
    return 0


@app.function(
    image=image,
    gpu="B200:4",
    volumes={"/mnt/halo": volume},
    secrets=[HF_SECRET],
    timeout=4 * 3600,
)
def run_b200_shell(cmd: str) -> int:
    """Execute any 4x B200 eval/sweep/merge/DFlash bash script with volume commit on exit."""
    os.chdir("/work")
    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", cmd], check=False)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"B200 shell command exited with code {proc.returncode}")
    return 0


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[HF_SECRET],
    timeout=2 * 3600,
)
def run_b200_single_shell(cmd: str) -> int:
    """Execute any 1x B200 task (clean-room judge verify, merge, systems bench) with volume commit."""
    os.chdir("/work")
    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", cmd], check=False)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"B200 single shell command exited with code {proc.returncode}")
    return 0


@app.function(
    image=image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": volume},
    secrets=[HF_SECRET],
    timeout=3600,
)
def run_cpu_shell(cmd: str) -> int:
    """Execute any cheap CPU-only sync/transfer/audit command on Modal Volume (0 GPU cost)."""
    os.chdir("/work")
    proc = subprocess.run(["bash", "-euo", "pipefail", "-c", cmd], check=False)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"CPU shell command exited with code {proc.returncode}")
    return 0


@app.function(
    image=image,
    gpu="B200:4",
    volumes={"/mnt/halo": volume},
    secrets=[HF_SECRET],
    timeout=4 * 3600,
)
def train_v11_hidden_align_b200(
    init_adapter: str = "/mnt/halo/runs/splicemem_v10_wonder_fsdp2/checkpoint-350",
    config_rel: str = "competition/configs/splicemem_v11_hidden_align_fsdp2.yaml",
    out_dir_str: str = "/mnt/halo/runs/splicemem_v11_hidden_align_fsdp2",
) -> int:
    """Run 6/6 CUDA + env tests + Stage-2 Native Halo FSDP2 HiddenAlign training on B200:4."""
    import shutil

    os.chdir("/work")
    for sub in ("hf", "hf/datasets", "tmp", "runs", "models", "evals"):
        (pathlib.Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify full SpliceMem unit + Blackwell CUDA regression tests with HALO_SPLICEMEM unset
    clean_env = os.environ.copy()
    for k in (
        "HALO_SPLICEMEM",
        "HALO_SPLICEMEM_CONCISE_OPD_SCALE",
        "HALO_SPLICEMEM_PERM_AUG",
        "HALO_SPLICEMEM_ADAPTER_REF_KL",
        "HALO_SPLICEMEM_HIDDEN_ALIGN_COEF",
        "HALO_SPLICEMEM_HIDDEN_ALIGN_LAYERS",
        "HALO_SPLICEMEM_INIT_ADAPTER",
    ):
        clean_env.pop(k, None)
    clean_env["CUDA_VISIBLE_DEVICES"] = "0"
    print("=== [Modal B200:4 1/2] Full Halo Env-Var Catalogue + SpliceMem CUDA Check ===", flush=True)
    subprocess.run([sys.executable, "-m", "unittest", "tests/test_splicemem_halo.py", "-v"], env=clean_env, check=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/cpu/conventions/test_env_var_catalogue.py"], env=clean_env, check=True)

    out_dir = pathlib.Path(out_dir_str)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    train_env = os.environ.copy()
    train_env.update(
        {
            "PYTHONPATH": "/work",
            "HF_HUB_OFFLINE": "1",
            "HALO_SPLICEMEM": "1",
            "HALO_SPLICEMEM_CONCISE_OPD_SCALE": "1.0",
            "HALO_SPLICEMEM_PERM_AUG": "1",
            "HALO_SPLICEMEM_ADAPTER_REF_KL": "1",
            "HALO_SPLICEMEM_HIDDEN_ALIGN_COEF": "1.0",
            "HALO_SPLICEMEM_HIDDEN_ALIGN_LAYERS": "15,27,39",
            "HALO_SPLICEMEM_INIT_ADAPTER": init_adapter,
        }
    )

    print(
        f"=== [Modal B200:4 2/2] Native Halo 1.3.0 FSDP2 HiddenAlign ({config_rel}, "
        f"init={init_adapter}, hidden_align=1.0 @ L15,27,39,51) ===",
        flush=True,
    )
    proc = subprocess.run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "scripts/training/distillation/self_distill.py",
            f"/work/{config_rel}",
        ],
        env=train_env,
        check=False,
    )
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed with exit code {proc.returncode}")
    print(f"=== MODAL B200:4 TRAINING COMPLETE & COMMITTED -> {out_dir_str} ===", flush=True)
    return 0


@app.local_entrypoint()
def main(action: str = "prefetch", cmd: str = "", init_adapter: str = "/mnt/halo/runs/splicemem_v10_wonder_fsdp2/checkpoint-350") -> None:
    if action == "prefetch":
        print(prefetch_models_and_external_evals.remote())
    elif action == "train-v10":
        train_v10_wonder_b200.remote()
    elif action == "train-v11":
        train_v11_hidden_align_b200.remote(init_adapter)
    elif action == "train-v12":
        train_v11_hidden_align_b200.remote(
            init_adapter,
            "competition/configs/splicemem_v12_gold_fsdp2.yaml",
            "/mnt/halo/runs/splicemem_v12_gold_fsdp2",
        )
    elif action == "shell4":
        if not cmd:
            raise ValueError("--cmd required for action=shell4")
        run_b200_shell.remote(cmd)
    elif action == "shell1":
        if not cmd:
            raise ValueError("--cmd required for action=shell1")
        run_b200_single_shell.remote(cmd)
    elif action == "cpu":
        if not cmd:
            raise ValueError("--cmd required for action=cpu")
        run_cpu_shell.remote(cmd)
    else:
        raise ValueError(f"Unknown action: {action}")

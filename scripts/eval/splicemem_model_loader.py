#!/usr/bin/env python3
"""Tokenless loader for base, merged BF16, or PEFT LoRA Muse-Glimmer-30B checkpoints."""

from __future__ import annotations

import json
import pathlib
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

DEFAULT_BASE_MODEL = "meta-models/Muse-Glimmer-30B"
DEFAULT_BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"


def _detect_adapter_config(
    model_path: str,
    revision: str | None,
    local_files_only: bool,
) -> dict[str, Any] | None:
    local_dir = pathlib.Path(model_path)
    if local_dir.exists():
        cfg_file = local_dir / "adapter_config.json"
        if cfg_file.is_file():
            return json.loads(cfg_file.read_text(encoding="utf-8"))
        return None

    if model_path == DEFAULT_BASE_MODEL:
        return None

    try:
        cfg_path = hf_hub_download(
            repo_id=model_path,
            filename="adapter_config.json",
            revision=revision,
            token=False,
            local_files_only=local_files_only,
        )
    except EntryNotFoundError:
        return None
    return json.loads(pathlib.Path(cfg_path).read_text(encoding="utf-8"))


def load_glimmer_model_and_tokenizer(
    model_path: str,
    *,
    revision: str | None = None,
    lora_path: str | None = None,
    lora_revision: str | None = None,
    local_files_only: bool = False,
    device_map: str = "cuda:0",
):
    """Load Muse-Glimmer-30B (base, merged BF16, or PEFT LoRA merged in BF16 on GPU)."""
    rev = revision if revision else None
    lora_rev = lora_revision if lora_revision else None
    token_arg: bool | None = None if local_files_only else False

    adapter_cfg = None
    if not lora_path:
        adapter_cfg = _detect_adapter_config(model_path, rev, local_files_only)

    if adapter_cfg is not None:
        base_path = str(adapter_cfg.get("base_model_name_or_path") or DEFAULT_BASE_MODEL)
        base_rev = str(adapter_cfg.get("revision") or DEFAULT_BASE_REVISION)
        adapter_path = model_path
        adapter_rev = rev
    else:
        base_path = model_path
        base_rev = rev if not pathlib.Path(base_path).exists() else None
        adapter_path = lora_path or ""
        adapter_rev = lora_rev if adapter_path and not pathlib.Path(adapter_path).exists() else None

    base_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if token_arg is not None:
        base_kwargs["token"] = token_arg
    if base_rev:
        base_kwargs["revision"] = base_rev

    tok = AutoTokenizer.from_pretrained(base_path, **base_kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        base_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device_map,
        **base_kwargs,
    )

    if adapter_path:
        peft_kwargs: dict[str, Any] = {"local_files_only": local_files_only}
        if token_arg is not None:
            peft_kwargs["token"] = token_arg
        if adapter_rev:
            peft_kwargs["revision"] = adapter_rev
        model = PeftModel.from_pretrained(model, adapter_path, **peft_kwargs)
        model = model.merge_and_unload()

    model.eval()
    return tok, model

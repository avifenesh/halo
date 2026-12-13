"""Write the 16 held-out Tether prompts from the pinned UltraChat test split."""

import hashlib
import json
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
SHA256 = "45f1a2d5eb919ab39a4410a943649de8f9dac828f31443d386af0b3fd4b28a24"


def select_prompts(rows: list[dict]) -> bytes:
    seen = set()
    lines = []
    for row in rows:
        text = next(
            (m["content"].strip() for m in row["messages"] if m["role"] == "user" and m["content"]),
            "",
        )
        key = " ".join(text.lower().split())
        if 48 <= len(text) <= 3000 and key not in seen:
            seen.add(key)
            lines.append(json.dumps({"prompt": text}, ensure_ascii=False))
        if len(lines) == 16:
            break
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("The ordered UltraChat prompts differ from the measured evaluation")
    return payload


def main() -> None:
    path = hf_hub_download(
        "HuggingFaceH4/ultrachat_200k",
        repo_type="dataset",
        revision=REVISION,
        filename="data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet",
        token=False,
    )
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=512, columns=["messages"]))
    sys.stdout.buffer.write(select_prompts(batch.to_pylist()))


if __name__ == "__main__":
    main()

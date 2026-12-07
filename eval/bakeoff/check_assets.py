#!/usr/bin/env python3
"""Check that all four bake-off artifacts and runtime binaries exist."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

CHECKS = [
    ("qwen-model", Path("/Volumes/KIOXIA 1TB/hf_q35/Qwen3.5-2B-Q4_K_M.gguf"), 1_000_000_000, False),
    ("qwen-server", Path("/opt/homebrew/bin/llama-server"), 1_000, True),
    ("ms-model", Path("/Volumes/KIOXIA 1TB/bakeoff/models/qwen-ms/MS4.3/Qwen3.5-2B-MS4.3.gguf"), 1_200_000_000, False),
    ("ms-llama-server", Path("/Volumes/KIOXIA 1TB/bakeoff/ms-llama.cpp/build/bin/llama-server"), 1_000, True),
    ("dhir-model", Path("/Volumes/KIOXIA 1TB/bakeoff/models/dhir/Dhir-2B-Q4_K_M.gguf"), 1_200_000_000, False),
    ("dhir-llama-server", Path("/Volumes/KIOXIA 1TB/bakeoff/dhir-llama.cpp/build/bin/llama-server"), 1_000, True),
    ("gemma-model", Path("/Volumes/KIOXIA 1TB/bakeoff/models/gemma/gemma-4-E2B-it.litertlm"), 2_000_000_000, False),
    ("litert-lm", Path("/Volumes/KIOXIA 1TB/bakeoff_venv/bin/litert-lm"), 100, True),
]

EXPECTED_HASHES = {
    "qwen-model": "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
    "ms-model": "6aff27f68f3305f21eb49866e5dba649fa4d651bde648af6dbaba975e89bae3f",
    "dhir-model": "c3c36fe99e06fc768eac5a441359785188d6be621f5beb7b5b12a0b55a57dfeb",
    "gemma-model": "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    failures = []
    for name, path, minimum, executable in CHECKS:
        if not path.exists():
            failures.append(f"{name}: missing {path}")
            continue
        if path.stat().st_size < minimum:
            failures.append(f"{name}: too small {path.stat().st_size} < {minimum}")
            continue
        if executable and not path.stat().st_mode & 0o111:
            failures.append(f"{name}: not executable {path}")
            continue
        expected = EXPECTED_HASHES.get(name)
        if expected and sha256(path) != expected:
            failures.append(f"{name}: sha256 mismatch")
            continue
        print(f"OK {name}: {path} ({path.stat().st_size} bytes)")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

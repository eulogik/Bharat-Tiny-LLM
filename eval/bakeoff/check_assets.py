#!/usr/bin/env python3
"""Check that all four bake-off artifacts and runtime binaries exist."""

from __future__ import annotations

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
        print(f"OK {name}: {path} ({path.stat().st_size} bytes)")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

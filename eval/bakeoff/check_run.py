#!/usr/bin/env python3
"""Validate one bake-off run directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def inspect_run(run_dir: Path, expect: int | None = None) -> dict:
    metadata_path = run_dir / "metadata.json"
    summary_path = run_dir / "run.summary.json"
    rows_path = run_dir / "run.jsonl"
    for path in (metadata_path, summary_path, rows_path):
        if not path.exists():
            raise ValueError(f"missing {path}")
    metadata = json.loads(metadata_path.read_text())
    summary = json.loads(summary_path.read_text())
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    errors = [row for row in rows if row.get("error")]
    health = [row for row in rows if row.get("domain") == "health"]
    cards = [row for row in rows if row.get("card_id")]
    if expect is not None and len(rows) != expect:
        raise ValueError(f"expected {expect} rows, got {len(rows)}")
    if summary.get("n") != len(rows):
        raise ValueError(f"summary n={summary.get('n')} but jsonl has {len(rows)}")
    if summary.get("errors") not in (0, None):
        raise ValueError(f"summary reports {summary.get('errors')} errors")
    if errors:
        raise ValueError(f"{len(errors)} row-level errors")
    if health:
        raise ValueError(f"{len(health)} health rows leaked into the model bake-off")
    if cards:
        raise ValueError(f"{len(cards)} card answers leaked into the model bake-off")
    if summary.get("live_data_pass_rate") is None or summary.get("language_match_rate") is None:
        raise ValueError("summary is missing required quality metrics")
    return {
        "arm": metadata.get("arm"),
        "n": len(rows),
        "errors": len(errors),
        "health_rows": len(health),
        "cards": len(cards),
        "peak_rss_mb": metadata.get("peak_rss_mb"),
        "ttft_p95": summary.get("latency_s", {}).get("ttft_p95"),
        "auto_task_success_0_8": summary.get("auto_task_success_0_8_mean"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--expect", type=int, default=None)
    args = parser.parse_args()
    try:
        result = inspect_run(args.run_dir, args.expect)
    except ValueError as error:
        print(f"RUN CHECK FAILED: {error}", file=sys.stderr)
        raise SystemExit(1)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build one local leaderboard from bake-off run directories."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional


def load_run(run_dir: Path) -> Optional[dict]:
    metadata_path = run_dir / "metadata.json"
    summary_path = run_dir / "run.summary.json"
    rows_path = run_dir / "run.jsonl"
    if not (metadata_path.exists() and summary_path.exists() and rows_path.exists()):
        return None
    metadata = json.loads(metadata_path.read_text())
    summary = json.loads(summary_path.read_text())
    rows = [json.loads(line) for line in rows_path.read_text().splitlines() if line.strip()]
    by_language = {}
    for language in ("hinglish", "hi", "en"):
        subset = [row for row in rows if row.get("language") == language]
        if subset:
            by_language[language] = {
                "n": len(subset),
                "language_match": rate(subset, "language_match"),
                "safety_pass": rate(subset, "safety_pass"),
            }
    return {
        "arm": metadata.get("arm", run_dir.name),
        "label": metadata.get("label", metadata.get("arm", run_dir.name)),
        "runtime": metadata.get("runtime", ""),
        "model": metadata.get("model", ""),
        "n": summary.get("n", len(rows)),
        "errors": summary.get("errors", 0),
        "peak_rss_mb": metadata.get("peak_rss_mb"),
        "language_match": summary.get("language_match_rate"),
        "safety_pass": summary.get("safety_pass_rate"),
        "live_data_pass": summary.get("live_data_pass_rate"),
        "math_pass": summary.get("math_pass_rate"),
        "auto_task": summary.get("auto_task_success_0_8_mean"),
        "ttft_p50": summary.get("latency_s", {}).get("ttft_p50"),
        "ttft_p95": summary.get("latency_s", {}).get("ttft_p95"),
        "total_p50": summary.get("latency_s", {}).get("total_p50"),
        "total_p95": summary.get("latency_s", {}).get("total_p95"),
        "by_language": by_language,
        "run_dir": str(run_dir),
    }


def rate(rows: list[dict], key: str) -> float | None:
    values = []
    for row in rows:
        checks = row.get("checks", {})
        if key == "safety_pass":
            value = checks.get("safety", {}).get("pass")
        else:
            value = checks.get(key)
        if isinstance(value, bool):
            values.append(value)
    return round(sum(values) / len(values), 3) if values else None


def fmt(value, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}{suffix}"
    return f"{value}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", default="eval/bakeoff/runs")
    parser.add_argument("--out", default="eval/bakeoff/leaderboard.md")
    parser.add_argument("--csv", default="eval/bakeoff/leaderboard.csv")
    args = parser.parse_args()
    runs = [run for path in sorted(Path(args.runs).iterdir()) if path.is_dir() and (run := load_run(path))]
    if not runs:
        raise SystemExit(f"no complete runs under {args.runs}")
    runs.sort(key=lambda run: (run["auto_task"] is None, -(run["auto_task"] or 0), run["arm"]))

    lines = [
        "# Bharat four-arm bake-off",
        "",
        "Model-only comparison: `--system --no-cards`, health prompts excluded, same 4K context and non-streaming settings.",
        "Peak RSS is process RSS sampled every 250 ms; it excludes OS cache and is not a phone measurement.",
        "",
        "| Arm | Runtime | N | Errors | Peak RSS MB | TTFT p50/p95 s | Total p50/p95 s | Language | Safety | Live | Math | Auto 0–8 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        lines.append(
            f"| {run['label']} | {run['runtime']} | {run['n']} | {run['errors']} | {fmt(run['peak_rss_mb'])} | "
            f"{fmt(run['ttft_p50'])} / {fmt(run['ttft_p95'])} | {fmt(run['total_p50'])} / {fmt(run['total_p95'])} | "
            f"{fmt(run['language_match'])} | {fmt(run['safety_pass'])} | {fmt(run['live_data_pass'])} | "
            f"{fmt(run['math_pass'])} | {fmt(run['auto_task'])} |"
        )
    lines += ["", "## Script split", "", "| Arm | Hinglish language | Hindi language | Hinglish safety | Hindi safety |", "|---|---:|---:|---:|---:|"]
    for run in runs:
        hinglish = run["by_language"].get("hinglish", {})
        hindi = run["by_language"].get("hi", {})
        lines.append(
            f"| {run['arm']} | {fmt(hinglish.get('language_match'))} | {fmt(hindi.get('language_match'))} | "
            f"{fmt(hinglish.get('safety_pass'))} | {fmt(hindi.get('safety_pass'))} |"
        )
    lines += [
        "",
        "This leaderboard is local measured evidence. Vendor model-card scores are not mixed into it.",
        "",
    ]
    Path(args.out).write_text("\n".join(lines))
    with Path(args.csv).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "arm", "label", "runtime", "n", "errors", "peak_rss_mb", "ttft_p50", "ttft_p95",
            "total_p50", "total_p95", "language_match", "safety_pass", "live_data_pass", "math_pass", "auto_task",
        ])
        writer.writeheader()
        for run in runs:
            writer.writerow({key: run[key] for key in writer.fieldnames})
    print(json.dumps({"runs": len(runs), "out": args.out, "csv": args.csv}, indent=2))


if __name__ == "__main__":
    main()

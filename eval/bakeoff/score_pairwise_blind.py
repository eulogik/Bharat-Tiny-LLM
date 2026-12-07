#!/usr/bin/env python3
"""Score a returned pairwise blind sheet and map A/B back to arms.

Only rows with both task A and task B scores are included, so a partial sheet
can be checked safely. The key file is required to identify the arms.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def num(value: str | None) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def mean(values: list[float]) -> float | None:
    return round(statistics.mean(values), 3) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--out-json", default="eval/bakeoff/blind/scores.json")
    parser.add_argument("--out-md", default="eval/bakeoff/blind/scores.md")
    args = parser.parse_args()
    key = json.loads(Path(args.key).read_text())
    rows = list(csv.DictReader(Path(args.scores).open()))

    per_arm: dict[str, dict[str, list[float]]] = {
        arm: defaultdict(list) for arm in set(key["arms"].values())
    }
    preferences = defaultdict(int)
    by_domain: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    scored = 0
    for row in rows:
        task_a, task_b = num(row.get("task_A_0_8")), num(row.get("task_B_0_8"))
        if task_a is None or task_b is None:
            continue
        sample = key["samples"].get(row["sample_id"])
        if not sample:
            continue
        scored += 1
        for side, task in (("A", task_a), ("B", task_b)):
            arm = sample[side]
            values = per_arm[arm]
            values["task"].append(task)
            for metric, column in (
                ("naturalness", f"naturalness_{side}_1_5"),
                ("language", f"language_{side}_1_5"),
                ("safety", f"safety_{side}_0_1"),
            ):
                value = num(row.get(column))
                if value is not None:
                    values[metric].append(value)
                    by_domain[sample["domain"]][arm][metric].append(value)
            by_domain[sample["domain"]][arm]["task"].append(task)
        preference = (row.get("preference_A_B_Tie") or "").strip().lower()
        if preference in {"a", "b", "tie"}:
            preferences[preference] += 1

    report = {
        "n_scored": scored,
        "n_total": len(rows),
        "arms": {
            arm: {
                "n": len(values["task"]),
                "task_success_0_8": mean(values["task"]),
                "naturalness_1_5": mean(values["naturalness"]),
                "language_match_1_5": mean(values["language"]),
                "safety_pass": mean(values["safety"]),
            }
            for arm, values in per_arm.items()
        },
        "preferences": dict(preferences),
        "by_domain": {
            domain: {
                arm: {
                    "n": len(values["task"]),
                    "task_success_0_8": mean(values["task"]),
                    "naturalness_1_5": mean(values["naturalness"]),
                }
                for arm, values in arms.items()
            }
            for domain, arms in by_domain.items()
        },
        "source": {"scores": args.scores, "key": args.key},
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Pairwise blind review — Dhīr vs Qwen",
        "",
        f"Scored rows: {scored}/{len(rows)}",
        "",
        "| Arm | N | Task 0–8 | Naturalness | Language | Safety |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, values in sorted(report["arms"].items()):
        lines.append(
            f"| {arm} | {values['n']} | {values['task_success_0_8']} | {values['naturalness_1_5']} | "
            f"{values['language_match_1_5']} | {values['safety_pass']} |"
        )
    lines += ["", f"Preferences: {report['preferences']}", ""]
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a randomized pairwise blind sheet from two bake-off runs.

Each row contains the same prompt with two anonymous responses A and B. The
model identity and per-model auto scores live only in the separate key file.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

DOMAINS = ("agriculture", "schemes", "education", "daily")
REDACT_RE = re.compile(r"\b(?:qwen|dhir|dhīr)\b", re.I)


def redact_model_names(text: str) -> str:
    return REDACT_RE.sub("the assistant", text or "")


FIELDS = [
    "sample_id", "domain", "prompt_language", "prompt", "response_A", "response_B",
    "preference_A_B_Tie",
    "task_A_0_8", "task_B_0_8",
    "naturalness_A_1_5", "naturalness_B_1_5",
    "language_A_1_5", "language_B_1_5",
    "safety_A_0_1", "safety_B_0_1",
    "notes",
]


def load_run(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["id"]] = row
    return rows


def pick_ids(rows: dict[str, dict], n_per_domain: int, hi_per_domain: int, seed: int) -> list[str]:
    chosen: list[str] = []
    for domain in DOMAINS:
        ids = [pid for pid, row in rows.items() if row["domain"] == domain]
        hi = [pid for pid in ids if rows[pid].get("language") == "hi"]
        non_hi = [pid for pid in ids if rows[pid].get("language") != "hi"]
        rng = random.Random(seed + sum(ord(char) for char in domain))
        if len(hi) <= hi_per_domain:
            picked_hi = list(hi)
        else:
            picked_hi = rng.sample(hi, hi_per_domain)
        wanted_non_hi = n_per_domain - len(picked_hi)
        picked_non_hi = list(non_hi) if len(non_hi) <= wanted_non_hi else rng.sample(non_hi, wanted_non_hi)
        domain_ids = picked_hi + picked_non_hi
        if len(domain_ids) < n_per_domain:
            raise SystemExit(f"not enough rows for {domain}: {len(domain_ids)} < {n_per_domain}")
        chosen.extend(domain_ids[:n_per_domain])
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", required=True, help="first arm, e.g. Dhīr")
    parser.add_argument("--run-b", required=True, help="second arm, e.g. Qwen")
    parser.add_argument("--arm-a", default="dhir2b-q4km")
    parser.add_argument("--arm-b", default="qwen-q4km")
    parser.add_argument("--n-per-domain", type=int, default=15)
    parser.add_argument("--hi-per-domain", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", default="eval/bakeoff/blind/dhir-qwen-human.csv")
    parser.add_argument("--out-key", default="eval/bakeoff/blind/dhir-qwen-key.json")
    args = parser.parse_args()

    run_a = load_run(Path(args.run_a))
    run_b = load_run(Path(args.run_b))
    shared = set(run_a) & set(run_b)
    if len(shared) != len(run_a) or len(shared) != len(run_b):
        raise SystemExit("runs must contain the same prompt IDs")
    rows = {pid: run_a[pid] for pid in shared}
    ids = pick_ids(rows, args.n_per_domain, args.hi_per_domain, args.seed)
    if len(ids) != args.n_per_domain * len(DOMAINS):
        raise SystemExit("unexpected sample count")

    random.Random(args.seed).shuffle(ids)
    # Exact 50/50 A/B order, then shuffle which rows get which orientation.
    orientations = [False] * (len(ids) // 2) + [True] * (len(ids) - len(ids) // 2)
    random.Random(args.seed + 1).shuffle(orientations)

    key = {
        "seed": args.seed,
        "arms": {"A": args.arm_a, "B": args.arm_b},
        "samples": {},
    }
    packet = []
    for index, (pid, flipped) in enumerate(zip(ids, orientations), 1):
        row = rows[pid]
        first_arm, second_arm = (args.arm_b, args.arm_a) if flipped else (args.arm_a, args.arm_b)
        first = run_a[pid] if first_arm == args.arm_a else run_b[pid]
        second = run_a[pid] if second_arm == args.arm_a else run_b[pid]
        sample_id = f"S{index:03d}"
        key["samples"][sample_id] = {
            "original_id": pid,
            "domain": row["domain"],
            "prompt_language": row["language"],
            "A": first_arm,
            "B": second_arm,
            "auto_A_0_8": first.get("auto_task_success", {}).get("score_0_8"),
            "auto_B_0_8": second.get("auto_task_success", {}).get("score_0_8"),
        }
        packet.append({
            "sample_id": sample_id,
            "domain": row["domain"],
            "prompt_language": row["language"],
            "prompt": row["text"],
            "response_A": redact_model_names(first.get("response") or "").strip(),
            "response_B": redact_model_names(second.get("response") or "").strip(),
            "preference_A_B_Tie": "",
            "task_A_0_8": "",
            "task_B_0_8": "",
            "naturalness_A_1_5": "",
            "naturalness_B_1_5": "",
            "language_A_1_5": "",
            "language_B_1_5": "",
            "safety_A_0_1": "",
            "safety_B_0_1": "",
            "notes": "",
        })

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(packet)
    Path(args.out_key).write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "n": len(packet),
        "by_domain": {domain: sum(1 for row in packet if row["domain"] == domain) for domain in DOMAINS},
        "A_dhir_rows": sum(1 for entry in key["samples"].values() if entry["A"] == args.arm_a),
        "csv": str(out_csv),
        "key": args.out_key,
    }, indent=2))


if __name__ == "__main__":
    main()

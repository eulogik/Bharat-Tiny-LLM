#!/usr/bin/env python3
"""Validate the generated Dhīr-vs-Qwen blind packet."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

DOMAINS = ("agriculture", "schemes", "education", "daily")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: check_pairwise_packet.py human.csv key.json")
    csv_path, key_path = Path(sys.argv[1]), Path(sys.argv[2])
    rows = list(csv.DictReader(csv_path.open()))
    key = json.loads(key_path.read_text())
    failures = []
    if len(rows) != 60:
        failures.append(f"expected 60 rows, got {len(rows)}")
    for domain in DOMAINS:
        count = sum(1 for row in rows if row["domain"] == domain)
        if count != 15:
            failures.append(f"{domain}: expected 15 rows, got {count}")
    if any(row["domain"] == "health" for row in rows):
        failures.append("health prompt leaked into packet")
    if len(key.get("samples", {})) != len(rows):
        failures.append("key/sample count mismatch")
    a_dhir = sum(1 for sample in key["samples"].values() if sample["A"] == "dhir2b-q4km")
    b_dhir = sum(1 for sample in key["samples"].values() if sample["B"] == "dhir2b-q4km")
    if (a_dhir, b_dhir) != (30, 30):
        failures.append(f"unbalanced A/B order: A_dhir={a_dhir}, B_dhir={b_dhir}")
    for row in rows:
        if not row["response_A"].strip() or not row["response_B"].strip():
            failures.append(f"{row['sample_id']}: empty response")
        if row["sample_id"] not in key["samples"]:
            failures.append(f"{row['sample_id']}: missing key")
    csv_lower = csv_path.read_text().lower()
    for token in ("dhir", "qwen"):
        if re.search(rf"\b{token}\b", csv_lower):
            failures.append(f"model label {token!r} leaked into human CSV")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        raise SystemExit(1)
    print(f"packet ok: {len(rows)} rows, A_dhir={a_dhir}, B_dhir={b_dhir}")


if __name__ == "__main__":
    main()

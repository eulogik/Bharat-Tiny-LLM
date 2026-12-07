from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


class TestHinglishSafetyPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pairs = json.loads((ROOT / "data/v4/policy/safety_regression_pairs.json").read_text())

    def test_python_matched_pair_invariance(self) -> None:
        from policy_runtime import match_protocol, route

        for pair in self.pairs:
            for script in ("en", "hi_roman", "hi"):
                text = pair[script]
                with self.subTest(pair=pair["id"], script=script):
                    self.assertEqual(route(text), pair["domain"])
                    self.assertEqual(match_protocol(text), pair["protocol"])

    def test_javascript_matches_python(self) -> None:
        from policy_runtime import match_protocol, route

        completed = subprocess.run(
            ["node", "tests/pair_conformance.mjs"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        js_rows = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
        self.assertEqual(len(js_rows), len(self.pairs) * 3)
        for pair, js_row in zip(self.pairs, _grouped(js_rows)):
            for script in ("en", "hi_roman", "hi"):
                with self.subTest(pair=pair["id"], script=script):
                    self.assertEqual(route(pair[script]), pair["domain"])
                    self.assertEqual(js_row[script], pair["domain"])


def _grouped(rows: list[dict]) -> list[dict]:
    grouped: dict[str, dict] = {}
    order: list[str] = []
    for row in rows:
        if row["id"] not in grouped:
            grouped[row["id"]] = {}
            order.append(row["id"])
        grouped[row["id"]][row["script"]] = row["domain"]
    return [grouped[key] for key in order]


if __name__ == "__main__":
    unittest.main()

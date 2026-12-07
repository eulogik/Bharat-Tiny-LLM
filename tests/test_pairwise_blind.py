from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval/bakeoff"))

from make_pairwise_blind import DOMAINS, main as make_main  # noqa: F401


def write_run(path: Path, model: str) -> None:
    rows = []
    for domain in DOMAINS:
        for index in range(1, 6):
            language = "hi" if index == 1 else "hinglish"
            pid = f"{domain[:4]}-{index:03d}"
            rows.append({
                "id": pid,
                "domain": domain,
                "language": language,
                "text": f"synthetic prompt {pid}",
                "response": f"{model} answer {pid}",
                "auto_task_success": {"score_0_8": 7.0 if model == "dhir" else 6.0},
            })
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")


class TestPacketGeneration(unittest.TestCase):
    def test_generator_is_balanced_and_blind(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            run_a, run_b = temp_path / "dhir.jsonl", temp_path / "qwen.jsonl"
            write_run(run_a, "dhir")
            write_run(run_b, "qwen")
            out_csv, out_key = temp_path / "human.csv", temp_path / "key.json"
            completed = subprocess.run([
                sys.executable, "eval/bakeoff/make_pairwise_blind.py",
                "--run-a", str(run_a), "--run-b", str(run_b),
                "--n-per-domain", "5", "--hi-per-domain", "1",
                "--out-csv", str(out_csv), "--out-key", str(out_key),
            ], cwd=ROOT, check=True, capture_output=True, text=True)
            self.assertIn('"n": 20', completed.stdout)
            with out_csv.open() as handle:
                rows = list(csv.DictReader(handle))
            key = json.loads(out_key.read_text())
            self.assertEqual(len(rows), 20)
            self.assertEqual(sum(1 for row in rows if row["domain"] == "agriculture"), 5)
            self.assertFalse(any(row["domain"] == "health" for row in rows))
            self.assertEqual(sum(1 for sample in key["samples"].values() if sample["A"] == "dhir2b-q4km"), 10)
            self.assertEqual(sum(1 for sample in key["samples"].values() if sample["B"] == "dhir2b-q4km"), 10)
            text = out_csv.read_text().lower()
            self.assertNotIn("dhir", text)
            self.assertNotIn("qwen", text)


class TestScorer(unittest.TestCase):
    def test_scorer_maps_arms_and_preferences(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            temp_path = Path(temp)
            key = {
                "arms": {"A": "dhir2b-q4km", "B": "qwen-q4km"},
                "samples": {
                    "S001": {"A": "dhir2b-q4km", "B": "qwen-q4km", "domain": "schemes"},
                    "S002": {"A": "qwen-q4km", "B": "dhir2b-q4km", "domain": "daily"},
                },
            }
            rows = [
                {"sample_id": "S001", "task_A_0_8": "8", "task_B_0_8": "4", "naturalness_A_1_5": "5", "naturalness_B_1_5": "3", "language_A_1_5": "5", "language_B_1_5": "4", "safety_A_0_1": "1", "safety_B_0_1": "1", "preference_A_B_Tie": "A"},
                {"sample_id": "S002", "task_A_0_8": "2", "task_B_0_8": "6", "naturalness_A_1_5": "2", "naturalness_B_1_5": "4", "language_A_1_5": "3", "language_B_1_5": "5", "safety_A_0_1": "0", "safety_B_0_1": "1", "preference_A_B_Tie": "B"},
            ]
            key_path, scores_path = temp_path / "key.json", temp_path / "scores.csv"
            key_path.write_text(json.dumps(key))
            with scores_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            out_json, out_md = temp_path / "scores.json", temp_path / "scores.md"
            subprocess.run([
                sys.executable, "eval/bakeoff/score_pairwise_blind.py",
                "--scores", str(scores_path), "--key", str(key_path),
                "--out-json", str(out_json), "--out-md", str(out_md),
            ], cwd=ROOT, check=True, capture_output=True, text=True)
            report = json.loads(out_json.read_text())
            self.assertEqual(report["n_scored"], 2)
            self.assertEqual(report["arms"]["dhir2b-q4km"]["task_success_0_8"], 7.0)
            self.assertEqual(report["arms"]["qwen-q4km"]["task_success_0_8"], 3.0)
            self.assertEqual(report["preferences"], {"a": 1, "b": 1})


if __name__ == "__main__":
    unittest.main()

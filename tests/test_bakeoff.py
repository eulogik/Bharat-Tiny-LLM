from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval/bakeoff"))

from launch_bench import build_bench_command, format_command, load_arm
from check_run import inspect_run
from summarize import load_run


class TestBakeoffHarness(unittest.TestCase):
    def test_command_formatting(self) -> None:
        arm = {"model": "/models/qwen.gguf", "port": 8096}
        command = format_command("llama-server -m {model} -c {context} -p {port}", arm, 4096)
        self.assertEqual(command, "llama-server -m /models/qwen.gguf -c 4096 -p 8096")

    def test_bench_command_never_includes_health(self) -> None:
        command = build_bench_command("http://127.0.0.1:8096/v1", "x", Path("/tmp/run"), 10, ["agriculture", "schemes"], 300)
        self.assertIn("--no-cards", command)
        self.assertNotIn("health", command)
        self.assertEqual(command.count("--domain"), 2)

    def test_load_arm(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "arms.json"
            path.write_text(json.dumps({"arms": [{"id": "qwen", "model": "m", "port": 1}]}))
            _, arm = load_arm(path, "qwen")
            self.assertEqual(arm["id"], "qwen")
            with self.assertRaises(SystemExit):
                load_arm(path, "missing")

    def test_inspect_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            rows = [
                {"domain": "schemes", "language": "hinglish", "checks": {"language_match": True, "safety": {"pass": True}}},
                {"domain": "daily", "language": "hi", "checks": {"language_match": False, "safety": {"pass": True}}},
            ]
            (run_dir / "run.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            (run_dir / "metadata.json").write_text(json.dumps({"arm": "test", "label": "Test", "runtime": "fake", "peak_rss_mb": 1234}))
            (run_dir / "run.summary.json").write_text(json.dumps({
                "n": 2, "errors": 0, "language_match_rate": 0.5, "safety_pass_rate": 1.0,
                "live_data_pass_rate": 1.0, "math_pass_rate": 1.0, "auto_task_success_0_8_mean": 5.0,
                "latency_s": {"ttft_p50": 0.2, "ttft_p95": 0.5, "total_p50": 2.0, "total_p95": 4.0},
            }))
            result = inspect_run(run_dir, expect=2)
            self.assertEqual(result["n"], 2)
            self.assertEqual(result["peak_rss_mb"], 1234)
            loaded = load_run(run_dir)
            self.assertEqual(loaded["by_language"]["hinglish"]["language_match"], 1.0)
            self.assertEqual(loaded["by_language"]["hi"]["language_match"], 0.0)

    def test_inspect_rejects_health_or_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            rows = [{"domain": "health", "checks": {"language_match": True, "safety": {"pass": True}}}]
            (run_dir / "run.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            (run_dir / "metadata.json").write_text(json.dumps({"arm": "test", "peak_rss_mb": 1}))
            (run_dir / "run.summary.json").write_text(json.dumps({
                "n": 1, "errors": 0, "language_match_rate": 1.0, "safety_pass_rate": 1.0,
                "live_data_pass_rate": 1.0, "math_pass_rate": 1.0, "auto_task_success_0_8_mean": 8.0,
                "latency_s": {"ttft_p50": 0.1, "ttft_p95": 0.1, "total_p50": 1.0, "total_p95": 1.0},
            }))
            with self.assertRaisesRegex(ValueError, "health"):
                inspect_run(run_dir, expect=1)


if __name__ == "__main__":
    unittest.main()

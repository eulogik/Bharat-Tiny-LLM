#!/usr/bin/env python3
"""Launch one local arm, sample its peak RSS, and run the non-health task set.

The server must expose an OpenAI-compatible /v1/models and /v1/chat/completions
interface. Health prompts are excluded by design: they are answered by the
fixed policy pack, not by any bake-off model.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "eval/bharatbench_voice/run_bench.py"
DEFAULT_CONFIG = ROOT / "eval/bakeoff/arms.json"
EXAMPLE_CONFIG = ROOT / "eval/bakeoff/arms.example.json"
DEFAULT_DOMAINS = ["agriculture", "schemes", "education", "daily"]


def load_arm(config_path: Path, arm_id: str) -> tuple[dict, dict]:
    config = json.loads(config_path.read_text())
    for arm in config.get("arms", []):
        if arm["id"] == arm_id:
            return config, arm
    raise SystemExit(f"unknown arm {arm_id!r}; choose from {[a['id'] for a in config.get('arms', [])]}")


def format_command(template: str, arm: dict, context: int) -> str:
    return template.format(
        model=shlex.quote(str(arm["model"])),
        context=context,
        port=arm["port"],
    )


class RssSampler(threading.Thread):
    def __init__(self, pid: int, interval: float = 0.25):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.stop_event = threading.Event()
        self.peak_kb = 0

    def run(self) -> None:
        while not self.stop_event.is_set():
            try:
                output = subprocess.check_output(
                    ["ps", "-o", "rss=", "-p", str(self.pid)],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if output:
                    self.peak_kb = max(self.peak_kb, int(output.split()[0]))
            except (subprocess.CalledProcessError, ValueError):
                pass
            self.stop_event.wait(self.interval)

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=2)


def wait_ready(base_url: str, process: subprocess.Popen, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    models_url = base_url.rstrip("/") + "/models"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"engine exited early with code {process.returncode}")
        try:
            response = requests.get(models_url, timeout=2)
            if response.ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"engine did not become ready at {models_url} within {timeout}s")


def terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def build_bench_command(base_url: str, model_id: str, out: Path, per_domain: int, domains: list[str], max_tokens: int, resume: bool = False) -> list[str]:
    command = [
        sys.executable,
        str(BENCH),
        "--base-url", base_url,
        "--model", model_id,
        "--out", str(out / "run.jsonl"),
        "--system",
        "--no-cards",
        "--per-domain", str(per_domain),
        "--max-tokens", str(max_tokens),
        "--timeout", "180",
    ]
    if resume:
        command.append("--resume")
    for domain in domains:
        command += ["--domain", domain]
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else EXAMPLE_CONFIG))
    parser.add_argument("--out", default=None)
    parser.add_argument("--per-domain", type=int, default=None)
    parser.add_argument("--domains", action="append", default=None)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--ready-timeout", type=int, default=300)
    parser.add_argument("--resume", action="store_true", help="resume an existing run.jsonl")
    args = parser.parse_args()

    config, arm = load_arm(Path(args.config), args.arm)
    context = int(config.get("context", 4096))
    per_domain = args.per_domain if args.per_domain is not None else int(config.get("per_domain", 10))
    domains = args.domains if args.domains else list(config.get("domains", DEFAULT_DOMAINS))
    if "health" in domains:
        raise SystemExit("health prompts are fixed-policy only and cannot be part of the model bake-off")
    out = Path(args.out) if args.out else ROOT / "eval/bakeoff/runs" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    base_url = arm.get("base_url") or f"http://127.0.0.1:{arm['port']}/v1"
    command = format_command(arm["command"], arm, context)
    metadata = {
        "arm": arm["id"],
        "label": arm.get("label", arm["id"]),
        "runtime": arm.get("runtime", ""),
        "license": arm.get("license", ""),
        "model": arm.get("model", ""),
        "model_id": arm.get("model_id", arm["id"]),
        "base_url": base_url,
        "command": command,
        "context": context,
        "per_domain": per_domain,
        "domains": domains,
        "max_tokens": args.max_tokens,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    engine_log = out / "engine.log"
    bench_log = out / "bench.log"
    with engine_log.open("w") as engine_handle:
        process = subprocess.Popen(
            shlex.split(command),
            cwd=ROOT,
            stdout=engine_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        sampler = RssSampler(process.pid)
        sampler.start()
        bench_exit = 1
        bench_started = time.monotonic()
        try:
            wait_ready(base_url, process, args.ready_timeout)
            bench_command = build_bench_command(base_url, metadata["model_id"], out, per_domain, domains, args.max_tokens, args.resume)
            with bench_log.open("w") as bench_handle:
                bench_exit = subprocess.call(bench_command, cwd=ROOT, stdout=bench_handle, stderr=subprocess.STDOUT)
        finally:
            bench_seconds = round(time.monotonic() - bench_started, 3)
            sampler.stop()
            terminate(process)
            metadata.update({
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "bench_exit": bench_exit,
                "bench_seconds": bench_seconds,
                "engine_exit": process.poll(),
                "peak_rss_mb": round(sampler.peak_kb / 1024, 1) if sampler.peak_kb else None,
                "engine_log": str(engine_log),
                "bench_log": str(bench_log),
                "summary": str(out / "run.summary.json"),
            })
            (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    if bench_exit != 0:
        print(f"bench failed for {arm['id']}; see {bench_log}", file=sys.stderr)
        raise SystemExit(bench_exit)
    summary_path = out / "run.summary.json"
    if not summary_path.exists():
        raise SystemExit(f"missing summary: {summary_path}")
    summary = json.loads(summary_path.read_text())
    print(json.dumps({
        "arm": arm["id"],
        "n": summary.get("n"),
        "errors": summary.get("errors"),
        "peak_rss_mb": metadata["peak_rss_mb"],
        "ttft_p95": summary.get("latency_s", {}).get("ttft_p95"),
        "auto_task_success_0_8": summary.get("auto_task_success_0_8_mean"),
        "out": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()

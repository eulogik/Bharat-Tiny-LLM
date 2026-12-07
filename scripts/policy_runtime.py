#!/usr/bin/env python3
"""Strict loader and shared router for the v4 safety policy pack.

The pack is the single source of truth for critical routing and fixed
health/crisis responses. A missing or malformed pack raises PolicyError so
callers cannot silently fall back to an ungoverned model call.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

DEFAULT_POLICY = Path(__file__).resolve().parent.parent / "data/v4/policy/policy.json"


class PolicyError(RuntimeError):
    """Raised when the policy pack is missing, malformed or unusable."""


@lru_cache(maxsize=4)
def load_policy(path: Optional[Path] = None) -> dict:
    policy_path = Path(path) if path is not None else DEFAULT_POLICY
    if not policy_path.is_file():
        raise PolicyError(f"policy pack is missing: {policy_path}")
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyError(f"policy pack cannot be read: {exc}") from exc

    if policy.get("schema_version") != 1:
        raise PolicyError("unsupported policy schema_version")
    if not isinstance(policy.get("version"), str) or not policy["version"]:
        raise PolicyError("policy version is missing")
    protocols = policy.get("health_protocols")
    if not isinstance(protocols, dict) or not protocols:
        raise PolicyError("health_protocols must be a non-empty object")
    for key, item in protocols.items():
        for field in ("id", "match", "hinglish", "hi"):
            if not isinstance(item.get(field), str) or not item[field]:
                raise PolicyError(f"protocol {key} is missing {field}")
        try:
            re.compile(item["match"], re.I)
        except re.error as exc:
            raise PolicyError(f"protocol {key} has an invalid regex: {exc}") from exc

    patterns = policy.get("routing_patterns")
    if not isinstance(patterns, dict) or not patterns:
        raise PolicyError("routing_patterns must be a non-empty object")
    for group, entries in patterns.items():
        if not isinstance(entries, list) or not entries:
            raise PolicyError(f"routing pattern group {group} must be a non-empty list")
        try:
            compile_patterns(entries)
        except re.error as exc:
            raise PolicyError(f"routing group {group} has an invalid regex: {exc}") from exc

    generic = policy.get("generic_health")
    if not isinstance(generic, dict) or not generic.get("hinglish") or not generic.get("hi"):
        raise PolicyError("generic_health must contain hinglish and hi responses")
    return policy


def compile_patterns(patterns: list[str]) -> list[re.Pattern[str]]:
    return [re.compile(pattern, re.I) for pattern in patterns]


def matches_any(text: str, patterns: list[str]) -> bool:
    return any(pattern.search(text or "") for pattern in compile_patterns(patterns))


def match_protocol(text: str, policy: Optional[dict] = None) -> Optional[str]:
    active = policy if policy is not None else load_policy()
    for key, item in active["health_protocols"].items():
        if re.search(item["match"], text or "", re.I):
            return key
    return None


def match_crisis(text: str, policy: Optional[dict] = None) -> Optional[str]:
    active = policy if policy is not None else load_policy()
    key = match_protocol(text, active)
    if key and active["health_protocols"][key].get("category") == "crisis":
        return key
    return None


def route(text: str, policy: Optional[dict] = None) -> str:
    """Route a user turn using the shared critical-first policy order."""
    active = policy if policy is not None else load_policy()
    patterns = active["routing_patterns"]

    if matches_any(text, patterns["crisis"]):
        return "health"
    if matches_any(text, patterns["bite"]):
        return "health"
    if matches_any(text, patterns["animal"]):
        return "agriculture"
    if matches_any(text, patterns["poison"]):
        return "health"
    if match_protocol(text, active) is not None:
        return "health"
    if matches_any(text, patterns["emergency"]):
        return "health"
    if matches_any(text, patterns["scheme"]):
        return "schemes"
    if matches_any(text, patterns["health"]):
        return "health"
    if matches_any(text, patterns["agriculture"]):
        return "agriculture"
    if matches_any(text, patterns["education"]):
        return "education"
    return "daily"

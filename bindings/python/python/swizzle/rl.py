"""Deterministic RL / GRPO rollout client for Swizzle Runtime (`swizzle-rt`).

Zero external dependencies (Python stdlib only). Plugs directly into `verl`,
Hugging Face `TRL` (`GRPOTrainer`), and `OpenRLHF` rollout loops while
preserving bit-for-bit determinism (`N=1 == N=16`) and cryptographic receipts.
"""

from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass
class Trajectory:
    group_index: int
    seed: int
    text: str
    finish_reason: str
    prompt_ids: List[int]
    output_ids: List[int]
    logprobs: Optional[List[float]]
    trajectory_blake3: str
    timings: Dict[str, Any] = field(default_factory=dict)
    receipt_hash: Optional[str] = None
    receipt: Optional[Dict[str, Any]] = None


@dataclass
class PromptGroup:
    prompt_index: int
    prompt_tokens: int
    trajectories: List[Trajectory]


@dataclass
class RolloutBatch:
    model: str
    backend: str
    base_seed: int
    group_size: int
    groups: List[PromptGroup]
    summary: Dict[str, Any]


def compute_grpo_advantages(
    rewards: Sequence[float],
    group_size: int,
    eps: float = 1e-8,
) -> List[float]:
    """Compute group-normalized GRPO advantages: `(r_i - mean(r_G)) / (std(r_G) + eps)`.

    Groups with zero variance yield `0.0` advantages (never `NaN`).
    """
    if group_size <= 0:
        raise ValueError("group_size must be >= 1")
    if len(rewards) % group_size != 0:
        raise ValueError(
            f"len(rewards) ({len(rewards)}) must be a multiple of group_size ({group_size})"
        )
    advantages: List[float] = []
    for start in range(0, len(rewards), group_size):
        grp = [float(r) for r in rewards[start : start + group_size]]
        mean = sum(grp) / len(grp)
        var = sum((r - mean) ** 2 for r in grp) / len(grp)
        std = math.sqrt(var)
        if std == 0.0:
            advantages.extend([0.0] * len(grp))
        else:
            denom = std + eps
            advantages.extend([(r - mean) / denom for r in grp])
    return advantages


def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    """Parse Prometheus text exposition format into `{metric_name: float_value}`."""
    metrics: Dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            try:
                metrics[parts[0]] = float(parts[1])
            except ValueError:
                continue
    return metrics


class SwizzleRLClient:
    """HTTP client for `swizzle-rt serve` RL rollout, receipt verification, and metrics."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        api_key: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, json_body: bool = True) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers=self._headers(json_body=True),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def rollout(
        self,
        prompts: Optional[Sequence[str]] = None,
        *,
        prompt_ids: Optional[Sequence[Sequence[int]]] = None,
        group_size: int = 4,
        max_tokens: Optional[int] = 256,
        temperature: Optional[float] = 0.7,
        top_p: Optional[float] = 0.95,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        seed: int = 0,
        stop: Optional[Sequence[str]] = None,
        return_logprobs: bool = True,
        top_logprobs: int = 0,
        receipt: bool = False,
    ) -> RolloutBatch:
        """Execute a deterministic GRPO / RL rollout batch via `POST /v1/rl/rollout`."""
        payload: Dict[str, Any] = {
            "group_size": group_size,
            "seed": seed,
            "return_logprobs": return_logprobs,
            "top_logprobs": top_logprobs,
            "receipt": receipt,
        }
        if prompts is not None:
            payload["prompts"] = list(prompts)
        if prompt_ids is not None:
            payload["prompt_ids"] = [list(ids) for ids in prompt_ids]
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if min_p is not None:
            payload["min_p"] = min_p
        if stop:
            payload["stop"] = list(stop)

        raw = self._post_json("/v1/rl/rollout", payload)
        groups = [
            PromptGroup(
                prompt_index=g["prompt_index"],
                prompt_tokens=g["prompt_tokens"],
                trajectories=[
                    Trajectory(
                        group_index=t["group_index"],
                        seed=t["seed"],
                        text=t["text"],
                        finish_reason=t["finish_reason"],
                        prompt_ids=t["prompt_ids"],
                        output_ids=t["output_ids"],
                        logprobs=t.get("logprobs"),
                        trajectory_blake3=t["trajectory_blake3"],
                        timings=t.get("timings", {}),
                        receipt_hash=t.get("receipt_hash"),
                        receipt=t.get("receipt"),
                    )
                    for t in g["trajectories"]
                ],
            )
            for g in raw["groups"]
        ]
        return RolloutBatch(
            model=raw["model"],
            backend=raw["backend"],
            base_seed=raw["base_seed"],
            group_size=raw["group_size"],
            groups=groups,
            summary=raw["summary"],
        )

    def verify_receipt(
        self,
        receipt: Dict[str, Any],
        *,
        rerun: bool = False,
    ) -> Dict[str, Any]:
        """Verify a cryptographic receipt via `POST /v1/receipts/verify`."""
        return self._post_json(
            "/v1/receipts/verify",
            {"receipt": receipt, "rerun": rerun},
        )

    def scrape_metrics(self) -> Dict[str, float]:
        """Fetch and parse `/metrics` Prometheus counters and gauges."""
        req = urllib.request.Request(
            f"{self.base_url}/metrics",
            headers=self._headers(json_body=False),
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return parse_prometheus_metrics(resp.read().decode("utf-8"))


class GRPORolloutWorker:
    """Drop-in rollout worker for `verl`, Hugging Face `TRL`, and `OpenRLHF`."""

    def __init__(
        self,
        client: SwizzleRLClient,
        group_size: int = 4,
        max_tokens: int = 256,
        temperature: float = 0.7,
        receipt: bool = False,
    ) -> None:
        self.client = client
        self.group_size = group_size
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.receipt = receipt

    def step(
        self,
        prompts: Sequence[str],
        reward_fn: Callable[[str, Trajectory], float],
        *,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Run one GRPO rollout + verifiable reward + advantage normalization step."""
        batch = self.client.rollout(
            prompts=prompts,
            group_size=self.group_size,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            seed=seed,
            return_logprobs=True,
            receipt=self.receipt,
        )
        flat_trajectories: List[Trajectory] = []
        rewards: List[float] = []
        for group in batch.groups:
            prompt_text = prompts[group.prompt_index]
            for traj in group.trajectories:
                flat_trajectories.append(traj)
                rewards.append(float(reward_fn(prompt_text, traj)))

        advantages = compute_grpo_advantages(rewards, batch.group_size)
        return {
            "batch": batch,
            "trajectories": flat_trajectories,
            "rewards": rewards,
            "advantages": advantages,
        }

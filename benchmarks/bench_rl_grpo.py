#!/usr/bin/env python3
"""Live end-to-end GRPO RL rollout, Convoy parallelism & bit-exact determinism benchmark.

Compares 1-slot vs N-slot Convoy GRPO rollouts on a real GGUF model served by
`swizzle-rt serve`, verifying:
  1. Rollout throughput (tok/s) & Convoy parallel scaling
  2. Warm Start prefix cache hit ratio across GRPO sibling trajectories
  3. Zero train-inference drift: 0 token diffs & 0.000000 max |delta logprob|
     between 1-slot sequential and N-slot parallel Convoy execution
  4. Live `/v1/receipts/verify` with `rerun=True` (`bit_exact: True`)
  5. Live Prometheus `/metrics` telemetry
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bindings" / "python" / "python"))

from swizzle.rl import GRPORolloutWorker, SwizzleRLClient  # noqa: E402

DEFAULT_PROMPTS = [
    "Solve step by step: What is 27 * 14?",
    "Write a concise Python function to check if a number is prime.",
    "Explain why GPU shared-memory bank conflicts slow down matrix multiplication in 3 sentences.",
    "Translate 'Good morning, how are you?' into Hindi and explain the grammar briefly.",
]


def wait_for_health(base_url: str, proc: subprocess.Popen, timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Server exited early ({proc.returncode}): {err}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(0.25)
    raise RuntimeError(f"Server at {base_url} did not become healthy: {last_err}")


def run_mode(
    binary: str,
    model: str,
    port: int,
    parallel: int,
    group_size: int,
    max_tokens: int,
    seed: int,
    device: str | None,
) -> dict:
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        binary,
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--parallel",
        str(parallel),
        "--ctx-size",
        "1024",
    ]
    if device:
        cmd.extend(["--device", device])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health = wait_for_health(base_url, proc)
        client = SwizzleRLClient(base_url=base_url, timeout=300.0)
        worker = GRPORolloutWorker(
            client,
            group_size=group_size,
            max_tokens=max_tokens,
            temperature=0.7,
            receipt=True,
        )

        def simple_reward(_prompt: str, traj) -> float:
            return min(1.0, len(traj.output_ids) / max(1, max_tokens))

        out = worker.step(DEFAULT_PROMPTS, reward_fn=simple_reward, seed=seed)
        batch = out["batch"]

        # Verify cryptographic receipt with full server-side bit-exact rerun on first trajectory
        first_traj = out["trajectories"][0]
        verify_res = client.verify_receipt(first_traj.receipt, rerun=True)
        metrics = client.scrape_metrics()

        return {
            "health": health,
            "parallel": parallel,
            "summary": batch.summary,
            "trajectories": [
                {
                    "group_index": t.group_index,
                    "seed": t.seed,
                    "output_ids": t.output_ids,
                    "logprobs": t.logprobs,
                    "trajectory_blake3": t.trajectory_blake3,
                    "receipt_hash": t.receipt_hash,
                }
                for t in out["trajectories"]
            ],
            "verify_rerun": verify_res,
            "metrics": {
                k: v
                for k, v in metrics.items()
                if k.startswith("swizzle:rl_") or k.startswith("swizzle:receipts_")
            },
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def compare_determinism(seq_trajs: list[dict], par_trajs: list[dict]) -> dict:
    assert len(seq_trajs) == len(par_trajs)
    token_mismatches = 0
    hash_mismatches = 0
    max_logprob_abs_diff = 0.0
    total_tokens_compared = 0

    for a, b in zip(seq_trajs, par_trajs):
        if a["trajectory_blake3"] != b["trajectory_blake3"]:
            hash_mismatches += 1
        if a["output_ids"] != b["output_ids"]:
            token_mismatches += 1
        lpa = a["logprobs"] or []
        lpb = b["logprobs"] or []
        for x, y in zip(lpa, lpb):
            total_tokens_compared += 1
            diff = abs(float(x) - float(y))
            if diff > max_logprob_abs_diff:
                max_logprob_abs_diff = diff

    return {
        "trajectories_compared": len(seq_trajs),
        "total_tokens_compared": total_tokens_compared,
        "token_mismatches": token_mismatches,
        "trajectory_hash_mismatches": hash_mismatches,
        "max_logprob_abs_diff": max_logprob_abs_diff,
        "bit_exact_across_batch_sizes": (
            token_mismatches == 0
            and hash_mismatches == 0
            and max_logprob_abs_diff == 0.0
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    seq = run_mode(
        args.binary,
        args.model,
        port=18081,
        parallel=1,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        seed=args.seed,
        device=args.device,
    )
    par = run_mode(
        args.binary,
        args.model,
        port=18082,
        parallel=args.parallel,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        seed=args.seed,
        device=args.device,
    )
    det = compare_determinism(seq["trajectories"], par["trajectories"])

    seq_tps = seq["summary"]["rollout_tokens_per_sec"]
    par_tps = par["summary"]["rollout_tokens_per_sec"]
    speedup = par_tps / seq_tps if seq_tps > 0 else 0.0

    report = {
        "model": os.path.basename(args.model),
        "backend": par["health"]["backend"],
        "group_size": args.group_size,
        "max_tokens": args.max_tokens,
        "sequential_1slot": {
            "summary": seq["summary"],
            "verify_rerun": seq["verify_rerun"],
            "metrics": seq["metrics"],
        },
        "parallel_convoy": {
            "parallel_slots": args.parallel,
            "summary": par["summary"],
            "verify_rerun": par["verify_rerun"],
            "metrics": par["metrics"],
        },
        "convoy_speedup": speedup,
        "determinism_1slot_vs_parallel": det,
    }
    print(json.dumps(report, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

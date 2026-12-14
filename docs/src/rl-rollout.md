# Deterministic RL / GRPO Rollouts & Verifiable Receipts

Swizzle Runtime exposes native HTTP endpoints for **deterministic reinforcement learning rollouts** (GRPO, PPO, agentic RL with verifiable rewards), **cryptographic receipt verification**, and **Prometheus observability** — eliminating train-inference numerical drift (`N = 1 == N = 16`).

## 1. Deterministic GRPO Rollout Endpoint (`POST /v1/rl/rollout`)

Every trajectory `(prompt_idx, group_idx)` receives a collision-free deterministic seed derived from `BLAKE3("swizzle-rl-v1:" || base_seed || prompt_idx || group_idx)`, exact `prompt_ids`, exact `output_ids`, per-token `logprobs`, a canonical `trajectory_blake3` digest, and optional `BLAKE3` + `Ed25519` receipts. All `group_size` trajectories for the same prompt automatically reuse the Warm Start prefix cache.

```bash
curl -s http://127.0.0.1:8080/v1/rl/rollout \
  -H "Content-Type: application/json" \
  -d '{
    "prompts": ["Solve 17 * 23 step by step:"],
    "group_size": 4,
    "max_tokens": 128,
    "temperature": 0.7,
    "seed": 42,
    "return_logprobs": true,
    "receipt": true
  }' | jq .summary
```

Pre-tokenized `prompt_ids` (`[[1, 42, 99]]`) are also supported directly for `verl` and `OpenRLHF` trainers.

## 2. Cryptographic Receipt Verification (`POST /v1/receipts/verify`)

Verify token `BLAKE3` hashes and optional `Ed25519` signatures offline (or set `"rerun": true` to replay the exact prompt on the loaded engine and prove `bit_exact: true`):

```bash
curl -s http://127.0.0.1:8080/v1/receipts/verify \
  -H "Content-Type: application/json" \
  -d '{"receipt": <receipt_json>, "rerun": true}'
```

## 3. Drop-In Python Worker (`verl` / `TRL` / `OpenRLHF`)

```python
from swizzle.rl import GRPORolloutWorker, SwizzleRLClient

client = SwizzleRLClient("http://127.0.0.1:8080")
worker = GRPORolloutWorker(client, group_size=4, max_tokens=256, receipt=True)

step = worker.step(
    prompts=["Compute the derivative of x^3 + 2x:"],
    reward_fn=lambda prompt, traj: 1.0 if "3x^2 + 2" in traj.text else 0.0,
    seed=42,
)
print("Advantages:", step["advantages"])
print("Rollout tok/s:", step["batch"].summary["rollout_tokens_per_sec"])
```

## 4. Prometheus Observability (`GET /metrics`)

`swizzle-rt serve` exports RL and receipt telemetry alongside standard `llamacpp:*` / `swizzle:*` metrics:
- `swizzle:rl_rollout_batches_total`, `swizzle:rl_rollout_trajectories_total`, `swizzle:rl_rollout_tokens_total`, `swizzle:rl_rollout_tokens_seconds`
- `swizzle:receipts_issued_total`, `swizzle:receipts_verified_total`, `swizzle:receipts_failed_total`
- `swizzle:ttft_seconds_avg`, `swizzle:tpot_seconds_avg`

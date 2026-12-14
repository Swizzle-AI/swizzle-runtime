#!/usr/bin/env bash
set -euo pipefail
cd /mnt/d/Projects/OSS/swizzle-runtime

echo "=== LIVE GRPO BENCHMARK 1: Qwen3-0.6B-Q8_0 ==="
python3 benchmarks/bench_rl_grpo.py \
  --binary target/release/swizzle-rt \
  --model /mnt/d/models/Qwen3-0.6B-Q8_0.gguf \
  --group-size 4 --max-tokens 48 --parallel 4 --seed 42 \
  --out-json benchmarks/rl_grpo_qwen3_0.6b.json

echo "=== LIVE GRPO BENCHMARK 2: Soket AI pragna-1b-q4_k_m ==="
python3 benchmarks/bench_rl_grpo.py \
  --binary target/release/swizzle-rt \
  --model /mnt/d/Projects/OSS/bench_soket/pragna-1b-q4_k_m.gguf \
  --group-size 4 --max-tokens 48 --parallel 4 --seed 42 \
  --out-json benchmarks/rl_grpo_pragna_1b.json

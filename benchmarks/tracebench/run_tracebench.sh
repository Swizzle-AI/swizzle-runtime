#!/usr/bin/env bash
# Reproducible ParticleAI/tracebench runner for swizzle-rt.
#
# Usage:
#   ./benchmarks/tracebench/run_tracebench.sh \
#     --model /path/to/Qwen3-0.6B-Q8_0.gguf \
#     --tracebench-dir /path/to/tracebench \
#     [--ctx 8192] [--parallel 4] [--clients 4] [--seconds 45] \
#     [--kv-type q8_0] [--preset particle|quick|multi-agent|agentic] \
#     [--out-dir ./tracebench_out]

set -euo pipefail

BIN="${SWIZZLE_BIN:-./target/release/swizzle-rt}"
MODEL=""
TB_DIR=""
CTX=8192
PARALLEL=4
CLIENTS=4
SECONDS_DUR=45
KV_TYPE="q8_0"
PRESET="particle"
OUT_DIR="./tracebench_out"
PORT=18080
ALIAS="swizzle-model"
HARDWARE="auto"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --tracebench-dir) TB_DIR="$2"; shift 2 ;;
    --ctx) CTX="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --clients) CLIENTS="$2"; shift 2 ;;
    --seconds) SECONDS_DUR="$2"; shift 2 ;;
    --kv-type) KV_TYPE="$2"; shift 2 ;;
    --preset) PRESET="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --alias) ALIAS="$2"; shift 2 ;;
    --hardware) HARDWARE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MODEL" || -z "$TB_DIR" ]]; then
  echo "Required: --model <gguf> --tracebench-dir <path>" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
CACHE_DIR="$(mktemp -d)"
SRV_PID=""

stop_server() {
  if [[ -n "$SRV_PID" ]]; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
  fi
  rm -rf "$CACHE_DIR"
}
trap stop_server EXIT

echo "=== Starting swizzle-rt ($MODEL, ctx=$CTX, parallel=$PARALLEL, kv=$KV_TYPE) ==="
"$BIN" serve "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  -c "$CTX" \
  --parallel "$PARALLEL" \
  --cache-type-k "$KV_TYPE" \
  --cache-type-v "$KV_TYPE" \
  --alias "$ALIAS" \
  --cache-dir "$CACHE_DIR" \
  >"$OUT_DIR/swizzle_server.log" 2>&1 &
SRV_PID=$!

for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "Health: $(curl -s "http://127.0.0.1:$PORT/health")"
    break
  fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    cat "$OUT_DIR/swizzle_server.log"
    exit 1
  fi
  sleep 0.5
done

cd "$TB_DIR"

echo "=== 1. TraceBench doctor (numeric /v1/completions) ==="
python3 benchmark.py doctor \
  --endpoint "http://127.0.0.1:$PORT/v1/completions" \
  --model "$ALIAS" \
  --format json | tee "$OUT_DIR/doctor_numeric.json"

echo "=== 2. TraceBench doctor (chat /v1/chat/completions + /tokenize) ==="
python3 benchmark.py doctor \
  --endpoint "http://127.0.0.1:$PORT/v1/chat/completions" \
  --tokenizer-url "http://127.0.0.1:$PORT/tokenize" \
  --model "$ALIAS" \
  --format json | tee "$OUT_DIR/doctor_chat.json"

echo "=== 3. TraceBench benchmark ($PRESET) ==="
case "$PRESET" in
  particle)
    python3 benchmark.py scale \
      --source particle \
      --context-limit "$CTX" \
      --clients "$CLIENTS" \
      --seconds "$SECONDS_DUR" \
      --routing parent \
      --seed 42 \
      --endpoint "http://127.0.0.1:$PORT/v1/completions" \
      --model "$ALIAS" \
      --label "swizzle-rt-${PRESET}-p${PARALLEL}-${KV_TYPE}" \
      --engine "swizzle-rt" \
      --hardware "$HARDWARE" \
      --out "$OUT_DIR/tracebench_${PRESET}.json"
    ;;
  quick|multi-agent|agentic)
    python3 benchmark.py run \
      --preset "$PRESET" \
      --context-limit "$CTX" \
      --routing parent \
      --endpoint "http://127.0.0.1:$PORT/v1/completions" \
      --model "$ALIAS" \
      --label "swizzle-rt-${PRESET}-p${PARALLEL}-${KV_TYPE}" \
      --engine "swizzle-rt" \
      --hardware "$HARDWARE" \
      --out "$OUT_DIR/tracebench_${PRESET}.json"
    ;;
  *)
    echo "Unsupported preset: $PRESET" >&2
    exit 1
    ;;
esac

echo "=== Done! Results saved in $OUT_DIR ==="

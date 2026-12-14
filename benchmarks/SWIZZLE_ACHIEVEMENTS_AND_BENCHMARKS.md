# Swizzle Runtime (`swizzle-rt`) — Verified Achievements & Master Benchmark Report

> **Core Guarantee (Invariant 1):** Every optimization in Swizzle Runtime — `RAD-1` speculative decoding, `Shortlist` vocabulary pruning, `Warm Start` prefix caching, `Zero Wait` keystroke prefill, `Torque` CUDA/Vulkan graphs, and `Convoy` multi-slot batching — preserves **bit-for-bit identical logits (`N = 1 == N = 16`)** and emits verifiable `BLAKE3` + `Ed25519` execution receipts.

---

## 1. Executive Snapshot of What We Achieved

| Dimension | Verified Result |
| :--- | :--- |
| **Packaging & Footprint** | Pure-Rust static binary (`7.6 MB` CPU / `54 MB` CUDA+Vulkan `sm_75..sm_120` fatbin), zero Python, dynamic `nvcuda` / `vulkan-1` loading, `34 ms` cold load on NVIDIA L4, minimal `deploy/Dockerfile.scratch` container |
| **Model & Quantization Coverage** | **10 model families** (Llama/Qwen2/3/Mistral, Qwen 3.5 Gated DeltaNet + MoE + MTP, LFM2/3 ShortConv, Gemma 2/3/4, Granite/Falcon-H1 Mamba-2, BERT/Gemma-Embed) & **36 GGUF tensor formats** |
| **Low-Level Kernel Engineering** | Zero-padding XOR SMEM swizzle (`b ^ ((r & 7) << 4)`, 0 bank conflicts, `-9.1%` SMEM), IEEE-754 `0x4B400000` `I2F`-free Tensor Core accumulators, `TreeSum<K>` batch-invariant reductions, Planar SoA 16B `int4` GPU layout, `85%–97%` exact `Shortlist` `lm_head` pruning |
| **Fast-Apply Code Editing (`edit256`)** | **`5.04x`** on NVIDIA L4 (`270.96 tok/s`), **`3.46x`** on Soket AI `pragna-1b` CPU, **`+37.7%`** vs `llama.cpp` on Ryzen 7 CPU (`Qwen3-0.6B-Q8_0`), all with `edit_identical: yes` |
| **Indic / Multilingual Power & Speed** | First-try load of unpadded `69,632`-row Soket AI `pragna-1b` (where stock `llama.cpp` crashes), **`2.59x–3.26x`** CUDA `edit256`, **`+16.5%`** `Q8_0` prefill, **`-17.5%` lower peak GPU power** (`61.95 W` vs `75.12 W`) |
| **Deterministic RL / GRPO Rollouts** | Native `POST /v1/rl/rollout`, `POST /v1/receipts/verify` (`rerun: true`), Prometheus `/metrics`, and zero-dependency Python `verl`/`TRL`/`OpenRLHF` adapter — **`0` token diffs & `0.0` max `|Δ logprob|`** across `1,536` live CUDA tokens (`1-slot` vs `4-slot Convoy`) |

---

## 2. Verified Head-to-Head Inference Benchmarks vs `llama.cpp`

### 2.1 NVIDIA L4 (24 GB) — `Qwen2.5-7B-Instruct-Q4_K_M`

| Workload | `llama.cpp` | `swizzle-rt` | Speedup / Notes |
| :--- | :---: | :---: | :--- |
| **Cold Load** | — | **34 ms** | Zero-copy `memmap2` GGUF parsing |
| **`tg128` Plain Decode** | `53.80 tok/s` | **`53.63 tok/s`** | `1.00x` (GDDR6 bandwidth ceiling; `p50 18.59 ms`, `p99 19.80 ms`) |
| **`pp512` Prefill** | `3,507.3 tok/s` | `3,357.4 tok/s` | `0.96x` (`152.5 ms` TTFT) |
| **`edit256` Fast-Apply** | `53.80 tok/s` (1-tok) | **`270.96 tok/s`** | **`5.04x`** via `RAD-1` (`edit_identical: yes`) |

### 2.2 Consumer Workstation — RTX 3050 Laptop (4 GB, `sm_86`) & AMD Ryzen 7 170 (8C/16T)

| Model (`GGUF`) | Backend | Workload | `llama.cpp` | `swizzle-rt` | Delta / Speedup |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`Qwen3-0.6B-Q8_0`** | CUDA | `pp512` | `11,550.31 tok/s` | **`11,804.23 tok/s`** | **`+2.2%`** (`43.37 ms` TTFT) |
| **`Qwen3-0.6B-Q8_0`** | CUDA | `tg128` | `196.84 tok/s` | **`209.70 tok/s`** | **`+6.5%`** (`p50 4.84 ms`, `p99 5.88 ms`) |
| **`Qwen3-0.6B-Q8_0`** | CUDA | `edit256` | `737.47 tok/s` | **`759.75 tok/s`** | **`+3.0%`** (`3.62x` vs plain decode; `edit_identical: yes`) |
| **`Qwen3-0.6B-Q8_0`** | CPU | `pp512` | `240.19 tok/s` | **`254.90 tok/s`** | **`+6.1%`** |
| **`Qwen3-0.6B-Q8_0`** | CPU | `edit256` | `65.80 tok/s` | **`90.61 tok/s`** | **`+37.7%`** (`3.72x` vs plain decode; `edit_identical: yes`) |
| **`LFM3-1.7B-Q4_K_M`** | CUDA | `tg128` | `134.82 tok/s` | **`144.26 tok/s`** | **`+7.0%`** (`p50 7.04 ms`, `p99 8.22 ms`) |
| **`LFM3-1.7B-Q4_K_M`** | CUDA | `edit256` | `650.17 tok/s` | **`656.55 tok/s`** | **`+1.0%`** (`4.55x` vs plain decode; `edit_identical: yes`) |
| **`LFM3-1.7B-Q4_K_M`** | CUDA | `pp512` | `5,282.85 tok/s` | `4,985.19 tok/s` | `-5.6%` *(transparently reported vs CUTLASS)* |
| **`LFM3-1.7B-Q4_K_M`** | CPU | `tg128` | `16.15 tok/s` | **`18.06 tok/s`** | **`+11.8%`** (physical-core `for_each_decode` cap) |

### 2.3 Soket AI Indic Model (`pragna-1b`, 1.25B, `69,632`-row vocab) vs `llama.cpp b12806`

- **Real-world compatibility win:** `pragna-1b` pads `embed_tokens`/`lm_head` to `69,632` rows (`272 × 256` Tensor Core alignment) while `tokenizer.json` has `67,991` tokens. Stock `llama.cpp` crashes on load; `swizzle-rt` loaded and ran the raw GGUF on the first try. After padding `1,641` `[PAD]` tokens for an apples-to-apples comparison:

| Quantization & Backend | `pp512` | `tg128` | `edit256` | Power / Ablation |
| :--- | :---: | :---: | :---: | :--- |
| **`Q4_K_M` CUDA** | — | **`+5.8%`** (`196.27` vs `185.50`) | **`2.59x`** (`631.23` vs `243.76`) | **`-17.5%` peak GPU power** (`61.95 W` vs `75.12 W` @ `55°C`) |
| **`Q8_0` CUDA** | **`+16.5%`** (`7,630` vs `6,548`) | **`+8.9%`** (`134.42` vs `123.42`) | **`3.26x`** (`594.58` vs `182.29`) | `Shortlist` A/B ablation: **`+5.7%`** decode (`134.42` vs `127.17`) & **`-5.66 W`** |
| **`Q4_K_M` CPU (8T)** | **`+43.8%`** | **`+16.5%`** | **`3.46x`** (`3.36x` on `Q8_0`) | Physical-core spin-futex pool + `Shortlist` |

---

## 3. Live CUDA Deterministic GRPO RL Rollout & Receipt Verification

Executed via `bash benchmarks/run_rl_bench.sh` (`4 prompts × group_size 4 = 16 trajectories`, `768` output tokens/batch, `return_logprobs = true`, `receipt = true`) on RTX 3050 Laptop (`sm_86`):

| Model (CUDA) | 1-Slot (`Torque`) | 4-Slot (`Convoy`) | Token Mismatches (`1-slot` vs `4-slot`) | Max `\|Δ logprob\|` | `/v1/receipts/verify` (`rerun=true`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen3-0.6B-Q8_0.gguf`** | **105.99 tok/s** | 90.64 tok/s | **`0 / 768`** | **`0.0`** | **`bit_exact: true`** |
| **Soket AI `pragna-1b-q4_k_m.gguf`** | **134.43 tok/s** | 122.01 tok/s | **`0 / 768`** | **`0.0`** | **`bit_exact: true`** |

Full JSON telemetry: [rl_grpo_qwen3_0.6b.json](rl_grpo_qwen3_0.6b.json) | [rl_grpo_pragna_1b.json](rl_grpo_pragna_1b.json) | [rl_grpo_benchmark_results.md](rl_grpo_benchmark_results.md).

---

## 4. Planned Next Steps (Engineering & Benchmark Roadmap)

1. **In-Place RL Weight / LoRA Hot-Reload (`POST /v1/rl/weights`):**
   - Allow `verl` / `TRL` / `OpenRLHF` trainers to push updated LoRA deltas or refreshed GGUF/`.ktc` weight tensors between RL steps without restarting `swizzle-rt serve`.
2. **Long-Context (256–1024 Token) GRPO & 7B+ Multi-Slot `Convoy` Benchmarks:**
   - Benchmark 256–1024 token GSM8K / code-repair RL prompts on L4/A100/H100 (E2E Networks / Yotta / IndiaAI) to demonstrate both `75%+` Warm Start prefix reuse and `2x–3x+` `Convoy` throughput scaling alongside `0.0` logprob drift vs `vLLM` and `llama-server`.
3. **Production Ops Hardening & Kubernetes Packaging:**
   - Add graceful `SIGTERM` request draining, structured JSON access logging, a 1-command Helm chart + Grafana dashboard JSON for `/metrics`, and a 16–64 concurrent-client load test (`k6`).
4. **Live `verl` / `TRL` End-to-End RL Training Demo:**
   - Publish a reproducible 10-minute GSM8K / Indic math GRPO training notebook using `swizzle.rl.GRPORolloutWorker` showing zero KL instability and verifiable `BLAKE3` + `Ed25519` trajectory receipts.

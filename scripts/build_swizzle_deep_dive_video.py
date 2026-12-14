#!/usr/bin/env python3
"""
Swizzle Runtime (swizzle-rt) — Full Audio Clips & 1080p Deep-Dive Video Builder
===============================================================================
Generates:
  1. Individual neural-TTS narration clips   -> video_out/audio/00_hook.mp3 ... 11_outro.mp3
  2. Studio 1920x1080 Obsidian-Emerald slides -> video_out/slides/00_hook.png ... 11_outro.png
  3. Per-chapter 1080p MP4 clips             -> video_out/clips/00_hook.mp4 ... 11_outro.mp4
  4. Full stitched 1080p HD deep-dive video  -> video_out/swizzle_runtime_deep_dive.mp4
  5. Synced YouTube subtitles + chapters     -> video_out/swizzle_runtime_deep_dive.srt
                                                video_out/youtube_chapters.txt

Requirements (already installed on this workstation):
  - Python 3.10+, Pillow (`pip install pillow`), edge-tts (`pip install edge-tts`)
  - ffmpeg & ffprobe on PATH

Usage:
  # Build full audio clips + slides + stitched 1080p MP4:
  python scripts/build_swizzle_deep_dive_video.py

  # Use Indian English neural voice or adjust pace:
  python scripts/build_swizzle_deep_dive_video.py --voice en-IN-PrabhatNeural --rate "+2%"

  # Generate ONLY audio clips (e.g. for DaVinci Resolve / Premiere):
  python scripts/build_swizzle_deep_dive_video.py --audio-only

  # Rebuild only specific chapter indices (0-based):
  python scripts/build_swizzle_deep_dive_video.py --chapters 0,5,10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont

try:
    import edge_tts
except ImportError:
    edge_tts = None


# Official Swizzle Runtime Brand Palette (Swizzle_Runtime_Technical_Report.tex)
SWZ_INK = (6, 18, 13)          # #06120D Deep Obsidian-Emerald
SWZ_DARK = (17, 42, 30)        # #112A1E Deep Forest Emerald
SWZ_PANEL = (12, 29, 21)       # #0C1D15 Card Surface
SWZ_LIME = (201, 255, 59)      # #C9FF3B Electric Swizzle Lime
SWZ_OLIVE = (118, 168, 22)     # High-contrast lime accent on dark
SWZ_EMERALD = (18, 118, 74)    # #12764A Emerald Mid-Tone
SWZ_BONE = (243, 245, 240)     # #F3F5F0 Warm Bone Text
SWZ_MUTED = (148, 166, 155)    # Muted Slate-Sage
SWZ_BORDER = (38, 74, 56)      # Crisp Dark-Emerald Border
SWZ_CORAL = (232, 92, 56)      # Alert / Contrast Coral

W, H = 1920, 1080
ROOT = Path(__file__).resolve().parent.parent
ARCH_IMG_PATH = ROOT / "docs" / "swizzle_runtime_enterprise_architecture.png"


@dataclass
class Chapter:
    slug: str
    chapter_title: str
    tag: str
    headline: str
    subtitle: str
    bullets: List[str]
    code_or_eq: List[str] = field(default_factory=list)
    metrics: List[tuple[str, str]] = field(default_factory=list)
    embed_image: Optional[Path] = None
    narration: str = ""


CHAPTERS: List[Chapter] = [
    Chapter(
        slug="00_hook",
        chapter_title="Introduction & The Determinism Problem",
        tag="SWIZZLE RUNTIME  |  TECHNICAL DEEP DIVE",
        headline="Bit-Exact LLM & RL Inference in Pure Rust + CUDA",
        subtitle="Why speed and floating-point determinism do not have to be a trade-off",
        bullets=[
            "Most engines silently flip tokens the moment you turn on batching, speculative decoding, or prefix caching.",
            "Root cause: IEEE-754 floating-point addition is non-associative: (a + b) + c != a + (b + c).",
            "Swizzle Runtime (swizzle-rt) is a 5.6 MB pure-Rust, AVX2, CUDA & Vulkan engine engineered around one rule:",
            "Invariant 1: Every optimization preserves bit-for-bit identical logits (N=1 == N=16) with BLAKE3 + Ed25519 receipts.",
        ],
        metrics=[
            ("5.04x", "L4 edit256 (270.96 tok/s)"),
            ("85-97%", "lm_head Rows Pruned"),
            ("0.0", "Max |Δ logprob| in GRPO"),
            ("5.6 MB", "Zero-Python Static Binary"),
        ],
        narration=(
            "Here is an uncomfortable truth about almost every LLM inference engine you use today. "
            "The moment you turn on optimizations like batching, speculative decoding, or prefix caching, "
            "the model stops producing the exact same output, even at temperature zero. "
            "Because IEEE-754 floating-point addition is not associative, changing the reduction order by a tiny fraction of a ULP flips tight softmax ties. "
            "Today, I want to walk you through Swizzle Runtime, a standalone local and embedded LLM and RL inference engine we built from scratch in pure Rust, "
            "with custom AVX2, NVIDIA CUDA, and Vulkan compute kernels, where every single optimization preserves bit-for-bit identical logits. "
            "We will cover the exact CUDA math, zero-padding shared-memory swizzling, lossless speculative decoding, real head-to-head benchmarks against llama.cpp, "
            "and live CUDA GRPO reinforcement learning rollouts with zero logprob drift."
        ),
    ),
    Chapter(
        slug="01_four_walls",
        chapter_title="The Four Physical Walls & Invariant 1",
        tag="CHAPTER 01  |  FIRST PRINCIPLES",
        headline="Four Hardware Walls Limiting Local LLM Inference",
        subtitle="Roofline ceiling, multilingual vocab tax, FP32 non-associativity, and recurrent state",
        bullets=[
            "1. Memory-Bandwidth Roofline: N=1 decode has 1.0 to 3.56 FLOPs/byte; GPUs need 28 to 250 FLOPs/byte for Tensor Cores.",
            "2. Multilingual Output-Head Tax: 69K to 256K vocab rows in Q6_K/Q8_0 consume 20% to 35% of decode bandwidth.",
            "3. IEEE-754 Non-Associativity: Switching from warp dp4a (N=1) to Tensor Core mma.sync (N=8) shifts rounding order.",
            "4. Hybrid Recurrent State: Qwen 3.5 DeltaNet, Mamba-2, and LFM ShortConv overwrite state in place—breaking naive rollback.",
        ],
        code_or_eq=[
            "Roofline Law (swizzle-cli/src/fit.rs):",
            "  T_decode_max = (eta * BW_mem) / (B_weights + B_KV(L_ctx))",
            "  GPU eta: 0.55..0.85   |   CPU eta: 0.45..0.75",
            "",
            "Invariant 1 (Batch-Identity Contract):",
            "  Logits(N=1) == Logits(N=16) == RAD-1 == Shortlist == Torque == Convoy",
        ],
        narration=(
            "Before looking at any code, let's look at the four physical walls that actually bottleneck local LLM inference. "
            "Wall one is the memory-bandwidth roofline. When you decode one token at a time, your arithmetic intensity is only about one to three point five FLOPs per byte, "
            "while modern GPUs need twenty-eight to two hundred fifty FLOPs per byte to saturate Tensor Cores. "
            "Wall two is the multilingual output-head tax. Modern tokenizers have sixty-nine thousand to two hundred fifty-six thousand rows in Q6_K or Q8_0, "
            "eating twenty to thirty-five percent of your decode bandwidth on every single token. "
            "Wall three is IEEE-754 non-associativity. When a runtime uses one kernel for single-token decode and a different reduction order for batched verification, tokens diverge. "
            "Wall four is hybrid recurrent state in models like Qwen 3.5 DeltaNet and Mamba-2, which overwrite their state matrices in place. "
            "Swizzle Runtime is built around Invariant 1: every token's logits are bit-for-bit identical whether N equals 1 or N equals 16, and across every speed technology we enable."
        ),
    ),
    Chapter(
        slug="02_architecture",
        chapter_title="Enterprise Pure-Rust Workspace Architecture",
        tag="CHAPTER 02  |  SYSTEM ARCHITECTURE",
        headline="10-Crate Pure-Rust DAG — Zero Python, Zero SDK Lock-In",
        subtitle="Dynamic nvcuda & Vulkan 1.3 loading, verified bit-for-bit against swizzle-quant oracle",
        bullets=[
            "Strict layered Cargo workspace: Foundation -> Compute Backends -> Models/Vision/Grammar -> Server/RL -> CLI.",
            "Dynamic runtime driver loading (nvcuda.dll / libcuda.so.1 & vulkan-1) with zero cudart or Vulkan SDK dependency.",
        ],
        embed_image=ARCH_IMG_PATH,
        narration=(
            "Here is the full enterprise architecture of Swizzle Runtime. "
            "At the foundation, swizzle-gguf validates every tensor offset at parse time and maps weights straight from the OS page cache with zero heap copies, "
            "while swizzle-quant implements all thirty-six GGUF tensor formats as our ground-truth mathematical oracle. "
            "Layer two holds our three cross-vendor compute backends: swizzle-cpu for AVX2 and FMA, swizzle-cuda with twenty-six CUDA headers compiled into a single fatbin from Turing sm_75 to Blackwell sm_120, "
            "and swizzle-vulkan compiling WGSL compute shaders directly to SPIR-V via pure-Rust naga. "
            "Above that sit our ten model families, multimodal vision encoders, byte-trie grammar DFA, the six speed engines, our deterministic RL rollout API, and the five-point-six megabyte static swizzle-rt binary."
        ),
    ),
    Chapter(
        slug="03_planar_and_quant",
        chapter_title="Zero-Copy GGUF, Planar SoA & Hadamard Folding",
        tag="CHAPTER 03  |  MEMORY LAYOUT & QUANTIZATION",
        headline="Fixing GGUF's 34-Byte Alignment Trap on GPUs",
        subtitle="Planar SoA 16-byte int4 loads, L1 cache split (__ldcs vs __ldg), and 36 tensor formats",
        bullets=[
            "GGUF stores Q8_0 as 34-byte AoS blocks (2B scale + 32B quants). Odd blocks start at +2 or +36, breaking 128-bit int4 GPU loads.",
            "device_layout(m) in layout.rs transposes Q8_0, Q6_K, Q4_0, and PQ2_0 into 16-byte-aligned Planar SoA buffers at load time.",
            "L1 Cache Split (common.cuh): weights stream with __ldcs (evict-first) so hot 4-16 KiB Q8Input activations stay pinned in L1 via __ldg.",
            "36 formats including K-Quants, IQ codebooks (1.56 bpw), MXFP4, and PrismML 1-2 bit Sylvester-Walsh-Hadamard folding in SMEM.",
        ],
        code_or_eq=[
            "// crates/swizzle-cuda/cuda/common.cuh",
            "__device__ __forceinline__ Words load_weights(const void* p) {",
            "    const int4 v = __ldcs(static_cast<const int4*>(p)); // evict-first",
            "    return {{v.x, v.y, v.z, v.w}};",
            "}",
            "__device__ __forceinline__ Words load_cached(const void* p) {",
            "    const int4 v = __ldg(static_cast<const int4*>(p));  // pin in L1",
            "    return {{v.x, v.y, v.z, v.w}};",
            "}",
        ],
        narration=(
            "Memory layout decides whether your kernels actually hit hardware bandwidth. "
            "On disk, GGUF stores quantized weights as an Array of Structures. Take Q8_0: two bytes for the half-precision scale plus thirty-two bytes of int8 quants, making thirty-four bytes per block. "
            "Because thirty-four is not divisible by sixteen, every odd block breaks 128-bit vectorized int4 GPU loads. "
            "At model load time, device_layout in swizzle-cuda transposes those blocks into Planar Structure-of-Arrays buffers so every quant payload is strictly sixteen-byte aligned. "
            "Inside our PTX kernels, we split the L1 cache policy: gigabytes of weights stream through with __ldcs evict-first so they never evict our tiny four to sixteen kilobyte activation vector pinned in L1 via __ldg. "
            "And for ultra-low-bit one-bit and two-bit PrismML models, we fuse the orthogonal Sylvester-Walsh-Hadamard rotation directly in shared memory during activation packing."
        ),
    ),
    Chapter(
        slug="04_batch_exact_treesum",
        chapter_title="Batch-Exact Arithmetic & TreeSum<K>",
        tag="CHAPTER 04  |  DETERMINISM CONTRACT",
        headline="Making Warp dp4a (N=1) Bit-Identical to Tensor Core mma.sync (N=8)",
        subtitle="Four-step reduction topology locked across CPU, CUDA dp4a, and CUDA Tensor Cores",
        bullets=[
            "1. Partition super-blocks round-robin into KQ_SPLIT = 4 streams.",
            "2. Accumulate all quantized sub-block dot products in exact int32 (integer addition is strictly associative).",
            "3. Fold floating-point scale terms through an identical compile-time balanced binary tree: TreeSum<K> with explicit __fadd_rn.",
            "4. Explicit __fadd_rn prevents NVCC from silently contracting additions into FMAs; dp4a mirrors TreeSum<3> via __shfl_xor_sync(1,2,4).",
        ],
        code_or_eq=[
            "// crates/swizzle-cuda/cuda/kquant.cuh",
            "template <unsigned K> struct TreeSum {",
            "    float level[K + 1];",
            "    __device__ __forceinline__ void push(unsigned i, float v) {",
            "        unsigned l = 0;",
            "        for (; i & 1; i >>= 1, ++l) v = __fadd_rn(level[l], v);",
            "        level[l] = v;",
            "    }",
            "    __device__ __forceinline__ float total() const { return level[K]; }",
            "};",
        ],
        narration=(
            "How do we make a scalar warp dp4a GEMV at batch size one output the exact same IEEE-754 bits as an int8 Tensor Core mma.sync GEMM at batch size eight? "
            "We enforce one four-step contract across both kernels. "
            "First, partition super-blocks round-robin into four streams. "
            "Second, accumulate every sub-block dot product in exact int32, where integer addition is strictly associative. "
            "Third, fold the floating-point scale terms using the exact same compile-time balanced binary tree, TreeSum of K, with explicit __fadd_rn intrinsics so NVCC never contracts adjacent adds into FMAs. "
            "On the dp4a path, a three-step warp shuffle XOR with distances one, two, and four computes that exact same binary tree. "
            "Combined with fixed chunk-64 decode attention splits, N equals one and N equals eight match down to the last mantissa bit."
        ),
    ),
    Chapter(
        slug="05_cuda_tricks",
        chapter_title="Zero-Padding XOR SMEM Swizzle & 0x4B400000 Bias",
        tag="CHAPTER 05  |  LOW-LEVEL CUDA KERNELS",
        headline="Two Hardware Proofs Inside gemm.cuh",
        subtitle="Theorem 6.1 conflict-free ldmatrix.x4 + eliminating I2F instructions via IEEE-754 mantissa bias",
        bullets=[
            "XOR SMEM Swizzle (Theorem 6.1): gemm_swizzle(r, b) = b ^ ((r & 7) << 4).",
            "Bijection on {0..127} with ZERO padding (-9.1% SMEM vs +16B pad); all 8 rows hit all 32 banks in 1 cycle with zero conflicts.",
            "IEEE-754 0x4B400000 Bias Trick: 0x4B400000 = 2^23 + 2^22 = 12,582,912.0f where 1 ULP == 1.0.",
            "Passing C = 0x4B400000 directly into mma.sync lands integer sums straight in the float mantissa—ZERO I2F instructions (8x overflow margin).",
        ],
        code_or_eq=[
            "// Theorem 6.1: Zero-padding conflict-free SMEM permutation",
            "gemm_swizzle(row, byte_off) = byte_off ^ ((row & 7) << 4);",
            "",
            "// IEEE-754 Mantissa Bias Trick (gemm.cuh lines 350-408)",
            "constexpr int   GEMM_BIAS_BITS = 0x4b400000; // 12,582,912.0f",
            "constexpr float GEMM_BIAS      = 12582912.0f;",
            "mma_k32_from(d, a..., b..., GEMM_BIAS_BITS); // 0 I2F ops!",
            "acc = fmaf(fmaf(__int_as_float(d), scale, -GEMM_BIAS * scale), x, acc);",
        ],
        narration=(
            "Let's zoom into two low-level CUDA tricks in gemm.cuh. "
            "First, zero-padding XOR shared-memory swizzling. A 128-byte row in CUDA shared memory spans all thirty-two banks once. "
            "When ldmatrix.x4 loads eight consecutive rows at the same column offset, every row hits the exact same four banks, causing an eight-way bank conflict. "
            "Padding rows by sixteen bytes wastes twelve point five percent of shared memory and blows past the hardware limit on our 128-by-128 tile. "
            "Instead, we XOR the byte offset with row mod eight shifted left by four. Because the bottom four bits are untouched, cp.async stays sixteen-byte aligned, "
            "and across eight rows all thirty-two banks light up in a single cycle with zero padding. "
            "Second, the 0x4B400000 mantissa bias trick. That hex pattern is 2 to the 23 plus 2 to the 22 in IEEE-754 float, where one ULP is literally 1.0. "
            "Initializing the Tensor Core accumulator C to 0x4B400000 puts the integer dot product straight into the float mantissa with zero int-to-float I2F instructions, "
            "and a single fused multiply-add unbiases and scales it with an 8x safety margin against overflow."
        ),
    ),
    Chapter(
        slug="06_cpu_vulkan_hybrids",
        chapter_title="CPU Spin-Futex Pool, Vulkan Naga & Hybrid Models",
        tag="CHAPTER 06  |  CROSS-VENDOR & 10 MODEL FAMILIES",
        headline="Physical-Core CPU Pool, Pure-Rust Vulkan & Gated DeltaNet",
        subtitle="No vendor lock-in: AVX2/FMA, Vulkan 1.3 SPIR-V, WY chunked prefill & Journal rollback",
        bullets=[
            "CPU (pool.rs): Packs (epoch<<32)|(tasks<<16)|next in 1 AtomicU64 with 2ms spin-park; for_each_decode caps N=1 to physical cores (+11.8% LFM3).",
            "CPU Tiling (matmul.rs): Zero-alloc SINGLE_WORKSPACE + 64x64 L2-resident unpacked tiles (<= 192 KiB).",
            "Vulkan (swizzle-vulkan): Pure-Rust naga compiles WGSL to SPIR-V (Subgroup-32, int8 dp4a, iGPU unified RAM, always-on VkCommandBuffer Torque).",
            "Gated DeltaNet & Mamba-2: WY-style triangular chunked prefill (Prop. 8.1) + compact Journal rollback (zero O(d^2) projection replay).",
        ],
        code_or_eq=[
            "// swizzle-cpu/src/pool.rs — Lock-free single-word dispatch",
            "State::pack(epoch, tasks, next) = (epoch << 32) | (tasks << 16) | next",
            "",
            "// Proposition 8.1 — Gated DeltaNet WY Chunked Prefill (C=16 CPU / 32 CUDA)",
            "(I_C + A) D = diag(beta) * (V - diag(G) K H_0)",
            "O(C^2 d_v) forward substitution -> BLAS-3 GEMM, bit-identical to step-by-step",
        ],
        narration=(
            "Not every deployment has an NVIDIA GPU, so CPU and Vulkan get the exact same systems discipline. "
            "On CPU, running single-token decode across hyperthreaded SMT siblings thrashes L1 and L2 caches. "
            "for_each_decode reads OS processor topology and pins decode to physical cores, giving an immediate eleven point eight percent gain on LFM3. "
            "All thread coordination is packed into one sixty-four-bit atomic word with a two-millisecond userspace spin-park to avoid OS futex wakeup jitter. "
            "On Vulkan, pure-Rust naga compiles our WGSL shaders straight to SPIR-V with Subgroup-32, integer dot products, unified APU heaps, and always-on command-buffer replay. "
            "And for hybrid recurrent models like Qwen 3.5 Gated DeltaNet and Mamba-2, we chunk prefill into a WY-style triangular linear system for BLAS-3 speed, "
            "and use compact replay journals so speculative rollback never recomputes O of d squared linear projections."
        ),
    ),
    Chapter(
        slug="07_shortlist_rad1",
        chapter_title="Shortlist Vocabulary Pruning & RAD-1 Speculation",
        tag="CHAPTER 07  |  EXACT ACCELERATION ENGINES",
        headline="Skipping 85%–97% of lm_head & Draft-Free Speculative Decoding",
        subtitle="Theorem 9.1 Cauchy-Schwarz upper bounds + Theorem 10.1 lossless ensemble rejection",
        bullets=[
            "Shortlist (Theorem 9.1): Screens 69K-256K lm_head with a Q4_K proxy + 3 load-time radii (R_head, R_copy, R_spread) + Higham slack (d+8)*2^-23.",
            "5-stage zero-host-sync GPU pipeline: directed-upward PTX (__fmaf_ru, __fadd_ru) + __ballot_sync + __popc compaction (CUDA Graph capturable!).",
            "RAD-1 (Theorem 10.1): Zero-training ensemble of Lookup (2..4-gram), SessionIndex (262K-token Suffix Automaton), and native MtpDrafter.",
            "Counterfactual EMA (RATE=0.2) scores every drafter against actual outputs; exact greedy & residual rejection preserves exact distribution.",
        ],
        code_or_eq=[
            "// Theorem 9.1 — Exact Shortlist Upper Bound (shortlist.cuh)",
            "err = __fmaf_ru(rad.x, norm, __fmul_ru(rad.y, slack * norm));",
            "ub  = __fadd_ru(approx_v, err);   // IEEE-754 round toward +inf",
            "mask = __ballot_sync(FULL_MASK, (r == best_r) || !(ub < floor_v));",
            "if (lane == 0) base = atomicAdd(d_count, __popc(mask));",
        ],
        narration=(
            "Now let's look at the two engines that break the memory-bandwidth and vocabulary walls. "
            "First, Shortlist. Why read two hundred fifty thousand Q8_0 rows of lm_head when ninety-five percent of them mathematically cannot beat the top candidate? "
            "Shortlist screens every row with a compact Q4_K proxy and evaluates a strict Cauchy-Schwarz upper bound using directed-upward PTX rounding, __fmaf_ru and __fadd_ru, "
            "packing survivors with warp ballot sync and popcount atomic compaction completely on the GPU so it never breaks CUDA graph capture. "
            "It skips eighty-five to ninety-seven percent of output-head memory traffic with zero false negatives. "
            "Second, RAD-1 breaks the single-token roofline without a separate draft model by combining prompt n-gram lookup, a 262-thousand-token online Suffix Automaton, and native MTP heads. "
            "A counterfactual EMA scores every source against actual generated tokens, and under Theorem 10.1, greedy output stays bit-identical while stochastic sampling preserves the exact target distribution."
        ),
    ),
    Chapter(
        slug="08_serving_stack",
        chapter_title="Warm Start, Zero Wait, Torque, Convoy & Flywheel",
        tag="CHAPTER 08  |  PRODUCTION SERVING STACK",
        headline="Sub-Millisecond Launches, Keystroke Prefill & Hybrid MoE",
        subtitle="End-to-end systems engineering from interactive CLI to multi-client servers",
        bullets=[
            "Warm Start: 1 GiB RAM + 2 GiB atomic .kwarm disk prefix cache, 256-8192 recurrent grid marks, Warm::aligned(32) CUDA parity, 2x cost gate.",
            "Zero Wait (ahead.rs): Background Condvar thread prefills your prompt while you type—turning an 11s wait into 0.13s.",
            "Torque (graph.rs, batch.rs): Captures 250-400 kernels + dual-stream fork/join into 1 CUgraphExec reading device-resident [pos, ids...].",
            "Convoy (convoy.rs): 5 ms work-gathering coordinator with RAII Seat::away releasing the GPU during slow TCP/SSE socket writes.",
            "Flywheel (experts/mod.rs): Free VRAM LRU ExpertArena + fused W_router^(l) & W_router^(l+1) async side-stream prefetch + bit-exact CPU/GPU Q8K split.",
        ],
        narration=(
            "Around those kernels sits a complete serving stack. "
            "Warm Start caches exact prefixes in one gigabyte of RAM and two gigabytes of atomic .kwarm files on disk, using aligned 32-token boundaries so warm prefill matches cold prefill bit for bit. "
            "Zero Wait prefills your prompt on a background thread while you are still typing in the terminal. "
            "Torque freezes two hundred fifty to four hundred kernels plus dual-stream forks into a single replayable CUDA graph reading dynamic token IDs and positions from GPU memory, cutting over a millisecond of CPU launch overhead per token. "
            "Convoy gathers concurrent HTTP clients into shared weight passes within a five-millisecond window while Seat::away immediately releases the GPU whenever a client stalls on slow network I/O. "
            "And Flywheel turns leftover VRAM into an LRU Mixture-of-Experts cache with fused next-layer router prefetching."
        ),
    ),
    Chapter(
        slug="09_benchmarks_soket",
        chapter_title="Verified Benchmarks vs llama.cpp & Soket AI pragna-1b",
        tag="CHAPTER 09  |  VERIFIED HARDWARE BENCHMARKS",
        headline="5.04x Fast-Apply on L4, 3.46x & -17.5% Power on pragna-1b",
        subtitle="Reproducible side-by-side results on NVIDIA L4, RTX 3050, and Ryzen 7",
        bullets=[
            "NVIDIA L4 24GB (Qwen2.5-7B-Q4_K_M): 270.96 tok/s edit256 (5.04x, edit_identical: yes), 34 ms cold load, 53.63 tok/s tg128.",
            "RTX 3050 + Ryzen 7 (Qwen3-0.6B-Q8_0): 11,804 tok/s CUDA pp512 (+2.2%), 209.70 tok/s CUDA tg128 (+6.5%), 90.61 tok/s CPU edit256 (+37.7%).",
            "LFM3-1.7B-Q4_K_M: +7.0% CUDA tg128 (144.26 tok/s), +11.8% CPU tg128 (18.06 tok/s); CUDA pp512 trails CUTLASS by -5.6% (reported openly).",
            "Soket AI pragna-1b (Indic 69,632-row vocab): Stock llama.cpp crashes on load; swizzle-rt runs raw GGUF on first try, winning 2.59x-3.26x CUDA edit256, 3.46x CPU edit256, +16.5% Q8_0 prefill, and -17.5% lower peak GPU power (61.95 W vs 75.12 W).",
        ],
        metrics=[
            ("5.04x", "L4 Qwen2.5-7B edit256"),
            ("3.46x", "pragna-1b CPU edit256"),
            ("-17.5% W", "61.95 W vs 75.12 W GPU"),
            ("+37.7%", "Qwen3-0.6B CPU edit256"),
        ],
        narration=(
            "Let's look at verified, reproducible numbers against llama.cpp on the exact same GGUF files. "
            "On an NVIDIA L4 running Qwen2.5-7B Q4_K_M, plain decode saturates GDDR6 bandwidth with a thirty-four millisecond cold start, "
            "and RAD-1 hits two hundred seventy tokens per second on edit256—a five-point-zero-four-x speedup with bit-identical output. "
            "On our RTX 3050 laptop and Ryzen 7 workstation, Qwen3-0.6B wins across CUDA prefill at eleven thousand eight hundred tokens per second, CUDA decode at two hundred nine tokens per second, "
            "and CPU speculative edits by thirty-seven point seven percent. "
            "And on Soket AI's Indic model pragna-1b, we uncovered why zero community GGUFs existed: pragna-1b pads its weights to sixty-nine thousand six hundred thirty-two rows while tokenizer.json has sixty-seven thousand nine hundred ninety-one tokens, crashing stock llama.cpp. "
            "Swizzle loaded it cleanly on the first try, delivering up to three-point-four-six-x speedup, sixteen-point-five percent faster Q8_0 prefill, and seventeen-point-five percent lower peak GPU power."
        ),
    ),
    Chapter(
        slug="10_rl_grpo_determinism",
        chapter_title="Unified Inference + Deterministic GRPO RL Rollouts",
        tag="CHAPTER 10  |  INFERENCE + RL INFRASTRUCTURE",
        headline="0.0 Logprob Drift Across Live CUDA GRPO Rollouts",
        subtitle="POST /v1/rl/rollout, POST /v1/receipts/verify, Prometheus /metrics & verl/TRL/OpenRLHF adapter",
        bullets=[
            "Modern RL post-training (GRPO / agentic RL) spends 75%-85% of GPU time in rollout inference, and its #1 bug is train-inference logprob drift.",
            "POST /v1/rl/rollout derives deterministic per-trajectory seeds via BLAKE3, returns exact output_ids, logprobs, trajectory_blake3 & receipts.",
            "Live CUDA Proof (RTX 3050, 16 GRPO trajectories x 2 models = 1,536 tokens, 1-slot vs 4-slot Convoy):",
            "Qwen3-0.6B-Q8_0 (105.99 tok/s) & Soket AI pragna-1b (134.43 tok/s): 0 / 1,536 token mismatches & 0.0 max |Δ logprob|.",
            "Live POST /v1/receipts/verify (rerun=true) -> bit_exact: true + zero-dependency Python GRPORolloutWorker.",
        ],
        metrics=[
            ("0 / 1,536", "Token Mismatches (CUDA)"),
            ("0.000000", "Max |Δ logprob| Drift"),
            ("134.4 tok/s", "pragna-1b GRPO + Logprobs"),
            ("100%", "bit_exact Receipt Replay"),
        ],
        narration=(
            "Finally, here is how Swizzle bridges local inference and modern reinforcement learning. "
            "GRPO and agentic RL post-training spend seventy-five to eighty-five percent of GPU time generating rollouts, "
            "and their number one silent failure mode is numerical drift between rollout generation and logprob evaluation. "
            "We built a native deterministic GRPO rollout endpoint, POST /v1/rl/rollout, a live receipt replay verifier, POST /v1/receipts/verify, "
            "full Prometheus RL telemetry on /metrics, and a zero-dependency Python GRPORolloutWorker that plugs straight into verl, Hugging Face TRL, and OpenRLHF. "
            "In our live CUDA benchmark across both Qwen3-0.6B and Soket AI's pragna-1b—comparing one-slot sequential execution against four-slot parallel Convoy across one thousand five hundred thirty-six generated tokens—"
            "Swizzle achieved zero token mismatches, zero trajectory hash mismatches, and literally zero point zero maximum logprob drift, with one hundred percent bit-exact receipt replay."
        ),
    ),
    Chapter(
        slug="11_outro",
        chapter_title="Summary & Open-Source Call to Action",
        tag="CHAPTER 11  |  OPEN SOURCE & NEXT STEPS",
        headline="Try Swizzle Runtime Today — Apache-2.0 Open Source",
        subtitle="github.com/Swizzle-AI/swizzle-runtime  |  5.6 MB Binary  |  Reproducible Benchmarks",
        bullets=[
            "Every CUDA header, benchmark script, technical report, and RL rollout worker is open source on GitHub.",
            "Run `swizzle-rt bench --compare` or `bash benchmarks/run_rl_bench.sh` on your own GPU or CPU in 60 seconds.",
            "Next on the roadmap: in-place RL LoRA weight hot-reload, Kubernetes Helm + Grafana pack, and 7B+ L4/H100 GRPO benchmarks.",
            "Star the repo, test your own GGUF models, and open an issue if you want to collaborate on Indic, edge, or deterministic RL inference!",
        ],
        code_or_eq=[
            "git clone https://github.com/Swizzle-AI/swizzle-runtime",
            "cargo build --release -p swizzle-cli --bin swizzle-rt",
            "./target/release/swizzle-rt serve model.gguf --port 8080",
            "bash benchmarks/run_rl_bench.sh   # Prove 0.0 logprob drift live",
        ],
        narration=(
            "That is Swizzle Runtime: a five-point-six megabyte pure-Rust inference and deterministic RL rollout engine with zero-padding XOR shared-memory swizzling, "
            "I2F-free Tensor Core accumulators, Cauchy-Schwarz vocabulary pruning, lossless speculative decoding, and cryptographic execution receipts. "
            "Every benchmark command, every CUDA header, and the full technical report are open source at github.com/Swizzle-AI/swizzle-runtime. "
            "Clone the repo, run the benchmarks on your own hardware, and drop a comment if you want a follow-up deep dive where we live-code the 0x4B400000 Tensor Core kernel or the Shortlist PTX pipeline from scratch. "
            "Thanks for watching, and see you in the next one."
        ),
    ),
]


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    if mono:
        candidates = [
            r"C:\Windows\Fonts\CascadiaMono.ttf",
            r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ]
    else:
        candidates = [
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def draw_swizzle_logo(draw: ImageDraw.ImageDraw, x: int, y: int, size: int = 56) -> None:
    draw.rounded_rectangle([x, y, x + size, y + size], radius=8, fill=SWZ_DARK, outline=SWZ_LIME, width=2)
    cell = (size - 16) // 4
    active = {(0, 1), (1, 3), (2, 0), (3, 2)}
    for r in range(4):
        for c in range(4):
            cx = x + 8 + c * cell
            cy = y + 8 + r * cell
            color = SWZ_LIME if (r, c) in active else (27, 59, 43)
            draw.rectangle([cx + 1, cy + 1, cx + cell - 2, cy + cell - 2], fill=color)


def render_slide(ch: Chapter, idx: int, total: int, out_path: Path) -> None:
    img = Image.new("RGB", (W, H), SWZ_INK)
    draw = ImageDraw.Draw(img)

    # Subtle top lime accent bar
    draw.rectangle([0, 0, W, 6], fill=SWZ_LIME)

    # Subtle background grid
    for gx in range(0, W, 96):
        draw.line([(gx, 6), (gx, H)], fill=(10, 26, 19), width=1)
    for gy in range(96, H, 96):
        draw.line([(0, gy), (W, gy)], fill=(10, 26, 19), width=1)

    f_tag = load_font(20, bold=True, mono=True)
    f_title = load_font(48, bold=True)
    f_sub = load_font(26, bold=False)
    f_bullet = load_font(25, bold=False)
    f_code = load_font(22, bold=False, mono=True)
    f_stat_val = load_font(44, bold=True)
    f_stat_lbl = load_font(20, bold=False)
    f_footer = load_font(18, bold=False, mono=True)

    # Header logo + tag pill
    draw_swizzle_logo(draw, 72, 42, 54)
    draw.text((146, 54), ch.tag, font=f_tag, fill=SWZ_LIME)
    draw.text((W - 220, 54), f"{idx + 1:02d} / {total:02d}", font=f_tag, fill=SWZ_MUTED)

    # Headline & subtitle
    draw.text((72, 118), ch.headline, font=f_title, fill=SWZ_BONE)
    draw.text((72, 182), ch.subtitle, font=f_sub, fill=SWZ_MUTED)
    draw.line([(72, 228), (W - 72, 228)], fill=SWZ_BORDER, width=2)

    cur_y = 252

    # Special case: Embedded high-res diagram (Chapter 2 Architecture)
    if ch.embed_image and ch.embed_image.exists():
        for b in ch.bullets:
            draw.ellipse([78, cur_y + 11, 88, cur_y + 21], fill=SWZ_LIME)
            draw.text((104, cur_y), b, font=f_bullet, fill=SWZ_BONE)
            cur_y += 38
        cur_y += 12
        box_w = W - 144
        box_h = H - cur_y - 76
        emb = Image.open(ch.embed_image).convert("RGB")
        emb.thumbnail((box_w - 16, box_h - 16), Image.Resampling.LANCZOS)
        px = 72 + (box_w - emb.width) // 2
        py = cur_y + (box_h - emb.height) // 2
        draw.rounded_rectangle([72, cur_y, 72 + box_w, cur_y + box_h], radius=12, fill=(248, 250, 247), outline=SWZ_LIME, width=2)
        img.paste(emb, (px, py))
    else:
        has_right = bool(ch.code_or_eq)
        left_w = 980 if has_right else (W - 144)
        wrap_chars = 66 if has_right else 112

        # Left bullets card
        bullet_card_h = 520 if ch.metrics else 720
        draw.rounded_rectangle(
            [72, cur_y, 72 + left_w, cur_y + bullet_card_h],
            radius=14,
            fill=SWZ_PANEL,
            outline=SWZ_BORDER,
            width=2,
        )
        draw.rectangle([72, cur_y + 14, 78, cur_y + bullet_card_h - 14], fill=SWZ_LIME)

        by = cur_y + 28
        for b in ch.bullets:
            wrapped = textwrap.wrap(b, width=wrap_chars)
            draw.ellipse([104, by + 11, 114, by + 21], fill=SWZ_LIME)
            for li, line in enumerate(wrapped):
                draw.text((130, by), line, font=f_bullet, fill=SWZ_BONE)
                by += 36
            by += 16

        # Right code / equation card
        if has_right:
            rx = 72 + left_w + 32
            rw = W - 72 - rx
            draw.rounded_rectangle(
                [rx, cur_y, rx + rw, cur_y + bullet_card_h],
                radius=14,
                fill=(9, 22, 16),
                outline=SWZ_OLIVE,
                width=2,
            )
            draw.rounded_rectangle([rx, cur_y, rx + rw, cur_y + 44], radius=14, fill=SWZ_DARK)
            draw.text((rx + 20, cur_y + 10), "CODE / MATH PROOF", font=f_tag, fill=SWZ_LIME)
            cy = cur_y + 66
            for line in ch.code_or_eq:
                color = SWZ_LIME if line.strip().startswith("//") else SWZ_BONE
                if not line:
                    cy += 22
                    continue
                for subline in textwrap.wrap(line, width=54, subsequent_indent="    "):
                    draw.text((rx + 22, cy), subline, font=f_code, fill=color)
                    cy += 34

        # Bottom metric callout cards
        if ch.metrics:
            my = cur_y + bullet_card_h + 28
            mh = 160
            gap = 24
            cw = (W - 144 - gap * (len(ch.metrics) - 1)) // len(ch.metrics)
            for mi, (val, lbl) in enumerate(ch.metrics):
                mx = 72 + mi * (cw + gap)
                draw.rounded_rectangle(
                    [mx, my, mx + cw, my + mh],
                    radius=12,
                    fill=SWZ_DARK,
                    outline=SWZ_LIME if mi == 0 else SWZ_BORDER,
                    width=2,
                )
                draw.text((mx + 24, my + 26), val, font=f_stat_val, fill=SWZ_LIME)
                draw.text((mx + 24, my + 94), lbl, font=f_stat_lbl, fill=SWZ_BONE)

    # Footer
    draw.line([(72, H - 58), (W - 72, H - 58)], fill=SWZ_BORDER, width=1)
    draw.text((72, H - 44), "SWIZZLE RUNTIME (swizzle-rt)  |  github.com/Swizzle-AI/swizzle-runtime", font=f_footer, fill=SWZ_MUTED)
    draw.text((W - 420, H - 44), "BIT-EXACT RUST + CUDA + VULKAN", font=f_footer, fill=SWZ_OLIVE)

    img.save(out_path, "PNG")


async def generate_audio(text: str, out_mp3: Path, voice: str, rate: str) -> None:
    if edge_tts is None:
        raise RuntimeError("edge-tts is not installed. Run: pip install edge-tts")
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await communicate.save(str(out_mp3))


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def fmt_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_yt_time(seconds: float) -> str:
    total = int(seconds)
    m, s = divmod(total, 60)
    return f"{m:02d}:{s:02d}"


def build_chapter_clip(slide_png: Path, audio_mp3: Path, clip_mp4: Path) -> float:
    dur = probe_duration(audio_mp3)
    # 0.4s breathing tail so transitions feel natural
    total_dur = dur + 0.4
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-loop", "1", "-i", str(slide_png),
            "-i", str(audio_mp3),
            "-t", f"{total_dur:.3f}",
            "-vf", "scale=1920:1080,format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", "30",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-shortest",
            str(clip_mp4),
        ],
        check=True,
    )
    return probe_duration(clip_mp4)


def concat_clips(clips: List[Path], final_mp4: Path, tmp_list: Path) -> None:
    lines = [f"file '{c.resolve().as_posix()}'" for c in clips]
    tmp_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(tmp_list),
            "-c", "copy",
            str(final_mp4),
        ],
        check=True,
    )


async def run_pipeline(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    audio_dir = out_dir / "audio"
    slides_dir = out_dir / "slides"
    clips_dir = out_dir / "clips"
    for d in (audio_dir, slides_dir, clips_dir):
        d.mkdir(parents=True, exist_ok=True)

    selected = (
        [int(x.strip()) for x in args.chapters.split(",") if x.strip()]
        if args.chapters
        else list(range(len(CHAPTERS)))
    )

    srt_entries: List[str] = []
    yt_chapters: List[str] = []
    clip_paths: List[Path] = []
    cursor = 0.0
    srt_idx = 1

    for idx in selected:
        ch = CHAPTERS[idx]
        slide_png = slides_dir / f"{ch.slug}.png"
        audio_mp3 = audio_dir / f"{ch.slug}.mp3"
        clip_mp4 = clips_dir / f"{ch.slug}.mp4"

        if not args.audio_only:
            print(f"[SLIDE {idx+1:02d}/{len(CHAPTERS):02d}] Rendering {slide_png.name} ...")
            render_slide(ch, idx, len(CHAPTERS), slide_png)

        if not args.slides_only:
            print(f"[AUDIO {idx+1:02d}/{len(CHAPTERS):02d}] Synthesizing {audio_mp3.name} ({args.voice}) ...")
            await generate_audio(ch.narration, audio_mp3, args.voice, args.rate)

        if not args.audio_only and not args.slides_only:
            print(f"[VIDEO {idx+1:02d}/{len(CHAPTERS):02d}] Encoding {clip_mp4.name} ...")
            clip_dur = build_chapter_clip(slide_png, audio_mp3, clip_mp4)
            clip_paths.append(clip_mp4)

            yt_chapters.append(f"{fmt_yt_time(cursor)} {ch.chapter_title}")
            # Split narration into clean ~2-sentence subtitle cues
            sentences = [s.strip() for s in ch.narration.replace("? ", "?|").replace(". ", ".|").split("|") if s.strip()]
            total_chars = max(1, sum(len(s) for s in sentences))
            sub_t = cursor
            for s in sentences:
                seg = clip_dur * (len(s) / total_chars)
                srt_entries.append(
                    f"{srt_idx}\n{fmt_srt_time(sub_t)} --> {fmt_srt_time(sub_t + seg)}\n{s}\n"
                )
                sub_t += seg
                srt_idx += 1
            cursor += clip_dur

    if clip_paths and not args.audio_only and not args.slides_only:
        final_mp4 = out_dir / "swizzle_runtime_deep_dive.mp4"
        print(f"[STITCH] Building final 1080p video -> {final_mp4} ...")
        concat_clips(clip_paths, final_mp4, out_dir / "concat_list.txt")

        srt_path = out_dir / "swizzle_runtime_deep_dive.srt"
        srt_path.write_text("\n".join(srt_entries), encoding="utf-8")

        chap_path = out_dir / "youtube_chapters.txt"
        chap_path.write_text("\n".join(yt_chapters) + "\n", encoding="utf-8")

        print(f"\nDONE! Built {final_mp4} ({final_mp4.stat().st_size / 1e6:.2f} MB, {fmt_yt_time(cursor)} total)")
        print(f"Subtitles : {srt_path}")
        print(f"Chapters  : {chap_path}")
    else:
        print(f"\nDONE! Outputs saved in {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Swizzle Runtime deep-dive audio clips & 1080p video")
    ap.add_argument("--out-dir", default=str(ROOT / "video_out"), help="Output directory")
    ap.add_argument("--voice", default="en-US-AndrewMultilingualNeural", help="edge-tts neural voice (e.g. en-IN-PrabhatNeural)")
    ap.add_argument("--rate", default="+2%", help="Speech rate adjustment (e.g. +0%, +5%, -5%)")
    ap.add_argument("--audio-only", action="store_true", help="Only generate per-chapter MP3 narration clips")
    ap.add_argument("--slides-only", action="store_true", help="Only render 1920x1080 PNG slides")
    ap.add_argument("--chapters", default="", help="Comma-separated chapter indices to build (default: all 0..11)")
    args = ap.parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()

# llm.asm_arm64 — Qwen3-0.6B inference in pure AArch64 assembly

A pure-AArch64 reimplementation of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)'s
Qwen3-0.6B inference engine: hand-written GNU-as assembly, zero libc, zero
runtime dependencies, **bit-exact with the x86-64 original**. This repository
holds the port (`aarch64/`), the evaluator image (`infra/Dockerfile`, §5) and
the complete evaluation record — notes, gate artifacts, benchmark matrices
and scripts. The port's own history, one commit per experiment, follows
upstream's in `git log`.

**Status: preview release.** Correctness gates G1/G2 pass on five
architectures. The performance gate G5 (≥ 90 % of `llama.cpp`) **fails,
non-blocking** — recorded as measured; see §3. Stage 5 (a bare-metal AArch64
OS) is planned, not built (`notes/07`).

## 1. What is in this repository

| Path | Contents |
|---|---|
| `README.md` | This file |
| `aarch64/` | **The port**: kernels, transformer, engine CLI, thread pool, tests, profiler, `Makefile.aarch64`, `PORTING.md` (18 files; build: §5 or `make -f aarch64/Makefile.aarch64 llm`) |
| `LICENSE` | MIT — upstream © alesha-pro, the AArch64 port © Ignacio Ruiz |
| `docs/upstream-README.md` | The upstream x86-64 project's README, kept for context; its sources are at github.com/alesha-pro/llm.asm |
| `REPORT.md`, `notes/01–06` | Review, security assessment, ARM64 feasibility study, style guide, G5 protocol, G5 assessment |
| `notes/07-stage5-baremetal-a64.md` | Stage 5 plan (bare-metal AArch64 OS): the platform seam, proven on Linux; huge pages measured |
| `PORT-PLAN.md` | The port plan: stages 0–6, gates G1–G7, environments, schedule |
| `golden/` | Gate artifacts and every benchmark matrix (`g5/`, `cobalt/`, `m4/`, `graviton/`), profiles (`prof/`) |
| `scripts/`, `tools/`, `infra/` | Build/gate drivers, benchmark protocol, bootstrap scripts for bare Linux ARM hosts, flamegraph tool, Dockerfiles (`infra/Dockerfile` = evaluator image, §5; `Dockerfile.a64-perf` = full dev/benchmark environment) |
| `cobalt-profiling/` | All Cobalt-100 profiling material (phase profiles, flamegraphs, scheme probe) |
| `golden/` also holds the seam gates (`seam/`), the huge-page A/B (`hp_ab/`) and the paired x86 run (`x86/`) |

**The x86-64 original is not included** — it lives upstream; only its
README is kept here (`docs/upstream-README.md`). The model file
`qwen3-0.6b-q8_0.asmbin` (614 MiB) is not committed to git (exceeds GitHub's
100 MiB limit); generate it locally in ~2 s from HuggingFace `Qwen/Qwen3-0.6B`
using `scripts/export_weights.py` (see §5).

## 2. What was built and proven

Stages 0–2 of `PORT-PLAN.md` are complete:

| Stage | Deliverable | Gate |
|---|---|---|
| 0 | Toolchain (GNU `as`, `.arch armv8.2-a+dotprod+fp16`), x86 golden baseline | passed |
| 1a | Syscalls (asm-generic numbers) + BPE tokenizer | tokenizer bit-exact vs golden |
| 1c | 15 NEON math kernels (`expf`, `sincos`, RoPE, RMSNorm, softmax, SiLU, …) | `expf` 1.38e-7, RMSNorm 2.06e-7, SiLU 6.77e-8 (`golden/stage1c_math_gate.txt`) |
| 1d | Q8_0 SDOT matmul (2× `sdot` per 32-byte block), quantize, dequant | 9.5e-7 (`golden/stage1d_matmul_gate.txt`) |
| 1e | `clone()`+`futex()` thread pool with explicit AArch64 memory ordering | t=1/2/4 identical |
| 1f | Transformer + `.asmbin` loader (format reused byte-for-byte) | end-to-end |
| 2 | `asm-llm` Linux AArch64 CLI (`-m -p -n -t`, `--chat`, `--fast`) | **G2** |

**G2 — cross-architecture exactness — PASSED (2026-11-29).** `FAST_Q8=1`
greedy tokens are identical x86 ↔ AArch64: 9/9 "Hi" at t=1/2/4, 24/24
raw-life, 5× determinism. Three chains flip only at model coin-flip positions
(top-2 gap ≤ 0.27 logit units vs cross-implementation noise ~0.2–0.5; an
exact-math `FAST_Q8=0` control confirms). Gate record with the flip-point
analysis: `golden/g2/G2_GATE.txt`; token chains: `golden/g2/arm_tokens.txt`.
The ARM default kernel's logits are **byte-identical to the m2 oracle** on
Apple M2, Apple M4, Azure Cobalt-100 (Neoverse-N2) and AWS Graviton 5
(Neoverse-V3), at t=1/2/4 — the Graviton `verify_fast.sh` output is committed
(`golden/graviton/host_up{2,3,4}.log`, "t=N logits == oracle"), and the
64-token W1 chains are inside every G5 matrix.

**G1 — kernel parity — PASSED** at the x86 tolerances (`golden/stage1*_*.txt`).

`--fast` (opt-in, never default): a llama-style 4-lane FP accumulator kernel.
Faster on some cores, **not** bit-exact with x86 — it exists for users who do
not need cross-architecture exactness. W1 64-token chains are identical to the
default kernel on every host and thread count measured.

## 3. Performance: G5 = FAIL (non-blocking), recorded as measured

Measured per `notes/05-g5-perf-protocol.md`: same host, same session, paired
per pass, cooled, 10 runs/cell, bootstrap 10 000 resamples over engine and
`llama.cpp` runs. `llama.cpp` pinned at `f6d944f6`, CPU-only, same ISA flags.
**Equal bytes per token for both engines (633.2 MB)** — established by direct
memory-footprint measurement (`notes/06` §12; the earlier 1.2611 bandwidth
factor, which assumed `llama.cpp` streams a second embedding table, was
disproved and is invalid).

| host (µarch) | kernel | t=1 | t=2 | t=4 |
|---|---|---|---|---|
| Apple M2 (container) | default (bit-exact) | 0.710 | 0.891 | 0.811 |
| | `--fast` | 0.765 | **0.906** | 0.816 |
| Apple M4 (container) | default (bit-exact) | 0.774 | **0.932** | 0.879 |
| | `--fast` | 0.786 | **0.934** | 0.868 |
| AWS Graviton 5 / Neoverse-V3 | default (bit-exact) | 0.737 | 0.774 | 0.796 |
| | `--fast` | 0.862 | 0.871 | **0.919** |
| Azure Cobalt-100 / Neoverse-N2 | default (bit-exact) | 0.578 | 0.612 | 0.653 |
| | `--fast` | 0.691 | 0.733 | 0.752 |

*Decode tok/s ratio `asm-llm / llama-bench` on Qwen3-0.6B Q8_0; bold = the
individual cells ≥ 0.90. Criterion ≥ 0.90 at t ∈ {2, 4}: **no host passes**;
confidence intervals and per-pass values in `golden/g5/G5_RESULTS.txt`.*

Reference point — the x86-64 original under the same protocol and
`llama.cpp` pin (VirtualBox VM, i5-8265U, 4 vCPU): **1.298 / 1.074 / 1.048**
at t=1/2/4 (`golden/x86/`, `notes/06` §13). Upstream's single-thread claim
reproduces; at t ≥ 2 that VM does not scale threads (engine t4/t1 = 1.06×),
so those cells are venue-limited.

What the campaign established (all measured, `notes/06`):

- **The design is not what is slow on ARM.** The original kernel, which the
  port reproduces token-for-token (G2), beats `llama.cpp` by 30 %
  single-threaded on x86-64 (§13); as an
  AArch64 default kernel it reaches 58–77 % (t=1). The gap is the AArch64
  instruction stream below, not the Q8-dot approach.
- **The cost is the per-block horizontal reduce, and it is µarch-dependent:**
  12–20 % on N2/V3, ~8 % on M2, ≈0 on the M4 core. `--fast` removes it and
  gains +16–20 % (N2), +12–19 % (V3), +7.8 % at t=1 (M2, bandwidth-bound at
  t≥2), ≈0 (M4). Four bit-exact kernel variants × 6 cooled matrices did not
  move it.
- **Not the cause:** i8mm (no help), SVE (llama.cpp's own SVE build is a no-op
  on V3), dot-chain ILP (zero gain).
- **The bit-exact kernel is instruction-stream-bound:** every matmul streams
  25.3–26.6 GB/s per core at t=1 regardless of tile size (2–82 MB).
- **Huge pages are worth a few percent, not the gap.** With 76 % of the model
  under 2 MiB page-table entries on the M2: +3.1 % / +4.9 % / +2.7 % at
  t=1/2/4 (`notes/07` §7.1, `golden/hp_ab/`). On Linux this needs an opt-in
  `THP=1` build (2 MiB-aligned mappings) and the model on a `huge=always`
  tmpfs — a plain `MADV_HUGEPAGE` does nothing for a file mapping.
- **Memory footprint** (Graviton 5, `-n 4096`): `asm-llm` ≈ 1.06 GiB RSS in a
  static zero-dependency binary vs `llama-bench` ≈ 1.67 GiB (it keeps a
  ~604 MiB private repacked copy of the weights next to the file mapping) —
  the measured basis of the small-board / bare-metal direction.

## 4. Reproduce

```bash
# every statistic in §3, from the committed matrices:
python3 scripts/g5_stats.py golden/g5      arm      --llama golden/g5/llama_bench.csv --bw 1.0
python3 scripts/g5_stats.py golden/m4      m4       --bw 1.0
python3 scripts/g5_stats.py golden/graviton graviton --passes 1 2 3          --bw 1.0
python3 scripts/g5_stats.py golden/cobalt  cobalt2  --bw 1.0
python3 scripts/g5_stats.py golden/x86     x86      --bw 1.0   # the reference row
```

On a new ARM Linux host: `scripts/host_up_linux.sh` brings up the pinned
`llama.cpp` pairing build, exports the model, builds the engine and runs the
gates; then `scripts/g5_host_session.sh` runs the paired session.

## 5. Evaluate in Docker

`infra/Dockerfile` builds the engine and ships nothing else: a **92 kB** image
holding the ~67 kB static ELF (`FROM scratch` — zero libc, zero runtime
dependencies). Building only assembles and links, so it runs natively on an
**x86-64 or ARM64** Docker host — no emulation to build. *Running* needs
ARM64 Linux: Apple Silicon or an ARM cloud host natively; an x86-64 host with
QEMU binfmt (slow — correctness checks, not speed). Both build paths are
verified: the x86-64 cross-build and the ARM64 build produce byte-identical
binaries.

Requires BuildKit: included in Docker Desktop; Homebrew `brew install
docker-buildx`; Debian/Ubuntu `apt install docker-buildx-plugin` (check:
`docker buildx version`).

### Generating `qwen3-0.6b-q8_0.asmbin`

The `.asmbin` weight file (`643,469,504` B / `613.66 MiB`) is generated locally
from the official Apache-2.0 [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
weights (pinned revision `c1899de289a04d12100db370d81485cdf75e47ca`).
`scripts/export_weights.py` requires only `python3` and `numpy` (no PyTorch):

```bash
# 1. Download the 3 required HuggingFace files into models/qwen3-0.6b-bf16/
mkdir -p models/qwen3-0.6b-bf16
BASE_URL="https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca"
curl -fL "$BASE_URL/config.json"       -o models/qwen3-0.6b-bf16/config.json
curl -fL "$BASE_URL/tokenizer.json"    -o models/qwen3-0.6b-bf16/tokenizer.json
curl -fL "$BASE_URL/model.safetensors" -o models/qwen3-0.6b-bf16/model.safetensors

# 2. Export v2 FP16-scale Q8_0 .asmbin (~2 s, requires numpy only)
python3 scripts/export_weights.py \
    --model-dir models/qwen3-0.6b-bf16 \
    --out models/qwen3-0.6b-q8_0.asmbin \
    --max-seq-len 4096 \
    --scale-dtype fp16

# 3. Verify canonical SHA-256
#    Expected: 14dc92c18dfd4182be6627558f716b9e7c5ebf9bc657b0ff700304e5a6502796
sha256sum models/qwen3-0.6b-q8_0.asmbin
```

### Build and run in Docker

```bash
# 1. build, from the repository root (.dockerignore ships only aarch64/ to
#    the builder; with the sources elsewhere add --build-arg SRC=<dir>)
docker build --platform linux/arm64 -t llm-asm-a64 -f infra/Dockerfile .

# 2. run
docker run --rm --platform linux/arm64 -v "$PWD/models:/m:ro" llm-asm-a64 \
    -m /m/qwen3-0.6b-q8_0.asmbin -p "Hi" -n 32 -t 4 --print-tokens
```

Expected: `Hello! How can I assist you today?` and
`GEN_TOKENS:9707,0,2585,646,358,7789,498,3351,30` — the same nine tokens the
x86-64 original produces (G2, §2), on any ARM64 host. `-h` prints the other
flags (`--chat`, `--raw`, `-t`). On an x86-64 host, step 3 needs ARM
user-space emulation once: `docker run --privileged --rm tonistiigi/binfmt
--install arm64`.

The full development/benchmark environment — gates, NumPy reference, the
`llama.cpp` pairing build; Linux arm64 only — is `infra/Dockerfile.a64-perf`.

## 6. Maintainer / contact

Maintained by Ignacio Ruiz. **License:** MIT (`LICENSE`) — upstream © 2026
Alexey Fateev (alesha-pro); the AArch64 port, the evaluator image and the
evaluation record © 2026 Ignacio Ruiz. **Weights:** Qwen3-0.6B, Apache-2.0
(Alibaba) — the `.asmbin` release asset is derived from it. Issues and pull
requests welcome here; the upstream x86-64 project is separate.

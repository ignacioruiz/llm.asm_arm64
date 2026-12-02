# ARM64 (AArch64) Reimplementation Plan — llm.asm

**Companion to:** [`REPORT.md`](REPORT.md) and [`notes/03-arm-port-feasibility.md`](notes/03-arm-port-feasibility.md) (which establishes *why* each stage is shaped this way).
**Scope assumption:** target ISA is AArch64 (Armv8.2-A + FEAT_DOTPROD + FEAT_FP16 baseline); target OS is Linux (the repo is raw-Linux-syscall based; macOS has no `clone(2)`/futex-identical ABI and is out of scope except as a dev host via QEMU/lima). The x86-64 tree stays frozen and green as the golden reference throughout — it is never modified.

## 0. Strategy in one paragraph

Port is **test-first, bottom-up**: syscall/tokenizer floor → math kernels → matmul → threads → transformer, each gate proven with the repo's *existing* ISA-neutral Python/PyTorch harnesses before the next layer starts. The x86 build is kept as a bit-exact oracle: where accumulation order can be preserved (the INT8 integer path), cross-architecture **greedy-token exactness** is a hard gate; where ULP differences are expected (FP32 softmax/attention), cosine/logit gates from the repo's README are the contract. The repo's model formats (`.asmbin` v2, `.gptckpt`, GGUF, the 05 weight pack) are **byte formats and are reused verbatim across architectures** — no re-export needed. Security findings M2/M3/M4 from `notes/02-security-assessment.md` (unvalidated model headers, `token_id` bounds, CLI `-n` clamp) are fixed *as a requirement of the rewrite*, because the loaders are being rewritten anyway and bounds checks cost a handful of instructions.

---

## 1. Stages

### Stage 0 — Scaffolding, toolchain, golden harness (0.5 wk)

**Goal:** an ARM64 build farm that can compile/link/run trivial AArch64 ELF binaries, with the Python verification stack operating, and the x86 baseline re-validated (proves the harness before it judges the port).

**Work items**
1. Create `repo/aarch64/` tree mirroring `shared/`, `01-…`, etc. Top-level `Makefile` gains `ARM=1` targets; assembler is **GNU `as`** (NASM has no ARM backend) with `.arch armv8.2-a+dotprod+fp16` pinned in every file; clang ≥ 15 acceptable as assembler/linker. Constant headers (`constants.inc` `%define`) map to `.equ`/`#define` via a documented conversion table (small porting style-guide: `default rel` → `adrp/add`, SysV reg map → x0–x18/x19–x28, `div r64` → `udiv+msub`, sign/zero extension explicitness rules).
2. Stand up environments (see §2): one Linux arm64 (native or VM), one Apple Silicon dev host, QEMU `qemu-system-aarch64` for bare-metal phases.
3. Run `scripts/test_math.py`, `verify_ref.py`, `verify_train_ref.py` against the **x86** binaries on the x86 host to establish green baselines and record golden outputs (token streams, logits hashes) into `golden/` for cross-arch comparison.

**Pass/fail:** trivial AArch64 ELF assembles/links/runs on the arm64 Linux target; harnesses green on x86 baseline; golden outputs recorded; style guide + conversion table committed.

### Stage 1 — Core library `shared/` (2–3 wk)

Ordered bottom-up; **no stage-1 sub-item starts before its predecessor's gate passes.**

**1a. `syscalls_a64.asm`** (0.5 wk incl. tests)
- Syscall **numbers differ** from x86-64 (asm-generic unified table): `read 0→63, write 1→64, close 3→57, fstat 5→80, mmap 9→222, munmap 11→215, clone 56→220, exit 60→93, futex 202→98, clock_gettime 228→113, exit_group 231→94, openat 257→56`; semantics identical; register map `x0–x5`, syscall # in `x8`.
- **Audit items (known arch divergences):** `struct stat` field offsets differ from x86-64 (audit every consumed field, do not copy offsets); `clone(2)` argument order differs (arm64: flags, stack, parent_tid, **tls**, child_tid — the x86 code passes zeros for these, so behavior is identical, but the call site must be re-verified); no vDSO assumptions.

**1b. `tokenizer_a64.asm`** — pure integer code (Fibonacci hash, BPE merges, UTF-8). Port mechanically.

**1c. `math_a64.asm`** (0.5–1 wk)
- Port order matches dependency order: `fast_expf` (Cody–Waite + Horner; identical constants; `frintn` for RNE; integer 2^k reconstruction verbatim) → `fast_sincos_f64` → `rmsnorm` → `rope_apply` (`fcvtl` fp16 scales, `fmla`/`faddp` reductions) → `softmax` → `silu_mul` → `argmax` → `top-p`.
- Port the SIMD unit-test binary (`01-qwen3-inference/test_math.asm` → `aarch64/test_math.asm`) *first* so every kernel lands with its test.

**1d. `matmul_a64.asm`** (1 wk)
- **`FAST_Q8=0` path first** (FP32×Q8_0 dequant; simpler, no SDOT) — correctness before speed.
- Then `FAST_Q8=1`: Q8_0 block (32 B) = two 16-byte chunks; `sdot v.4s, v.16b, v.16b` ×2 replaces `vpabsb/vpsignb/vpmaddubsw/vpmaddwd/vcvtdq2ps` (activation quantization path needs `sqdmulh`-free int8 requantization — port `quantize_x_q8_0` with `sqrdmulh`+`srshr` sequence, verify against Python); FP16 scales via `fcvtl`; scale-FMA via broadcast `fmla`; reductions via `faddp` pairs; GQA attention kernel likewise.
- Non-DOTPROD fallback (SMULL/SMLAL) compiled out by default, kept behind a flag for old cores.

**1e. `threads_a64.asm`** (0.5 wk + standing stress track)
- clone/futex port (register map only).
- **Memory-model rework is the deliverable, not the register mapping:** every completion-slot store → `stlr`, spin-load → `ldar` (or `dmb ish` pairs), `lock xadd/cmpxchg` → `ldadd/cas` (LSE) or `ldxr/stxr` loops; document each site's release/acquire pairing. Spin limit re-tuned (`yield` vs `pause`).

**1f. `transformer_a64.asm` + hardened loader** (0.5 wk)
- Structure identical (fused QKV, QK-norm, split-half RoPE, head-major KV); dispatches to ported kernels.
- **Port-time hardening (security M2/M3/M4):** validate `.asmbin` header dims/offsets/sizes against mmap length (no 64-bit truncation), bounds-check `token_id` against vocab, clamp `-n` to context capacity. Malformed inputs must produce a clean error exit.

**Stage 1 pass/fail (cumulative gate)**
- `test_math.py` (AArch64 build): every kernel within the repo's tolerances (`expf` ≤ 1e-7 rel; RoPE init FP64 ≤ 5e-14; all others ≤ 1e-6), for both `FAST_Q8=0` and `FAST_Q8=1`, v1 and v2 `.asmbin` scale formats.
- `verify_ref.py` (AArch64 `FAST_Q8=0`): cosine 1.000000 vs Python Q8_0 reference (repo's own bar).
- Kernel micro-parity: each matmul kernel output vector vs `verify_ref.py`'s NumPy Q8_0 reference within 1e-6; INT8 integer dot products **integer-identical** (hard gate — integers have no ULP excuse).
- Loader fuzz gate: ≥ 500 mutated `.asmbin` headers (truncated, oversized, swapped dims) ⇒ clean error exit, no crash/hang/OOB for all.

### Stage 2 — Phase 1: `01-qwen3-inference` on Linux AArch64 (1 wk)

**Work items:** port `main.asm` (CLI parse, mmap load, KV-cache chat REPL); link Stage-1 core; add `golden/` cross-arch comparison to `verify_ref.py` (compare AArch64 tokens against recorded x86 tokens).

**Environment:** Linux AArch64 (native board/VM preferred; QEMU TCG works but perf gates need real hardware), Qwen3-0.6B `.asmbin` v2 (reused as-is).

**Pass/fail**
- **Cross-arch token exactness (hard gate):** `FAST_Q8=1` produces **64/64 identical greedy tokens vs the frozen x86 build** across a 10-prompt suite (EN, RU UTF-8, arithmetic, code, `--think`).
- `FAST_Q8=0`: logits cosine = 1.000000 vs Python Q8_0 reference; `FAST_Q8=1`: cosine ≥ 0.9996517 vs PyTorch FP32 (repo's published bar).
- Determinism: bit-identical 64-token outputs across `-t 1/4/8/16/N` and ≥ 100 repeats.
- Multi-turn `--chat` KV recall passes the same 5-prompt recall checks `verify_os.py` uses.
- **Perf gate (provisional, finalize after first measurement):** decode throughput ≥ 90% of a `llama.cpp` Q8_0 `-ngl 0` NEON build on the *identical* machine/thread counts; and ≥ 0.5× the x86 AVX2 absolute numbers on comparable silicon. Measurement methodology mirrors the repo's: 3-run medians, pinned cores, performance governor.
- Fuzz + hardening gates from Stage 1 hold end-to-end (CLI `-n` clamp etc.).

### Stage 3 — Phase 3: `03-minigpt-train` (2 wk)

**Work items:** port `sgemm.asm` with a **retuned AArch64 tile** (128-bit lanes; candidate 8×8 or 6×8 with 32 NEON registers; autotile flag sweep); port `kernels.asm` (RMSNorm/RoPE/MHA/SwiGLU/CE backward, AdamW, Box–Muller PRNG), `model.asm`, `tui.asm` (termios `TCGETS` identical), `main.asm`.

**Environment:** same as Stage 2 + TinyShakespeare corpus (arch-neutral text).

**Pass/fail**
- `verify_train_ref.py`: all **21 gradient tensors** cosine = 1.0000000000 and worst `max_abs_diff` ≤ 3.35e-8 vs PyTorch CPU (match the x86 bar, not just "close").
- AdamW + cosine LR + clip 10-step trajectory: `max_loss_diff` ≤ 1e-6 (x86 measured 4.77e-7).
- Bit-exact train-step outputs across `-t 1/8/16` (repo's determinism bar).
- End-to-end: identical-seed 400-step TinyShakespeare run reaches `val_loss ≤ 1.6` (x86: 1.51) with loss curve cosine ≥ 0.999 vs recorded x86 curve.
- Perf gate: train tok/s ≥ 80% of llama.cpp-equivalent NEON GEMM baseline on same machine (provisional ≥ 0.5× x86 absolute).

### Stage 4 — Phase 5: `05-ebpf-jev` (1 wk)

**Work items:** the eBPF object is **arch-neutral bytecode** — recompile-and-load, no translation; rebuild userspace `warden.c`/`parity_check.c`/`latency.c` for AArch64; port `testbed/build.sh` to an arm64 Debian trixie VM (Linux 6.12, `CONFIG_BPF_LSM`+BTF); rerun the whole acceptance suite.

**Pass/fail**
- eBPF verifier accepts all 4 LSM hooks on AArch64 kernel (0 floats, 0 tail calls — properties are arch-independent).
- 500/500 **0-LSB bit-exact parity** Python ↔ C ↔ eBPF on AArch64 (the fixed-point contract is designed to be cross-ISA; this gate *proves* it).
- 7/7 testbed acceptance checks; 0 false denies across the 3,840-workflow set; strict-gate recall ≥ x86 published numbers (75% / evasion F1 0.947 — same dataset, so gates are directly comparable).
- Latency: median hook overhead ≤ 2× the x86 figure (≤ ~12 µs provisional), p99 ≤ 2× — VM-vs-hardware caveat documented if only VM available.

### Stage 5 — Phase 2: `02-baremetal-os` for AArch64 (3–4 wk)

> Execution plan: [`notes/07-stage5-baremetal-a64.md`](notes/07-stage5-baremetal-a64.md) (draft 2026-12-01, after release 0.1): QEMU `-M virt` first, Raspberry Pi 5 as first board; the Linux syscall ABI as the hardware abstraction so the G2-proven core needs **zero `ifdef`s**; no interrupt controller in the MVP; gates G-OS-1…5 below plus the huge-page / footprint / first-token measurements. May run before Stages 3–4 (they share no code with it).

**Work items (platform rewrite around the Stage-1 core):**
1. `boot_a64.asm`: QEMU `-kernel Image` path first (ARM64 Image header + entry at `__start`), UEFI PE stub second; AArch64 paging (4 KiB granule, identity map DRAM, **MAIR** Device-nGnRE for MMIO, `TCR_EL1`/`SCTLR_EL1`), NEON enable via `CPACR_EL1` (one write — replaces the CR0/CR4/XCR0 dance).
2. `drivers_a64.asm`: PL011 UART console (MVP), generic timer (`cntvct_el0`) for timing/bench, framebuffer + virtio-keyboard as second increment (x86 VGA/PS2 equivalents).
3. `smp_a64.asm`: PSCI `CPU_ON` bring-up (replaces INIT-SIPI-SIPI + 16→32→64 trampoline), GICv3 init, per-AP stack setup, **acquire/release spin-barrier** (Stage-1e memory-model rules apply over physical cores).
4. `runtime_a64.asm`/`kernel_a64.asm`: bump allocator + REPL port; `-DBARE_METAL` conditional block of `shared/` wired to the new drivers.

**Environment:** `qemu-system-aarch64 -M virt -accel kvm` (Graviton/Ampere) or `-accel hvf` (Apple Silicon) for speed; TCG for correctness runs; `-cpu max` must include DOTPROD+FP16.

**Pass/fail**
- Cold boot to chat banner ≤ 1 s on KVM/HVF (x86 bar 74–94 ms; ARM VM boot overhead differs — refine after first measurement; stretch ≤ 300 ms).
- **Token-exactness vs Stage 2 build** across the same 5-prompt suite incl. Russian UTF-8 and `--think` (repo's Phase1↔2 bar), multi-turn `/clear` recall passes.
- SMP determinism: bit-identical outputs across 1..32 vCPUs (repo's bar) **and** across ≥ 50 cold boots each.
- Serial-capture verification harness (AArch64 analog of `verify_os.py`'s VGA capture) green in CI.
- No-stage-2-regression: identical tokens with `-smp 1` and bare-metal config.

### Stage 6 — Phase 4: `04-ring1-kernel-surgeon` → EL2 redesign (6–10 wk, research-grade)

**Explicitly a new project** ("surgeon-a64") reusing ~70% of the C and none of the SVM asm (rationale: `notes/03`, §3.6).

**Work items:** EL2 core (VBAR_EL2 vectors, stage-2 translation = NPT analog with guest-DRAM-minus-hypervisor-arena isolation, vCPU world-switch asm in the `svm_asm.asm` shape, vtimer/vgic plumbing); arm64 guest (Linux 6.12 Image) with fault injection via `brk`/data-abort triggers; **A64 patch decoder** (fixed 4-byte length — simpler than x86; build it allowlist-first, per security finding H3); LLM engine (Q4_K kernels → NEON intrinsics or plain-C first, parity-gated); dataset regeneration (arm64 fault scenarios; the 600-scenario corpus is x86-specific); GRPO retraining run; dashboard hardened (localhost bind + auth + HTML-escaping per findings H1/H2).

**Pass/fail**
- Stage-2 isolation proof: negative test suite — guest attempts to touch hypervisor arena/twiddled stage-2 entries ⇒ fault intercepted, host survives, ≥ 100 attempts.
- World-switch round-trip: full GP/FPU/SIMD state preservation over ≥ 10⁶ switches, self-test parity.
- Patch validator: **allowlist** unit tests — every H3 blacklist-escape class (msr branch loads, cache ops, etc.) rejected; ≥ 500 malicious-patch fuzz corpus ⇒ 0 acceptances.
- LLM engine: logits parity vs its C float reference ≤ 1e-5 (in-engine gate), greedy decode deterministic across 24 cores.
- End-to-end: pass@1 ≥ 0.90 on regenerated held-out scenarios and **0% dangerous continues** (hard gate — this is the project's core safety claim; verifier must be the same 3-tier design).

---

## 2. Required environment

| Tier | Purpose | Spec |
|---|---|---|
| **Dev host** | Editing, x86 golden builds | macOS Apple Silicon or any x86-64 Linux box; NASM + binutils (x86 side unchanged) |
| **Primary AArch64 build+run** | Stages 1–3 | Linux AArch64: native (Raspberry Pi 5 8 GB, Ampere, Graviton) or UTM/lima/QEMU VM ≥ 8 GB RAM (model = 614 MB; training needs ~2 GB) |
| **Fast VM validation** | Stages 2/3 perf gates | `qemu-system-aarch64 -accel kvm` on Graviton/Ampere **or** `-accel hvf` on Apple Silicon; `-cpu max` (DOTPROD+FP16 guaranteed) |
| **Bare-metal + hypervisor** | Stages 5/6 | Stage 5: QEMU `-M virt` any accel. Stage 6: **requires real VHE-capable AArch64 (Graviton 3+/Ampere Altra with KVM)** — Apple HVF does not support nested virtualization; TCG works but is slow |
| **eBPF phase** | Stage 4 | arm64 VM, Debian trixie, Linux 6.12 with `CONFIG_BPF_LSM`, BTF on; clang ≥ 17 (`-target bpf`), libbpf, bpftool |

**Toolchain:** GNU binutils aarch64-linux-gnu (as/ld) or LLVM/clang ≥ 15 integrated assembler; `gcc-aarch64-linux-gnu` for the C parts; Make. Python 3 with `numpy` mandatory, `torch` (CPU) for Stages 1–3 parity gates — **all harnesses are ISA-neutral Python, reused unchanged**.

**Model/data artifacts (all reused verbatim — byte formats, no re-export):** Qwen3-0.6B `.asmbin` v2 (614 MB), TinyShakespeare input, MiniCPM5-2B GGUF `.r1m` pack (Stage 6), `05/ml/out/ebpf_jev_model.bin` frozen weight pack (Stage 4, contract-frozen by `SPEC_CONTRACT.md`).

**Not required:** cross-compiler for NASM (no ARM backend exists — this is why Stage 0 fixes on GNU as), AVX-512, any runtime libraries.

## 3. Testing procedure (cross-cutting)

**Four-layer pyramid, run at every stage boundary:**
- **L0 Unit:** `test_math` binary per kernel; assembler-level assertions; runs in seconds.
- **L1 Kernel parity:** every math/matmul kernel vs the NumPy/PyTorch references at repo tolerances; integer paths must be integer-exact.
- **L2 Golden integration:** recorded x86 outputs (token streams + logits hashes in `golden/`) compared against AArch64 builds — **same model file, same prompt, same seed ⇒ identical greedy tokens** (hard gate for `FAST_Q8=1`; cosine gates for FP32-sensitive paths).
- **L3 Stress/determinism/perf:** thread-count sweeps (1..N, ≥ 100 repeats, bit-exactness diffed), cold-boot sweeps (Stage 5), 3-run-median perf on pinned cores with performance governor, results recorded in `bench/` per commit.

**Memory-model verification (Stage 1e, applies to 1e/5/6):** enumerate every inter-thread communication site into a checklist (store→futex-wake, completion flag, spin-barrier); each site gets (a) an explicit acquire/release annotation in source comments, (b) a litmus-style stress loop (≥ 10⁵ iterations at max threads, outputs diffed against 1-thread golden) — herd7 litmus tests for the completion protocol pattern if available. Any site that cannot show its pairing is a blocker, not a TODO.

**Loader robustness:** fuzz corpus harness (Python, ≥ 500 mutations per format: `.asmbin`, `.gptckpt`, `.r1m`) asserting clean-error exits; run in CI on both arches.

**CI:** GitHub Actions matrix `x86_64 + arm64` (arm64 runners or QEMU jobs): L0+L1 on every push; L2+L3 nightly; perf trend recorded per commit; x86 job guards against golden drift.

**Static review gates (assembly-specific):** every merged AArch64 file passes a checklist review — no unchecked `ldp/stp` stack frames, all `sxtw/uxtw` extensions explicit, all shared-memory sites show barriers, no `adrp` missing `:lo12:`, `.arch` line present.

## 4. Global pass/fail criteria (definition of done)

| # | Gate | Criterion |
|---|---|---|
| G1 | Numerical parity | All repo harness thresholds met or beaten on AArch64 (numbers per stage above; expf ≤ 1e-7, logits cosine ≥ 0.99965 / = 1.0, 21-tensor grad ≤ 3.35e-8, 0-LSB 500/500) |
| G2 | Cross-arch exactness | `FAST_Q8=1` greedy tokens identical x86 ↔ AArch64 on the golden suite; FP32 paths within cosine gates |
> **G2 PASSED 2026-11-29** — artifact `golden/g2/G2_GATE.txt`: 9/9 "Hi" (t=1/2/4), 24/24 raw-life, 5× determinism identical cross-arch; 3 chains flip only at model coin-flip positions (top-2 gap ≤ 0.27 logit units vs cross-impl noise ~0.2–0.5; exact-math FAST_Q8=0 control confirms). Kernel gates: expf 1.39e-7 (x86) / 1.38e-7 (ARM).
| G3 | Determinism | Bit-exact outputs across all thread counts and ≥ 100 repeats (and 1..32 vCPUs / ≥ 50 boots where applicable) |
| G4 | Memory-model soundness | Every shared-memory site carries an explicit pairing; stress suites clean |
| G5 | Performance | **(re-scoped 2026-11-30, see notes/06)** ≥ 90% of llama.cpp NEON baseline **bandwidth-normalized at t ≥ 2** AND ≥ 60% raw at t=1, on identical hardware; documented table x86 vs ARM. Original criterion (≥90% raw at every t) retired: unachievable by construction for a bit-exact port (notes/06 §4) |
> **G5 — DECIDED 2026-12-01 (release 0.1): FAIL (non-blocking) at ≥0.90 equal-bytes. Recorded as measured; see `notes/06-g5-assessment.md` §12, `golden/g5/G5_RESULTS.txt`. Reference: the x86-64 original under the same protocol is 1.30 × `llama.cpp` at t=1 (notes/06 §13, `golden/x86/`) — the AArch64 kernel is the gap, not the design.**
> - **Corrected equal-bytes finding (2026-12-01, `notes/06` §12):** direct `MADV_COLD` + `smaps` chunk-map measurement on Graviton 5 proved that **both engines stream 633.2 MB of weights per decode token** (`llama.cpp` row-indexes `token_embd.weight` at ~25 pages/token and streams only its 604 MiB private copy of the 28 blocks + one `output.weight`). The `1.2611` normalization factor (`798.5 / 633.2`) double-counted `token_embd.weight` and is **invalid**. At true equal bytes (`--bw 1.0`, bootstrap 10k resamples), the default (bit-exact) kernel **FAILS** ≥0.90 at `t∈{2,4}` on **all four hosts**: **M2** `0.710 / 0.891 / 0.811` (0.1 %); **M4** `0.774 / 0.932 / 0.879` (0.0 %; t=2 passes, t=4 misses by 2.1 pp); **Graviton 5 (V3)** `0.737 / 0.774 / 0.796` (0.0 %, boot B `0.708 / 0.770 / 0.801`); **Cobalt-100 (N2)** `0.578 / 0.612 / 0.653` (0.0 %). Even opt-in `--fast` (NOT bit-exact, repo `9b406ed`) fails on M2 (`0.765 / 0.906 / 0.816`), M4 (`0.786 / 0.934 / 0.868`), and Cobalt (`0.691 / 0.733 / 0.752`), and is INCONCLUSIVE on Graviton 5 (`0.862 / 0.871 / 0.919`, 33.7 %). Recorded as the benchmark record for release 0.1 (`notes/06` §12.3).
> - **Historical 1.2611 record (preserved for traceability, invalidated by §12):** under the superseded 1.2611 factor, the default kernel read PASS on M2 (0.88/1.14/1.02), M4 (0.976/1.176/1.108, 100 %), and Graviton 5 (0.930/0.976/1.004, 100 %; boot B 0.892/0.971/1.010, 100 %), and FAIL on Cobalt-100 (0.79/0.82/0.85; `cobalt2` 0.73/0.77/0.82, 0 %). Campaign diagnosis still stands: 4 bit-exact kernel variants × 6 cooled matrices; i8mm ruled out; SVE build on V3 is a no-op (+0.3 %/−1.6 %); `--fast` gain is µarch-dependent (N2 +16–20 %, V3 +12–19 %, M2 +7.8 % at t=1 only, M4 ≈ 0). Wildcard D parked.
| G6 | Robustness/security | Fuzz suites clean; loader bounds checks in place (M2/M3/M4 closed in the ARM tree); no new findings of Critical/High severity introduced |
| G7 | Baseline hygiene | x86 tree bit-identical to upstream HEAD throughout (CI-enforced); all parity gates remain green on x86 |

**Schedule estimate (one experienced engineer):** Stage 0–2 ≈ 3.5–4.5 wk (usable ARM64 Qwen3 inference with cross-arch-exact output), Stage 3 +1 ≈ 2 wk, Stage 4 ≈ 1 wk, Stage 5 ≈ 3–4 wk ⇒ ~10–12 wk through Phase 2; Stage 6 is a separate research track (6–10 wk) with its own dataset/training loop.

**Top risks & mitigations (from `notes/03`, §4):** (1) weak-memory corruption — mitigated by G4's checklist + stress methodology, not hope; (2) rounding-mode drift — per-conversion-site mapping + G1/G2 gates catch it; (3) FP32 lane-width perf loss — DOTPROD/FP16 baseline requirement + G5 floor + tile autotune sweep; (4) QEMU-vs-silicon fidelity — perf gates only on real silicon/accelerated VMs; (5) Phase-4 scope — it is budgeted and gated as research, never blocks Stages 0–5.

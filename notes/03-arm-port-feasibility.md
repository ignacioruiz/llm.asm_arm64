# ARM64 (AArch64) Port Feasibility Assessment — llm.asm

*Author: expert code review (own analysis of the source). Companion documents: `01-structure-analysis.md`, `02-security-assessment.md`.*

## 1. Verdict (summary)

**Yes — a port to ARM64 assembly is feasible, and the codebase is unusually well-suited to it, but it is a *rewrite of the SIMD kernels and platform layers*, not a translation.** Rough effort by component:

| Component | Feasibility | Effort | What carries over |
|---|---|---|---|
| `shared/math.asm` (expf, sincos, RMSNorm, RoPE, softmax, SiLU) | **High** | Medium (mechanical) | Algorithms, constants, test vectors |
| `shared/matmul.asm` (Q8_0 INT8 GEMV/GEMM) | **High** | Medium–High | Data layout; 1:1 instruction mapping exists |
| `shared/tokenizer.asm` (BPE, UTF-8, hash) | **Trivial** | Days | ~Everything (pure integer code) |
| `shared/syscalls.asm` | **High** | Small | Same syscall numbers on arm64 Linux |
| `shared/threads.asm` (clone/futex pool) | **High with one real hazard** | Small + memory-model audit | clone(2)/futex(2) semantics |
| `shared/transformer.asm` (28-layer forward) | **High** | Medium | Structure identical; dispatches to math/matmul |
| `01-qwen3-inference` | **High** | Medium | Model loader, CLI, chat loop |
| `03-minigpt-train` (SGEMM + AdamW + TUI) | **High** | Medium–High | Same as above; SGEMM tile must be retuned |
| `02-baremetal-os` | **Medium** | High (platform rewrite) | Kernel logic; boot/drivers/SMP rewritten |
| `04-ring1-kernel-surgeon` (AMD SVM hypervisor) | **Low as a "port"; High as a redesign** | Very high | LLM engine, verifier *concept* |
| `05-ebpf-jev` | **High — nearly zero asm work** | Small | Everything (BPF ISA is arch-neutral) |

The single most important strategic fact: **the repo already factors its code into a portable computation core (`shared/`) and replaceable platform glue** (`-DBARE_METAL` swapping syscall-backed mmap/threads for physical-memory drivers, per `README.md:225`). That factorization is exactly what an ARM port needs, and it means the same `math.asm`/`matmul.asm`/`transformer.asm`/`tokenizer.asm` sources, once translated, serve phases 1, 2, and 3 on ARM.

## 2. What the instruction census shows

Across the ~16.6 K lines of assembly, the mnemonic histogram is dominated by portable scalar integer code (`mov` 3379, `call` 870, `lea` 645, `cmp` 529, `add` 455, branches ~1500…). The ISA-specific surface is bounded and enumerable:

- **AVX packed FP32**: `vmulps/vaddps/vsubps/vdivps/vmaxps/vminps/vandps/vhaddps/vshufps/vpermilps/vpermd/vinsertf128/vextractf128` + `vfmadd231ps/vfmadd213ps/vfnmadd231ps`.
- **AVX scalar FP** (float32 and float64): `vmovss/vaddss/vmulss/vdivss/vsqrtss/vmaxss…` and the `.sd` set — used for RoPE FP64 and per-lane scalar work.
- **Conversions**: `vcvtsi2sd/vcvtss2sd/vcvtsd2ss/vcvttsd2si/vcvtps2dq/vcvtdq2ps/vcvtph2ps` (F16C), plus `vroundps`.
- **INT8 Q8_0 dot-product set**: `vpabsb, vpsignb, vpmovsxbd, vpmaddubsw, vpmaddwd, vpbroadcastb/w/d, vpackssdw, vpmaxsb` (shared/matmul.asm:330–414 is the canonical block).
- **Platform**: `syscall` (25 sites, 12 fixed numbers), `lock` (14), `pause`, `cpuid`, `rdtsc`, `rdmsr/wrmsr`, `xgetbv/xsetbv`, `in/out`, `cli/sti/hlt`, `lgdt/lidt`, `far jmp`, `rep stosd/movsb`, and the SVM set `vmrun/vmload/vmsave/clgi/stgi` (04-ring1-kernel-surgeon/hv/svm_asm.asm:20–66), plus CR0/CR4/CR3 direct moves.
- **Notably absent**: no x87 arithmetic (no `fld/fmul/fistp`), no AVX-512, no mask registers, no `cmov`, no self-modifying code, no segment-register games (fs/gs TLS) in the compute path. `vzeroupper` is used only as an ABI hygiene point.

This is a *narrow* ISA dependency profile — far smaller than a typical hand-written x86 codebase of this size.

## 3. Per-layer mapping (the actual translation work)

### 3.1 Scalar integer code (majority of lines)
ARM64 has a strictly richer and more orthogonal register file (x0–x30 vs. 14 usable GPRs), so **register pressure that forced x86 spills disappears**. Mechanical changes:

- `rdi rsi rdx rcx r8 r9` (SysV) → `x0–x5`; callee-saved set differs (rbx/r12–r15/rbp → x19–x28); return `rax` → `x0`.
- `imul rax, rbx` → `mul`; 128-bit÷64-bit `div` sites → `udiv` + `msub` (no combined quotient/remainder; check the few `div r…` sites — most divisions in this codebase are by constants or per-element).
- `movzx/movsx` → `ldrb/ldrsb/ldrh/ldrsw` + `uxtw/sxtw` shifts; sign/zero-extension is *explicit* in A64 — a class of silent bugs if missed.
- RIP-relative `lea rax, [rel sym]` (`default rel`) → `adrp x0, sym; add x0, x0, :lo12:sym`.
- Stack: x86-64 SysV has a red zone and 16-byte alignment; A64 has no red zone and 16-byte SP alignment enforced in hardware. All `sub rsp, N` frames need auditing (several functions push odd counts and rely on red zone — e.g. leaf `read_msr` at svm_asm.asm:77–83 is fine, but userspace frames using `[rsp±8]` after calls must be re-laid-out).
- Assembler: NASM cannot emit AArch64. Move to GNU `as` (GAS) or keep NASM for the x86 baseline and write the ARM tree in GAS/`clang -integrated-as`. Macro libraries (`%macro`/`%define`) translate to `.macro`/`.equ` with modest effort. The repo's `.inc` constant headers port as-is textually.

### 3.2 Packed FP kernels (`math.asm`, `sgemm.asm`, `kernels.asm`)
Every algorithm is portable; every kernel needs a width retune because **NEON is 128-bit (4×FP32 lanes) vs AVX2 256-bit (8×FP32 lanes)**:

| x86 | AArch64 NEON (AdvSIMD) | Notes |
|---|---|---|
| `vfmadd231ps ymm` | `fmla v.4s` | FMA with same operand order semantics; accumulate aliasing OK |
| `vaddps/vmulps/vsubps` | `fadd/fmul/fsub v.4s` | direct |
| `vdivps/vdivss/vdivsd` | `fdiv` | available in all cases used |
| `vhaddps` (horizontal) | `faddp` (pairwise) | two `faddp` replace the 128→64 reduction pattern at matmul.asm:349–352 |
| `vroundps ymm, 0` (RNE) | `frintn` (round-to-nearest-even) | direct semantic match |
| `vmaxps/vminps` | `fmax/fmin` | note NEON IEEE-mode caveats (`fmaxnm` for NaN-propagating semantics) — audit NaN paths in softmax |
| `vandps/vxorps` on FP regs | `and v.16b / eor v.16b` | direct |
| `vcvtph2ps` | `fcvtl v.4s, v.4h` | requires Armv8.2-A FEAT_FP16 (Apple M1+, Neoverse V1+, Cortex-X/A710+ — effectively universal on modern targets) |
| `vcvtps2dq/vcvtdq2ps` | `fcvtzs/fcvtzs` or `fcvtns` + `scvtf` | watch rounding mode: `vcvtps2dq` is *positive-round-current-MXCSR*; pick `fcvtns`/`fcvtms` per call site |
| IEEE 2^k via `(k+127)<<23` (math.asm expf) | same integer trick on the vector: `add v.4s #127; shl` + `mov v.s[i]` reinterpret | identical bit-level algorithm ports verbatim |
| `vpmaddubsw` (u8×s8→s16) | **no single-instruction equivalent** | see §3.3 |
| `vpermilps/vshufps/vpermd` | `tbl/tbx/zip/uzp/trn/ins` | emulatable in 1–3 insns |
| `vinsertf128/vextractf128` | `ins`/`uzp1` or restructure to pure 128-bit | the x86 code frequently does 2×128-bit lanes for broadcast-scaling (matmul.asm:316–320); on NEON this collapses — NEON *only* has 128-bit lanes, so the "build ymm from two xmm" dance disappears |

The expf/sincos implementations are **textbook portable**: Cody–Waite two-constant reduction + degree-6 Horner (`vfmadd213ps` chains, math.asm:34–86) → `fmsub/fmla` chains on NEON with identical constants → identical ~2e-7 relative error, so the repo's parity harnesses (`scripts/test_math.py`, `verify_ref.py`, 1e-7 tolerances) can be re-run verbatim to validate the port. This is a major de-risking asset: **the project ships its own numerical acceptance tests.**

### 3.3 The Q8_0 INT8 kernel — the performance-critical heart
The canonical inner block (matmul.asm:330–341, 402–414):

```
vpabsb / vpsignb / vpmaddubsw / vpmaddwd / vcvtdq2ps / vbroadcastss / vfmadd231ps
```

Two target classes:

**a) Armv8.2-A+ with FEAT_DOTPROD (SDOT/UDOT) — Apple M-series, Neoverse N2/V2, Cortex-A78+**:
- `udot v.4s, v.16b, v.16b` performs the 4-way signed×(as-signed) dot product directly. The x86 code splits sign via `vpabsb+vpsignb` (because `vpmaddubsw` is unsigned×signed); on ARM the standard llama.cpp NEON path instead widens both operands to s8 and uses `smlal/smlal2` chains, **or** with FEAT_DOTPROD uses two `sdot` per 32-byte Q8_0 block. Net: the 5-instruction x86 micro-kernel becomes ~3–4 NEON instructions over two 16-byte chunks, and the FP16-scale multiply-accumulate becomes `fcvtl` + broadcast `fmla`. **Per-block efficiency is at least as good as AVX2, and often better on Apple silicon (4 FP pipes).**
- Q8_0's 32-byte block granularity is width-agnostic — the data format ports untouched, so the `.asmbin` model files are directly reusable.

**b) Baseline Armv8-A without DOTPROD**: widening-multiply sequence (`smull`/`smlal` + `addp`), roughly 2× the instruction count of the SDOT path — functional, slower, still viable.

The 6×16 register-blocked FP32 SGEMM tile (03-minigpt-train/sgemm.asm) must be retuned: with 128-bit lanes, 6×16 accumulators = 24 vector registers — exactly fits ARM64's 32 NEON registers, but the 16-wide K-strip needs reblocking (e.g. 8×8 or 6×8 tiles ×2 K-halves, or 8×12). NEON's 32 vector registers (vs 16 ymm) actually *help* tile design here.

### 3.4 Threading (`threads.asm`) — one genuine correctness hazard
- **Syscall semantics are identical on arm64 Linux, but the numbers are NOT**: AArch64 uses the unified asm-generic table — the repo's twelve calls map: `read 0→63, write 1→64, close 3→57, fstat 5→80, mmap 9→222, munmap 11→215, clone 56→220, exit 60→93, futex 202→98, clock_gettime 228→113, exit_group 231→94, openat 257→56`. clone-flag set `CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD` is arch-independent; on arm64 `clone(2)`'s arg order differs (tls and child_tid swap positions — the x86 code passes zeros for those, so behavior is unchanged). The pool ports with register-renaming **plus a syscall-number remap** — a wrong number here is silent (e.g. 60 on arm64 is `getsockname`, not `exit`).
- **The hazard:** the design's comments state the completion signaling relies on *"a plain TSO release store"* and a *"Dekker fence"* with **no lock prefix** (threads.asm:7–11). x86's Total Store Order makes those plain stores release-ish and the Dekker pattern sound. **AArch64 is weakly ordered** — the same code can publish a completion flag before the payload stores are visible. Every such site needs explicit `stlr/ldar` (Armv8.1 LSE) or `dmb ish` barriers, and the `lock cmpxchg` sites (14 `lock` uses) map to `ldxr/stxr` loops or `casal`. This is the single most likely port to *work in single-thread tests and corrupt outputs at 16T* — it must be treated as a formal audit item, not a byproduct. The repo's own bit-exactness-determinism tests are the right regression net for it.
- `pause` → `yield` (semantics differ; spin-limit tuning `SPIN_LIMIT=200000` must be re-measured).

### 3.5 Bare-metal OS (`02-baremetal-os`) — platform rewrite, kernel logic salvage
Everything below the LLM core is x86-platform-shaped and gets *re-implemented*, not translated:

| x86 mechanism | AArch64 replacement |
|---|---|
| Multiboot1 header + GRUB BIOS boot (boot.asm:38–64) | UEFI boot stub (PE/COFF `linux EFI stub`-style) or direct `-kernel` Image load; no real-mode/`bits 32` dance |
| 4-level paging, 2 MiB huge pages, UC MTRR for MMIO | AArch64 page tables (4K/16K/64K granule; 2 MiB blocks exist), **MAIR** attribute index for Device-nGnRE MMIO instead of UC regions |
| GDT/IDT/LGDT/LIDT, far jump to long mode | No GDT concept; `VBAR_EL1` vector table |
| CR0/CR4/XCR0 `enable_avx2_cpu` (boot.asm:12, svm_asm.asm:123–139) | NEON+FP enable via `CPACR_EL1` — *one* register write, simpler |
| Local APIC MMIO 0xFEE00000, INIT-SIPI-SIPI (smp.asm) | GICv3 MMIO (base from DTB) + **PSCI `CPU_ON`** for AP bring-up — no trampoline at a low address, no real-mode AP entry |
| VGA text 0xB8000, PS/2 ports 0x60/64, COM1 (drivers.asm) | PL011 UART + framebuffer (UEFI GOP handoff or platform DTB); keyboard via UART or virtio on QEMU |
| PIT + RDTSC timing | ARM **generic timer** (`cntvct_el0`) — cleaner |
| ACPI poweroff via port I/O | PSCI `SYSTEM_OFF` |
| `cpuid` feature check | `ID_AA64PFR0_EL1`/`ID_AA64ISAR0_EL1` reads |

The kernel REPL, command-line parser, bump allocator, formatting runtime (kernel.asm, runtime.asm) are logic that ports with register/ABI changes only. The `-DBARE_METAL` swap-in of driver functions (README.md:225) means the *same* translated shared/ core runs on top of the new drivers. **Feasible; the drivers + boot + SMP are roughly the same line count again of new ARM assembly.** QEMU `qemu-system-aarch64` plus (optionally) Apple Silicon/Graviton hardware are the validation targets.

### 3.6 Ring −1 hypervisor (`04-ring1-kernel-surgeon`) — redesign, not a port
- `svm_vmrun/vmload/vmsave/clgi` (svm_asm.asm:8–75), VMCB layout, NPT programming, and the AP trampoline are AMD-SVM concepts. The ARM64 analogues exist and are mature (EL2 + VHE, the exact machinery KVM/arm64 uses): VTTBR/VTCR replace NPT, `eret` replaces `vmrun`+`stgi`, world-switch saves GP regs through a per-CPU stack in the same shape.
- The **guest-side artifacts are inherently x86**: `x86_decode.c` (legacy prefixes/REX/ModRM/SIB — x86_decode.c:7–47) would become an A64 decoder, which is *easier* (fixed 4-byte instruction length, no prefixes); `crash_mod`/`bench_mod` fault-injection modules target x86 kernel paths.
- So: the **LLM engine (llm_engine.c), the RL verifier concept, GRPO training pipeline, dashboard** all carry over unchanged; the hypervisor core is a new-but-analogous build. Treat it as "Phase 4-ARM: port the *idea*," reusing ~70% of the C and none of the SVM asm.

### 3.7 eBPF detector (`05-ebpf-jev`) — the easy one
The "assembly" here is the eBPF ISA, which the kernel JITs natively to AArch64. The BPF C contains **no floats, no tail calls** (int8 fixed-point, `bpf_loop`) — precisely the arch-neutral subset. The userspace loader (`src/warden.c`), parity tools, ML pipeline (Python), and the fixed-point bit-exactness contract (`SPEC_CONTRACT.md`, 0-LSB parity vectors) are all ISA-independent *by design*. Port = rebuild against an arm64 kernel (the testbed's Debian/KVM scripts need an aarch64 VM image). The parity framework makes this the lowest-risk phase — it will *prove* cross-ISA equivalence as part of the port.

## 4. Risks ranked

1. **Memory-ordering (TSO→weak) in `threads.asm` and bare-metal spin-barriers** (`smp.asm` INIT-SIPI-SIPI barrier has the same exposure) — silent multi-thread corruption. Mitigation: explicit acquire/release audit + rerun the repo's bit-exactness harnesses at 1..N threads.
2. **Numerical rounding-mode mismatches** in conversions (`vcvtps2dq`, `vroundps`, MXCSR default vs FPCR) — could break the 0.99965 cosine / exact-token parity. Mitigation: map each conversion individually; re-run `verify_ref.py`/`verify_train_ref.py` gates which already enforce 1e-7..1e-6 tolerances.
3. **Performance regression on FP32 SGEMM** (half the SIMD lane width) and loss of `vpmaddubsw`'s 1-instruction u8×s8 dot on non-DOTPROD cores. Mitigation: require FEAT_DOTPROD + FEAT_FP16 as baseline (2020+ cores; Apple M1/Graviton 3/Neoverse N2 all qualify); retune tiles.
4. **Effort in phases 2/4 hardware layers** — real but bounded, and QEMU aarch64 emulation gives a free validation rig identical to the x86 workflow the repo already documents (KVM → HVF on Apple Silicon works too).
5. Minor: `default abs` 32-bit boot code, linker scripts, and GRUB/Multiboot plumbing are throwaway; do not attempt to translate them.

## 5. Recommended port strategy (what I would do)

1. **Phase 1 first** (`shared/` + `01-qwen3-inference`) on Linux arm64 or macOS arm64: syscall glue → tokenizer (trivial) → math kernels with parity gates → matmul (SDOT path) → transformer → main. The existing Python verifiers are the acceptance criteria at every step — they were built for exactly this discipline.
2. Keep the x86 tree green; add a parallel `aarch64/` tree with `.inc` constants shared textually.
3. **Phase 3** next (SGEMM retune + AdamW), then **Phase 5** (near-free), then **Phase 2** (new boot/drivers/SMP around the already-ported core), and treat **Phase 4** as a fresh EL2 project rather than a port.
4. Baseline requirement: Armv8.2-A with FEAT_DOTPROD + FEAT_FP16 (document it in the README next to the existing "AVX2+FMA+F16C" requirement).

**Bottom line:** the architecture, the numerical discipline, and the shipped parity-test harnesses make this one of the most portable hand-written-assembly codebases one could hope to port. A single experienced ARM64 assembly programmer should land Phase 1 (a working ARM64 Qwen3 inference engine passing the repo's own parity gates) in roughly 2–4 weeks, with the remaining phases being progressively more platform-bound.

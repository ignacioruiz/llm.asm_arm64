# llm.asm — Consolidated Review, Security Assessment & ARM64 Port Feasibility

**Repository:** https://github.com/alesha-pro/llm.asm (MIT License), cloned to `llm-asm/repo` (static analysis only; nothing was built or executed).
**Date:** 2026-11-28
**Method:** three parallel work streams — (1) structure & purpose analysis by research subagent, (2) exhaustive security assessment by research subagent, (3) independent expert read of the assembly targeting ARM64 portability. Nothing below contradicts across streams; where the streams converged independently, that is flagged, since convergence is a strong signal of reliability.

## Deliverables in this directory

| File | Contents |
|---|---|
| [`REPORT.md`](REPORT.md) | This consolidated document |
| [`notes/01-structure-analysis.md`](notes/01-structure-analysis.md) | Full structure & purpose analysis (402 lines): per-project deep dives, per-file function inventories, ABI/ISA profile, numeric formats, threading model, verification harnesses |
| [`notes/02-security-assessment.md`](notes/02-security-assessment.md) | Full security assessment (272 lines): 30 findings w/ severity + file:line + remediation, threat models, evasion vectors, dual-use classification, supply chain |
| [`notes/03-arm-port-feasibility.md`](notes/03-arm-port-feasibility.md) | ARM64 port feasibility study (133 lines): instruction-mapping tables, per-component verdicts, ranked risks, port strategy |
| [`PORT-PLAN.md`](PORT-PLAN.md) | Reimplementation plan: 7 stages (0–6) with work items, per-stage & global pass/fail gates (G1–G7), required environments, testing pyramid, schedule & risk register |
| [`repo/`](repo/) | The cloned repository |

---

## 1. What this repository is (consolidated structure findings)

Five self-contained "phase" projects sharing one NASM assembly core, claiming — and verifiably delivering — **zero libc, zero libm, zero C runtime** for the assembly phases. Every math kernel (`expf`, `sincosf`, RMSNorm, RoPE, SiLU, Softmax), the Q8_0 GEMM/GEMV engine, BPE tokenizer, thread pool, bare-metal SMP kernel, analytical backward pass, and AdamW optimizer is hand-written x86-64. Total ~20 K lines NASM + ~4 K lines C + ~4 K lines Python + eBPF C.

- **`shared/` (3,857 lines) is the pivot of the whole repo.** `math.asm` (AVX2/FMA libm replacement), `matmul.asm` (Q8_0 INT8×INT8 + F16C FP16 scales), `tokenizer.asm` (Fibonacci-hash BPE + UTF-8), `transformer.asm` (full Qwen3-0.6B forward with GQA, QK-norm, split-half RoPE, head-major KV cache), `threads.asm` (raw `clone()`+`futex()` pool), `syscalls.asm`, `constants.inc`. Its key architectural property: **it already factorizes into portable computation vs. replaceable platform glue** via `-DBARE_METAL` conditional assembly (README.md:225) — the same files drive the userspace engine *and* the bare-metal OS.
- **`01-qwen3-inference/`** — 14.7 KB static Linux ELF running Qwen3-0.6B Q8_0; benchmarked +18–36% vs llama.cpp CPU decode; PyTorch parity cosine 0.99965 with 64/64 exact greedy tokens.
- **`02-baremetal-os/`** — 24 KB bootable OS: Multiboot1 → 32-bit → 4-level paging (2 MiB identity maps, UC above 0xFE000000 for APIC MMIO) → long mode → AVX2 enable (CR0/CR4/XCR0) → ACPI MADT + INIT-SIPI-SIPI AP trampoline at 0x8000 → VGA/PS2/COM1 chat. Verified token-exact vs Phase 1 across 1–32 vCPUs.
- **`03-minigpt-train/`** — FP32 Mini-GPT trainer: 6×16 register-blocked AVX2+FMA SGEMM, analytical backward pass verified against PyTorch on all 21 gradient tensors (cosine 1.0000000000), decoupled AdamW, grad clip, Braille TUI via `ioctl(TCGETS)`.
- **`04-ring1-kernel-surgeon/`** — the exotic one: AMD SVM Ring −1 hypervisor (VMRUN/VMLOAD/VMSAVE, VMCB+MSRPM+NPT, `-mno-red-zone -mno-sse` C handlers) booting unmodified Linux 5.15, with an embedded MiniCPM5-2B Q4_K LLM engine across 24 LAPIC cores that inspects guest `#PF/#DE/#UD` events and emits live kernel patches; RL training (LoRA SFT + GRPO) against a 3-tier QEMU/KVM+Capstone verifier; FastAPI dashboard. Claims 97.54% pass@1, 0% dangerous continues.
- **`05-ebpf-jev/`** — INT8 fixed-point recurrent decision model (64→64→4, FNV-1a 3-gram embeddings) inside 4 Linux 6.12 eBPF LSM hooks; carries 32-byte recurrent state across `fork()`/`execve()` via task storage; blocks secret exfiltration with `-EPERM` at ~5.65 µs median. **No x86 assembly at all** — BPF ISA is JITed per-arch.
- **Numeric discipline:** FP32 activations with Q8_0 int8 weights (per-32 FP16 scales) for 01/02; all-FP32 (FP64 accumulators for loss/AdamW) for 03; Q4_K/Q6_K for 04; pure INT8/int32-shift fixed-point for 05. Bit-exact multi-thread determinism is achieved by ceiling-balanced static partitioning, not atomics.
- **Verification harnesses are a first-class part of the design:** `scripts/test_math.py`, `verify_ref.py` (NumPy/PyTorch logits parity), `verify_os.py` (Phase1↔2 token-exactness + SMP determinism), `verify_train_ref.py` (21-tensor grad check + AdamW trajectory), `kvm_verifier.py`, and 05's 500-vector 0-LSB parity suite. This matters disproportionately — see §4.

## 2. Security assessment (consolidated findings)

**30 findings: 1 Critical, 4 High, 10 Medium, 9 Low, 6 Info** — full table with file:line and remediation in `notes/02-security-assessment.md`. The headline items:

1. **Critical — unprivileged Ring-0 code execution primitive:** `04-ring1-kernel-surgeon/guest/bench_mod/surgeon_bench.c:22,190` exposes `/proc/surgeon_bench` with mode 0666 and a *writable executable `.text` slot*. Intended only for the throwaway verifier VM, but if the module is loaded on any normal system it is a complete root-LPE / kernel code-exec vector. **Do not load `bench_mod` outside a disposable VM.**
2. **High — the hypervisor's patch "validator" is a blacklist, not an allowlist:** `hv/surgeon.c:136-161` misses `MOV CR/DR (0F 22)`, `CLTS`, `INVD/WBINVD`, `LLDT/LTR`, `IN/OUT`, `RSM`; and `hv/x86_decode.c` silently mis-decodes VEX/EVEX instruction lengths (decoder handles legacy/REX/ModRM/SIB only). A "validated" guest kernel patch could alter privileged CPU state. The live validator is also weaker than the Capstone-based training verifier (no memory-operand ban). Any productionization must invert this to a strict allowlist with a complete decoder.
3. **High — guest→Ring-1 prompt injection:** `VMMCALL 0x53555249` (`hv/main.c:280-288`) copies guest-controlled hazard flags and free-text contract/log content straight into the patching LLM's prompt. The compromised-guest-LLM-authority loop is the project's most interesting structural weakness: a malicious guest could steer the patcher.
4. **High — dashboard:** `dashboard/server.py:315` binds `0.0.0.0` unauthenticated (TensorBoard likewise in `start_live_services.sh:17-20`) and renders DeepSeek-derived JSONL fields into `innerHTML` unescaped (`server.py:239-253`) → stored XSS from training data.
5. **Medium — blind trust of model files:** `.asmbin` header fields (dims/offsets) are consumed without validation in `shared/transformer.asm:114-210` (incl. 64-bit size truncation), same for `.gptckpt` and `.r1m`; `transformer_forward` never bounds-checks `token_id`; oversized `-n` overflows a context buffer (arena-contained). Malicious/corrupted weight files ⇒ arbitrary-crash or potentially controlled corruption; these matter more than usual because **the repo invites people to download model packs**.
6. **Threat model of the defensive project (05-ebpf-jev):** detects exfiltration workflows by scoring `fork`/`execve`/`connect` sequences with an in-kernel recurrent INT8 net. Detection is genuine and verifier-clean (0 floats, 0 tail calls, bit-exact 500-vector parity), **but covers only `connect(2)`** — sendto/UNIX-socket/file/pipe egress, per-thread state confusion, cgroup mis-scoping, and metadata-only exfil are 10 documented+undocumented evasion vectors (E1–E10). Demos are provably inert (loopback-only listeners; no real exfiltration).
7. **Dual-use classification:** 01/02/03/05 = defensive/neutral research; 04 = defensive research built on **rootkit-grade primitives** (Ring −1 introspection, live kernel patching, writable-procfs exec slots) — safe as published only inside its disposable-VM workflow.
8. **Supply chain:** largely clean (pinned Docker digest, `torch.load(weights_only=True)`, no `eval/exec`, list-form `subprocess`, loopback demos) — residual items: `trust_remote_code=True` in 04's training scripts, unsigned committed binary packs in `05/ml/out/*.bin`, GGUF weights fetched from HF with no pinning.

**Convergence flag:** both the security stream and the portability stream independently identified the same trust-boundary issue class (unvalidated external inputs — model files, guest-supplied text — flowing into memory-unsafe hand-written asm), and the same file-level culprits. That convergence raises confidence in both.

## 3. ARM64 port feasibility (consolidated verdict)

**Feasible — yes, and unusually so, but it is a kernel/SIMD rewrite, not a translation.** Full instruction-mapping tables and per-component effort in `notes/03-arm-port-feasibility.md`. Per-component verdict:

| Component | Verdict | Effort |
|---|---|---|
| `shared/tokenizer.asm` | Trivial (pure integer code) | days |
| `shared/math.asm` | High — Cody–Waite + Horner algorithms map 1:1 to NEON (`fmla/fmsub/frintn/fcvtl`); same constants, same error bounds | medium |
| `shared/matmul.asm` | High — the Q8_0 micro-kernel becomes 2× `SDOT` + `FCVTL` + broadcast `FMLA` on Armv8.2-DOTPROD; `vpmaddubsw` has no single equivalent but SDOT beats it outright | medium–high |
| `shared/threads.asm` + syscalls | High — same syscall *semantics* on arm64 Linux (numbers differ: asm-generic table — remap required); **one real hazard, see below** | small + audit |
| `01` inference | High — assemble with GAS instead of NASM, retune nothing else | medium |
| `03` training | High — SGEMM tile retune (128-bit lanes; 32 NEON regs help) | medium–high |
| `02` bare-metal OS | Medium — kernel logic salvages; boot/GDT/IDT→VBAR_EL1, APIC/SIPI→GICv3+PSCI `CPU_ON`, VGA/PS2→PL011/GOP, CR0/CR4/XCR0 dance→one `CPACR_EL1` write | high (platform rewrite) |
| `04` hypervisor | Low as a port; high as a redesign — SVM→EL2/VHE analogue exists (KVM/arm64 machinery), `x86_decode.c` becomes an A64 decoder (fixed 4-byte instructions make it *easier*), LLM engine + verifier concept carry over | very high |
| `05` eBPF | High — BPF is arch-neutral, JIT handles AArch64; parity suite proves equivalence | small |

**The three genuinely dangerous porting items** (rank-ordered):

1. **Memory model.** `threads.asm:7-11` documents that its lock-free completion protocol relies on *"a plain TSO release store"* and a Dekker fence with no lock prefix — sound on x86-TSO, **silently broken on weakly-ordered AArch64**. Same exposure in 02's spin-barrier over physical APs. Every such site needs explicit `stlr/ldar` or `dmb ish`. This is the port that passes single-thread tests and corrupts outputs at 16 threads.
2. **Rounding-mode fidelity in conversions** (`vcvtps2dq`, `vroundps`, MXCSR-vs-FPCR defaults) could break the repo's exact-token / 0-LSB parity gates. Individually map each of the ~15 conversion sites.
3. **Lane width 256→128** forces a retune of the 6×16 SGEMM tile and the GQA loops; recommend requiring Armv8.2-A + FEAT_DOTPROD + FEAT_FP16 (Apple M-series, Graviton 3+, Neoverse N2/V2 — the modern floor anyway).

**The decisive asset:** the repo ships its own numerical acceptance gates (`verify_ref.py` 1e-7 tolerances, `verify_train_ref.py` 21-tensor grad check, `verify_os.py` cross-phase token-exactness, 05's 500-vector parity). An ARM port can be *proven* numerically equivalent with the repo's own tooling at every step — this is rare for assembly codebases and collapses the risk of the whole endeavor.

**Recommended sequence:** Phase 1 (`shared/`+`01`) on Linux arm64/macOS arm64 → Phase 3 → Phase 5 (near-free) → Phase 2 (new boot/drivers/SMP around the ported core) → treat Phase 4 as a fresh EL2 project. A single experienced ARM64 programmer lands Phase 1 passing the parity gates in roughly 2–4 weeks.

**Convergence flag:** the structure-analysis subagent, the security subagent, and my independent read all independently flagged the x86-TSO completion protocol as the #1 porting hazard, and all three produced the same portable-compute / platform-glue partition. Three-way convergence.

## 4. Bottom line

`llm.asm` is a serious, unusually well-verified piece of systems engineering: five working artifacts with independent numerical verification, achieved in hand-written assembly with zero runtime dependencies. Its security posture is that of a research artifact — one critical finding (the 0666 procfs exec slot in `bench_mod`), four high findings concentrated in Phase 4's hypervisor trust boundaries, and systematic blind-trust of model-file headers — none of which affect the safety of running Phases 1/3/5 as published, all of which matter if Phase 4 leaves its lab. The ARM64 port is feasible across all five phases in some form, with Phases 1/3/5 being strong ports, Phase 2 a platform rewrite around a portable core, and Phase 4 an analogical redesign; the memory-model divergence (x86-TSO → AArch64 weak ordering) is the one hazard that will produce *silent* wrong answers if treated as a mechanical translation detail.

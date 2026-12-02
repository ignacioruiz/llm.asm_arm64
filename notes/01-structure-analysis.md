# llm.asm — Repository Structure & Purpose Analysis

**Repo:** clone of https://github.com/alesha-pro/llm.asm at `/Users/trader/Documents/ZCode/Porting/llm-asm/repo`
**License:** MIT, Copyright (c) 2026 Alexey Fateev (alesha-pro)
**Analysis date:** 2026-11-28. Purpose of this document: reference for an ARM (AArch64) port feasibility study. All line counts from `wc -l`.

---

## 1. Overall purpose and how the five projects relate

The repo is a self-described showcase: **"Three complete LLM projects written in 100% pure x86-64 NASM assembly"** (the README says three; in fact there are five numbered projects — 04 and 05 are C/eBPF-heavy). Every math kernel (`expf`, `sincosf`, RMSNorm, RoPE, SiLU, Softmax), GEMM/GEMV engine, BPE tokenizer, `clone()`/`futex()` thread pool, bare-metal SMP kernel, analytical backward pass, AdamW optimizer and a Unicode-Braille TUI are hand-written x86-64 assembly with **zero libc, zero libm, zero runtime dependencies** (assembled with `nasm`, linked with `ld`).

The five projects form a progression ("phases") built around a common assembly core:

1. **01-qwen3-inference** — Linux user-space Qwen3-0.6B inference engine (~14.7 KB static ELF). Establishes the shared core (`shared/`) in its Linux flavor: syscalls, math, Q8_0 matmul, thread pool, BPE tokenizer, transformer forward.
2. **02-baremetal-os** — the *same* `shared/math.asm`, `matmul.asm`, `tokenizer.asm`, `transformer.asm` compiled with `-DBARE_METAL` on top of a hand-written Multiboot-1 kernel (VGA + COM1 + PS/2 + APIC SMP). Demonstrates the core is OS-independent; Linux `mmap`/`clone`/`write` are swapped for a physical bump allocator, APIC spin-barriers, and VGA/serial drivers.
3. **03-minigpt-train** — FP32 training engine reusing `syscalls.asm` + `math.asm` from shared/, plus its own FP32 SGEMM, backward kernels, AdamW, and TUI. Shows the same ISA-level skill applied to training rather than inference.
4. **04-ring1-kernel-surgeon** — goes *below* project 02: a bare-metal AMD-SVM (Ring -1) hypervisor (NASM + freestanding C) that boots unmodified Linux 5.15 and live-patches Ring-0 faults, using an embedded GGUF-Q4_K_M/Q6_K LLM engine (C, AVX2) across 24 LAPIC cores. Reuses the SMP/IPI/LAPIC techniques from 02 but in C.
5. **05-ebpf-jev** — goes *inside* the Linux kernel in a different way: a fixed-point INT8 recurrent decision model compiled to eBPF running in 4 LSM hooks. Not assembly at all (C-to-BPF + Python training), but continues the "tiny quantized model in an exotic runtime" theme (here: eBPF verifier constraints instead of zero-libc constraints).

`shared/` (3,857 lines) is the pivot: projects 01 and 02 compile the *identical* files; project 03 reuses `math.asm` + `syscalls.asm`. `scripts/` holds the offline tooling (weight export, ISO build, verification harnesses).

**Author's stated goals** (README): no runtime libraries, deterministic parallel partitioning (bit-exact across thread counts), and numerical verification of every kernel against independent Python/NumPy/PyTorch references. Claimed results: 126.8 tok/s Qwen3-0.6B decode (INT8xINT8, 40T) at +18–36% vs llama.cpp Q8_0; 134.9 tok/s bare-metal; gradient parity 1.0000000000 across all 21 tensors; 97.54% pass@1 for the hypervisor RL agent; 0-LSB parity between Python/C/eBPF for the eBPF model.

---

## 2. Build system & toolchain

### Root `Makefile` (180 lines)
- `NASM := nasm`, `LD := ld`, `OBJCOPY := objcopy`.
- `AFLAGS := -f elf64 -DFAST_Q8=$(FAST_Q8) -Ishared/`.
- Link: `ld --gc-sections -s -z noexecstack -z noseparate-code` (static, stripped, no dynamic section).
- `FAST_Q8 ?= 1` compile-time toggle (INT8xINT8 vs FP32-activation matmul) tracked via a stamp file so toggling rebuilds.
- Targets: `inference`, `test-math`, `os`, `os-iso`, `os-run` (`qemu-system-x86_64 -enable-kvm -cpu host -m 2G -smp 16 -kernel ... -initrd model.asmbin -append cmdline -nographic`), `train`, `check`/`os-check`/`train-check` (readelf/file inspection), `all`, `clean`.
- Phase 2 specifics: `OS_AFLAGS := -f elf64 -DBARE_METAL -DFAST_Q8=... -Ishared/ -I02-baremetal-os/`, `OS_LDFLAGS := -m elf_x86_64 -T 02-baremetal-os/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack`, then **`objcopy -O elf32-i386`** (Multiboot 1 requires a 32-bit ELF).

### 04-ring1-kernel-surgeon/Makefile
- Two GCC profiles: `CFLAGS_NOFPU := -m64 -ffreestanding -fno-stack-protector -fno-pic -fno-pie -mcmodel=small -mno-red-zone -mno-mmx -mno-sse -mno-sse2 -mno-avx -O2 -Werror -std=gnu11` for all `#VMEXIT` handlers (so Ring −1 never touches guest FPU/XMM state); `CFLAGS_AVX2 := ... -mavx2 -mfma -mf16c -O3` used **only** for `hv/llm_engine.o`.
- NASM `-f elf64`; `ld -m elf_x86_64 -nostdlib -T hv/linker.ld -z max-page-size=0x1000`.
- Guest kernel module built via kbuild (`make -C guest/crash_mod`, KDIR default `/lib/modules/5.15.0-185-generic/build`); initramfs via busybox/cpio/gzip; ISO via `grub-mkstandalone` + xorriso (UEFI OVMF).

### 05-ebpf-jev/Makefile
- `clang -O2 -g -mcpu=v3 -target bpf -D__TARGET_ARCH_x86` → `bpf/ebpf_jev.bpf.o`; `bpftool gen skeleton` → `src/jev.skel.h`; `cc -O2 ... -lbpf -lelf -lz` for the loader; `-ljson-c` for the parity checker.

### Assembler syntax
**NASM syntax throughout** (`bits 64`, `default rel`, Intel syntax, `%include`, `%define`, `%macro`, `%%` local labels, `%rep`/`%assign`). `default rel` = RIP-relative addressing everywhere in 64-bit code; the 16-bit trampoline sections use `default abs` with explicit physical addresses. No AT&T/GAS, no YASM.

### Target ABI
**System V AMD64** everywhere: args in `rdi, rsi, rdx, rcx, r8, r9` (+`xmm0..xmm7` for floats; 7th arg on stack, e.g. `tp_sgemm` flags and `tp_mha_bwd` tail args), return in `rax`/`xmm0`. Stack alignment is managed manually — `and rsp, -16` at `_start`, every frame comment shows the push/sub arithmetic to hit 16-byte alignment (e.g. `sub rsp, 136 ; 6*8 + 136 + 8 = 192 (16B aligned)`). One dynamic-alignment case: `mha_bwd_worker` aligns `rsp` to **32 bytes** for a stack-resident `dP[T]` buffer. **The red zone is never used** in NASM code (all locals explicitly allocated), and the only C compiled (`04/hv`) passes `-mno-red-zone` because it runs on the hypervisor stack below interrupts.

---

## 3. shared/ — the common assembly core (function inventories)

### shared/constants.inc (157 lines)
Pure `%define` header. Linux x86-64 syscall numbers (`SYS_read 0, write 1, close 3, fstat 5, mmap 9, munmap 11, clone 56, exit 60, futex 202, clock_gettime 228, exit_group 231, openat 257`); `CLONE_THREAD_FLAGS = 0x00010F00` (`CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD`); `FUTEX_WAIT_PRIVATE 128 / FUTEX_WAKE_PRIVATE 129`; x86-64 `struct stat` layout (`st_size` at 48, size 144); `.asmbin` 128-byte header offsets (magic "ASML", version 1/2, dims, flags incl. `HDR_FLAG_FP16_SCALES=4`, 64-byte-aligned section offsets); tokenizer section header; 16-byte merge-hash-table entry + `HT_SHIFT 45` (524,288 slots) + Fibonacci multiplier `0x9E3779B97F4A7C15`; Qwen3 special-token IDs; limits (`MAX_THREADS 64`, `WORKER_STACK_SIZE 65536`, `Q8_MAX_K 16384`); and the 384-byte runtime context struct `g_ctx` (`CTX_*` offsets for pointers, dims, scratch buffers, KV cache, fp16-scale flag, scale-shift).

### shared/math.asm (876 lines) — libm replacement, AVX2/SSE2/FP64
| Export | What it does |
|---|---|
| `fast_expf_avx2` | 8-lane float32 exp: clamp to [-87.34, 88.38], Cody–Waite ln2_hi/lo reduction, degree-6 Taylor, `2^k` reconstruction via `(k+127)<<23` bit trick, underflow lanes flushed to 0. Clobbers **only ymm0–ymm5** (documented contract so callers keep accumulators). |
| `fast_expf_scalar` | Scalar wrapper (broadcast + AVX2 + extract). |
| `fast_sincos_f64` | FP64 sin+cos via Cody–Waite π/2 hi/lo reduction and degree-11/10 Taylor; quadrant switch on `q & 3`; returns xmm0=sin, xmm1=cos; <1e-13 claimed over [-1e7,1e7]. |
| `fast_sincosf` | f32 wrapper over `fast_sincos_f64`. |
| `log_f64` | FP64 ln: exponent extraction via bit ops, mantissa reduce to [√2/2,√2), atanh series 1/3..1/13, add `e*ln2`. |
| `exp_f64` | FP64 exp, degree-10 Horner + IEEE exponent assembly. |
| `init_rope_freqs` | `inv_freq[i] = exp(-ln(theta)*2i/head_dim)` in FP64 (used by both Qwen3 θ=1e6 and MiniGPT θ=1e4). |
| `compute_rope_cs` | Per-position cos/sin tables (calls `fast_sincos_f64` per element), stores f32. |
| `rope_apply_avx2` | Split-half (NeoX/Qwen3) RoPE in-place over [n_heads, head_dim]: `out1 = x1*cos − x2*sin`, `out2 = x2*cos + x1*sin`, 8-wide, half_dim assumed multiple of 8. |
| `rmsnorm_avx2` | RMSNorm with 4 independent SS accumulators, `vhaddps` horizontal reduction, `inv_rms = 1/sqrt(mean(x²)+eps)`, scale-by-weight pass. n multiple of 32; supports in-place. |
| `softmax_avx2` | 3-pass in-place softmax: max, AVX2 `exp(x−max)` with scalar tail, normalize. |
| `silu_mul_avx2` | Overflow-free branchless SiLU: `e = exp(−|x|)`, `num = (x<0 ? e : 1)` via `vblendvps`, `out = (x*num/(1+e)) * up`. |
| `vec_add_avx2` | `dst += src`, 4×ymm unrolled. |
| `argmax_f32` | 8-wide argmax with strict `>` compare for exact first-index tie-breaking; 64-byte stack scratch for lane reduction. |
| `sample_top_p` | Temperature-scaled softmax, xorshift64* → uniform, top-p via O(V) cutoff `threshold = max_p*(1−topp)` + CDF walk (approximate nucleus, no sort); full-CDF path when topp≥0.9999. |

.rodata holds ~60 f32/f64 constants (Taylor coefficients, ln2 hi/lo, π/2 hi/lo, sign masks).

### shared/matmul.asm (793 lines) — Q8_0 GEMV engine
Weight layout (per-row split Q8_0, block 32): `[K int8][K/32 scales]` — scales fp16 in v2 (row stride `K + K/16`), fp32 in v1 (`K + K/8`). Exports:
| Export | What it does |
|---|---|
| `matmul_set_fp16` | Sets global `g_fp16_scales` flag (v1/v2 auto-detect). |
| `quantize_x_q8_0` (FAST_Q8=1) | Quantizes the activation vector once per matmul into `.bss` buffers `q8_xq` (16 KiB int8) + `q8_xs` (fp32 per-32 scales); `vpermd q8_pack_perm` fixes AVX `vpackssdw/vpacksswb` lane ordering; `vpmaxsb` clamps ≥ −127. |
| `dequant_row_q8_0` | Row dequant (v1 `vbroadcastss` / v2 `vcvtph2ps`) into fp32. |
| `matmul_q8_0_range` | The core. FAST_Q8=1: 1-row × 4-block (128 B) `INT8_1ROW_4BLK` macro — `vpabsb`+`vpsignb` to fold signs, `vpmaddubsw` (u8×s8→s16), `vpmaddwd` (×1→s32), `vcvtdq2ps`, `vfmadd231ps` with per-block scale products broadcast via `vpermilps 0x00/0x55/0xAA/0xFF` + `vinsertf128`; 4 independent fp32 accumulators; `prefetcht0 [r8+rbx]` streams the *next row* monotonically; per-row reduction `vhaddps`+`vaddss`; bit-exact for any row partition. FAST_Q8=0: 4-row unrolled Q8_0×FP32 kernel (`vpmovsxbd`, `vcvtdq2ps`, `vfmadd231ps`, fp16/fp32 scale select). |
| `dot_f32_avx2` | 4×FMA dot product + `vhaddps` reduction (used by attention scores). |
| `saxpy_f32_avx2` | `dst += alpha*src` (value accumulation in attention). |

### shared/transformer.asm (985 lines) — full Qwen3 forward
| Export | What it does |
|---|---|
| `g_ctx` | 384-byte `.bss` runtime context. |
| `model_init` | Linux: `openat`→`fstat`→`mmap` the `.asmbin` zero-copy. Bare-metal (`-DBARE_METAL`): takes `(base,size,override)` of the Multiboot module in physical RAM. Validates magic/version, sets fp32/fp16 scale mode, computes `q_dim/kv_dim`, then macro-builds one anonymous-mmap arena with 64-byte-aligned `ALLOC_BUF` offsets for 20 buffers (x, xb, **contiguous Q/K/V**, att_out, per-head-private att_scr `[n_heads*max_seq*4]`, **contiguous gate/up**, logits, probs, xq/xs Q8_0 scratch, RoPE inv_freq/cos/sin, prompt/gen token arrays, K/V cache `[n_layers*max_seq*kv_dim*4]`), relocates offsets→pointers, precomputes FP64 RoPE freqs. |
| `model_free` | `munmap` arena + file. |
| `transformer_forward(token, pos, compute_logits)` | Dequant embedding row → compute cos/sin once per position → 28-layer loop: RMSNorm → **fused QKV matmul** (M = q_dim+2·kv_dim = 4096, weights contiguous in file) → per-head QK-Norm (RMSNorm on each 128-d head) → split-half RoPE on Q and K → KV store. FAST_Q8=1 uses **head-major contiguous KV layout** `cache[l, kv_h, pos, :]` (eliminates 4 KiB L1D aliasing; +512 B contiguous per timestep) and dispatches parallel GQA attention; FAST_Q8=0 uses legacy `cache[l, pos, kv_h, :]` and a sequential per-head loop (`dot_f32_avx2` → `softmax_avx2` → `saxpy_f32_avx2`). Then o_proj+residual, RMSNorm, **fused gate+up matmul** (M=6144), SiLU·up, down_proj+residual. Final: RMSNorm + tied-LM-head matmul over vocab 151936. |
| `gqa_attn_range` (FAST_Q8=1) | Thread-safe attention over head range [h0,h1): `kv_h = h/gqa_ratio`, private score buffer, contiguous K/V walks, softmax per head. Packs `att_scale` f32 bits + gqa_ratio into one u64 argument. |

### shared/threads.asm (439 lines) — Linux clone()+futex() pool
| Export | What it does |
|---|---|
| `tp_init(n)` | Spawns n−1 workers via raw `SYS_clone` with `CLONE_THREAD_FLAGS` and private 64 KiB `mmap` stacks; tid pushed on each worker's stack; clamps to [1,64]. |
| worker loop | Spin (`pause`, 200,000 iterations) on `tp_gen`; then `lock inc tp_waiters` + re-check (Dekker-pattern fence) + `futex(FUTEX_WAIT_PRIVATE, tp_gen, my_gen)`; on wake, dispatch: if `tp_K != 0` → `matmul_q8_0_range(W,x,out,K,r0,r1)` else → `gqa_attn_range(...)`. Completion signaled by a **plain TSO store** of `new_gen` into the worker's private 64-byte cache-line slot `tp_done_arr[tid*64]` (no atomics; x86 TSO makes it a release store). |
| `tp_shutdown` | Sets `tp_stop`, bumps gen, `futex(FUTEX_WAKE_PRIVATE, 0x7FFFFFFF)`. |
| `tp_matmul_q8_0` | Quantizes x once, then for >1 threads: publishes job struct in `.bss`, `lock xadd tp_gen`, `futex WAKE_ALL` if waiters, runs tid-0 slice, spin-polls each worker's 64 B slot, `lfence` before return. Ceiling-balanced partition `r0 = (tid*M+N−1)/N`. |
| `tp_gqa_attn` | Same dispatch with `tp_K = 0` as the attention sentinel. |

.bss: cache-line-padded `tp_waiters`, and `tp_done_arr` = 64 × 64 B slots. All synchronization is `lock xadd`/`lock inc/dec`/`pause`/`lfence` — no mutexes, relies on x86-TSO ordering.

### shared/tokenizer.asm (236 lines)
| Export | What it does |
|---|---|
| `tok_encode_bpe` | Byte→base-token via `byte_to_tok[256]`, then greedy lowest-rank pair merges: key `((tok[i]<<32)|tok[i+1])`, slot = `(key * 0x9E3779B97F4A7C15) >> 45`, linear-probe open addressing over the pre-built 524,288-slot table in the mmap'd file, shift-tail-apply loop. |
| `tok_build_chat_prompt` | Qwen3 chat template: `<|im_start|>user\n` + prompt + `<|im_end|>\n<|im_start|>assistant\n` (+ empty `<think>\n\n</think>\n\n` block unless `think_mode`). Raw mode skips tags. |
| `tok_write_stdout` | Looks up token bytes via offsets table, tail-calls `sys_write_all(1, buf, len)`. |

### shared/syscalls.asm (371 lines)
Raw syscall wrappers (`sys_openat_ro/wr`, `sys_close`, `sys_fstat`, `sys_mmap_file` PROT_READ/MAP_PRIVATE, `sys_mmap_anon` MAP_PRIVATE|ANON fd=−1, `sys_munmap`, `sys_write_all` with EINTR retry, `sys_clock_ns` via CLOCK_MONOTONIC, `sys_exit_group`) plus text helpers (`str_len`, `str_eq`, `parse_u64`, `parse_f32` via FP64 accumulation, `write_cstr`, `write_u64` reverse-digit loop, `write_f64_2dp`).

---

## 4. Per-project deep dives

### 4.1 01-qwen3-inference (1,251 lines)
- **main.asm (1,029)**: `_start` reads `argc/argv` off the Linux initial stack, `and rsp,-16`, parses flags (`-m -p -n -t -c --think --raw --tokens --temp --topp --seed --dump-logits --print-tokens --chat`), `model_init` → `tp_init` → either single-shot `run_tokens` or a multi-turn chat REPL (raw `SYS_read(0,...)` byte-at-a-time line reader, `/clear /think /nothink /quit` commands). `run_tokens` implements prefill (compute_logits only on last prompt token) + streaming decode (EOS check on 151645/151643, `tok_write_stdout` per token) + KV-cache turn-closing (`<|im_end|>` + `\n` fed at compute_logits=0) + prefill/decode tok-per-second stats to stderr. `pick_next_token` branches argmax vs top-p. Exports only `_start`; internals `run_tokens`, `read_stdin_line`, `pick_next_token`, `write_tok_csv_stderr`.
- **test_math.asm (222)**: standalone zero-libc test binary with a raw-float32 stdin/stdout protocol: reads 2304+576+544 bytes of test vectors, runs `fast_expf_avx2`, `fast_sincosf`, `init_rope_freqs(128, 1e6)`, `rmsnorm_avx2(128, 1e-6)`, `silu_mul_avx2`, and `matmul_q8_0_range` on both v1-fp32 and v2-fp16 scale rows; writes raw outputs. Driven by `scripts/test_math.py`.
- **README**: CLI reference, `.asmbin` format spec (v2 fp16 scales: 613.66 MiB; v1 fp32: 649.18 MiB; Qwen3-0.6B: dim 1024, hidden 3072, 28 layers, 16Q/8KV heads, head_dim 128, vocab 151936, layer stride 16,720,896 B v2), unit-test table (errors 1e-7..1e-6, rope freqs <5e-14), parity table (FAST_Q8=1 vs PyTorch FP32 cosine 0.99965 with 64/64 exact greedy tokens; FAST_Q8=0 vs Python Q8_0 reference cosine 1.000000), and the llama.cpp comparison table.

### 4.2 02-baremetal-os (4,167 lines)
- **boot.asm (412)**: Multiboot 1 header (0x1BADB002, flags 0x3) in `.multiboot` section. 32-bit `_start`: `cli/cld`, save magic/info, zero `.bss` with `rep stosd`, `esp = bsp_stack_top`, `rdtsc` → `g_boot_tsc`. Builds 4-level page tables (PML4→PDPT→4×PD) identity-mapping **0..4 GiB with 2 MiB huge pages**; PD entries 2032..2047 (0xFE000000..4 GiB) use flags 0x9B (P|RW|PS|PWT|PCD = UC) so Local APIC MMIO at 0xFEE00000 is uncacheable. `mov cr3`, set CR4.PAE, `rdmsr/wrmsr` IA32_EFER (0xC0000080) LME, set CR0.PG|PE, `lgdt [gdt64_ptr]`, **far jump `jmp 0x08:long_mode_start`**. 64-bit entry: reload all segment regs with selector 0x10, `push 0/popfq`, build 32-entry exception IDT (macro-generated `isr_stub_0..31` with error-code push), `check_cpu_features` (CPUID leaf 1: FMA/XSAVE/AVX/F16C; leaf 7: AVX2), `enable_avx_fpu` (CR0.EM/MP, CR4.OSFXSR|OSXMMEXCPT|OSXSAVE, `xgetbv/xsetbv` XCR0=7, `fninit`, `ldmxcsr 0x1F80`), `call kernel_main`. `isr_common` prints vec/RIP/ERR/CR2 to COM1 and `cli; hlt` loops.
- **kernel.asm (1,407)**: `kernel_main` = serial_init → vga_clear → AVX2 gate → timer_init → CPUID brand string (leaves 0x80000002–4, trimmed to 38 chars) → Multiboot info parse (cmdline copy, first module = `.asmbin` model at `mod_start..mod_end`, verified "ASML" magic in RAM) → `mem_init` → `smp_init` → `model_init(base,size,ctx)` → colored VGA banner → batch inference or REPL (`/halt /quit /exit /clear /new /reset /think /nothink /bench /help`). `run_inference` is the Phase-1 loop ported to VGA/COM1 console output. `parse_cmdline` handles `prompt= max_tokens= ctx= threads= think= raw= shutdown= print_tokens= temp= topp= seed= single_turn=` including quoted values and `\"` escapes.
- **drivers.asm (765)**: COM1 UART (ports 0x3F8–0x3FD: IER=0, LCR DLAB 0x80 + divisor 1 → 115200 8N1, FCR 0xC7, MCR 0x03, LSR polling 0x20 THRE / 0x01 DR); VGA text mode 0xB8000 80×25 with `rep stosd` clear, CRTC cursor via ports 0x3D4/0x3D5 (regs 0x0E/0x0F), `rep movsd` scroll, full UTF-8 state machine with Cyrillic transliteration table and punctuation mapping; PS/2 keyboard polling (0x60/0x64, scancode set 1, shift tracking, 128-entry norm/shift ASCII tables); PIT channel 2 delay (0x43 cmd 0xB0, 0x42 data, gate via 0x61, poll OUT2 bit 5) and **RDTSC calibration against PIT over 23,864 ticks (~20 ms)** → `timer_ns = (rdtsc − boot_tsc) * 1e9 / tsc_hz` (with `lfence` before each `rdtsc`); `qemu_shutdown` writes ACPI S5 to ports 0x604, 0xB004, 0x4004 and isa-debug-exit 0x501.
- **runtime.asm (530)**: bare-metal replacement of syscalls.asm — `mem_init` walks the Multiboot mmap (24-byte entries, type 1), picks the largest usable region below 0xF0000000 not overlapping kernel (`_kernel_end`) or the module, falls back to `mem_upper`; `sys_mmap_anon` = 64-byte-aligned bump allocator with AVX2 `vmovdqa` zeroing + `vzeroupper`; `sys_munmap` = no-op; `sys_write_all` → COM1+VGA `console_write`; `sys_clock_ns` → `timer_ns`; string/format helpers duplicated verbatim.
- **smp.asm (914)**: `smp_init`: read Local APIC base from MSR 0x1B (fallback 0xFEE00000), enable SVR bit 8 (spurious vector 0xFF), read BSP APIC ID; **ACPI MADT discovery**: scan EBDA (`word [0x40E] << 4`) then 0xE0000–0xFFFFF for "RSD PTR " with checksum, walk XSDT (8-byte entries) or RSDT (4-byte) for "APIC" signature 0x43495041, parse MADT type-0 (LAPIC) and type-9 (x2APIC) entries with enabled flags → `ap_apic_ids[]`. `install_trampoline` copies the position-independent **16→32→64 trampoline to physical 0x8000** (SIPI vector 0x08) and pokes `TRAMP_PML4 (0x8F80)` and `TRAMP_ENTRY64 (0x8F88)`, `mfence`. Wake sequence: targeted INIT IPIs (ICR 0x00004500), 10 ms delay, SIPI (0x00004600|0x08), 200 µs, second SIPI to APs not checked in, wait ≤150 ms on `g_smp_online_cpus`; **fallback** if no MADT: broadcast "All Excluding Self" INIT (0xC4500) + SIPI (0xC4600). AP entry (`ap_entry64`): `lock xadd smp_next_tid` to claim tid, private 32 KiB stack, `lgdt/lidt` kernel tables, `popfq 0`, `enable_avx_fpu`, mark `ap_started[]`, `lock inc g_smp_online_cpus`, then a **pure spin-barrier worker loop** (no futex): watch `tp_gen`, run the same ceiling-partitioned `matmul_q8_0_range`/`gqa_attn_range`, store generation into private 64 B slot. `tp_matmul_q8_0`/`tp_gqa_attn`/`tp_shutdown` re-export the Phase-1 ABI with the BSP running tid 0.
- **os_constants.inc (82)**: all port/MMIO/Multiboot/APIC/trampoline constants (see §7).
- **linker.ld (57)**: `ENTRY(_start)`, `. = 0x00100000` (phys=virt 1 MiB), two PT_LOAD phdrs (R+X text, R+W data), `KEEP(*(.multiboot))` first in `.text`, 4 KiB section alignment, `_bss_start/_bss_end` symbols, discard `.eh_frame/.comment/.note`.

### 4.3 03-minigpt-train (7,977 lines)
FP32 mini-GPT (Llama-style: pre-norm RMSNorm, split-half RoPE, causal MHA, SwiGLU, untied LM head; default L=6 D=192 H=6 FF=512, vocab = discovered byte set (65 for TinyShakespeare), B=16 T=128).
- **train_constants.inc (158)**: `SYS_mkdir 83`; SGEMM flags (`BETA_ZERO/BETA_ONE/TRANS_A`); `.gptckpt` header ("AGPT", v1, 64 B); the 1,216-byte `g_trn` training-context layout (hyperparams, 4 arena pointers params/grads/opt_m/opt_v, FP64 AdamW bias powers, per-layer activation offsets `TRN_OFF_*`, scratch buffers, RoPE tables, dataset mmap, RNG, 256-byte vocab tables embedded in the struct).
- **sgemm.asm (828)**: generic `tp_init/tp_shutdown/tp_get_threads/tp_run(fn,arg)` pool (same clone+futex+64 B slot machinery as shared/threads.asm but with a function pointer). `tp_transpose_f32` (row-partitioned). `tp_sgemm(A,B,C,M,N,K,flags)`: 6×16 register-blocked AVX2+FMA micro-kernel — 12 YMM accumulators ymm0–11, k-loop with `vbroadcastss` A scalars into ymm14/15 and two streamed B rows ymm12/13, zero stack traffic in the k-loop, supports NN and TN via stride selection; edge-tile kernel (mr∈1..6, nr∈1..16) with 8-wide + scalar tails; `beta` via load-vs-zero of C. `tp_sgemm_nt`: transposes B into scratch then NN sgemm. Parallelized over disjoint 6×16 output tiles → bit-exact for any thread count. `vzeroupper` before every return.
- **kernels.asm (1,924)**: full inventory in §5. Highlights: `tp_rmsnorm_bwd` is a two-phase parallel kernel (dx per token using cached `inv_rms`; dw accumulated deterministically per 8-channel block sequentially over N); `tp_mha_fwd/bwd` parallel over B·H with an internal dot/saxpy helper pair (`dot_8w`, `saxpy_8w`) that preserve callee registers; `tp_mha_bwd` allocates a **32-byte-aligned dynamic stack buffer dP[T]**; softmax backward is the standard `dS = P·(dP − Σ P·dP)`; `tp_cross_entropy_fwd_bwd` computes in-place `d_logits = (p − y)/N` and FP64 mean loss; `tp_grad_norm` accumulates FP64 per-thread partials in 64 B slots; `tp_adamw_range` is decoupled AdamW with precomputed `decay_mult = 1−lr·wd` and `step_size = lr·inv_bc1`; `init_normal_f32` = FP64 Box–Muller over xorshift64*; `compute_lr` = linear warmup + cosine decay with min_lr = 0.1·max_lr.
- **model.asm (1,700)**: `gpt_init_layout` (dims, att_scale, BT, float-offset parameter table `TRN_LOFF_*`, 4-region parameter arena for train / 1 for sample-only, per-layer LACT activation blocks with 13 offsets, global arena of ~25 buffers, relocation loop, RoPE table precompute per position), `gpt_init_weights` (std=0.02, residual projections scaled 0.02/√(2L), norm weights 1.0 — deterministic Box–Muller from seed 42), `gpt_free`, `gpt_forward` (embedding copy → per layer: rmsnorm → 3× `tp_sgemm_nt` Q/K/V → `tp_rope_batch` → `tp_mha_fwd` → o-proj sgemm_nt + `vec_add3` residual → ln2 → 2× sgemm_nt gate/up → `tp_swiglu_fwd` → down sgemm_nt + residual → final RMSNorm → lm-head sgemm_nt → `tp_cross_entropy_fwd_bwd`), `gpt_backward` (zero grads → lm-head dW via `SGEMM_TRANS_A|BETA_ONE` + dTMP → final-norm bwd → reverse layer loop with the exact transpose-pair pattern for every weight (dW = dYᵀ@X accumulate-on, dX = dY@W) → embedding **sequential scatter-add** for determinism), `gpt_adamw_step` (global L2 clip `clip/(norm+1e-6)`, FP64 bias powers, selective weight decay: 1D norm tensors wd=0, 2D tensors wd=0.1 — via `ADAMW_SPAN` macro), `gpt_sample` (sliding-window T, argmax or top-p, TUI capture hook `tui_sample_push_byte`).
- **tui.asm (1,445)**: `tui_isatty_stdout` via raw `ioctl(1, TCGETS=0x5401)`; ANSI escape sequences; 80×24 buffered frame rendered in **one `write()` syscall**; UTF-8 Braille sub-pixel loss-curve plotting (`braille_bits` table, `set_braille_px`), rounded-box drawing, live metrics and sample box; also an ASCII fallback (`tb_ascii`) for non-UTF8 terminals.
- **main.asm (1,922)**: `_start` CLI (`--data --save --load --dump-debug --steps --seq --batch --dim --layers --heads --hidden --lr --wd --grad-clip --threads --eval-every --eval-batches --log-every --sample-every --sample-tokens --seed --tui/--plain --temp --topp --prompt --sample-only`), auto char-vocab discovery (sorted unique bytes → id_to_byte/byte_to_id), `load_dataset` (mmap + byte encode + 90/10 split), `sample_batch` (xorshift64* windows), training loop (warmup+cosine LR via `compute_lr`, forward+backward+adamw, val eval every N, periodic sampling, TUI records), `save_checkpoint`/`load_checkpoint` (`.gptckpt`: 64 B header + params + vocab tables + rng/step; uses `SYS_openat_wr`/`SYS_write_all` and `SYS_mkdir` for the checkpoint dir), `eval_val_loss`, and `dump_debug_*` writers that emit per-tensor fp32 dumps consumed by `scripts/verify_train_ref.py`.

### 4.4 04-ring1-kernel-surgeon (~2,600 lines C+asm + Python tree)
**Concept:** Type-1 AMD SVM hypervisor at physical 0x200000–0x400000 (2 MiB, linked by `hv/linker.ld` with an `ASSERT` that the arena is exactly 2 MiB) that intercepts guest `#PF`/`#DE`/`#UD`/CPUID/MSR/VMMCALL, walks guest page tables, and either re-injects, live-patches guest memory, or freezes the guest — with an embedded MiniCPM5-2B Q4_K_M engine (2 GiB read-only NVDIMM at phys 0x100000000) running across 24 bare-metal AP cores in a 64 MiB arena at 0x70000000.

- **hv/boot.asm (193)**: Multiboot2 header (0xE85250D6) with framebuffer tag (1280×720×32) and module-alignment tag; 32-bit → 64-bit long mode with an **0..8 GiB identity map** (8 PDPT entries / 4096 2-MiB pages, so the 4–6 GiB NVDIMM is host-mapped), CR0 with NE|MP (clears NW/CD/EM/TS), EFER LME|NXE, 64-bit GDT **with a TSS descriptor and `ltr`**, then `hv_main(magic, mbi)`.
- **hv/svm_asm.asm (175)**: `svm_vmrun(guest_vmcb_pa, host_vmcb_pa, GuestRegs*)` — `clgi`, `vmsave` host, `vmload` guest, load/store all 16 GPRs around the `vmrun`, restore host. Plus `read_msr/write_msr`, `read_tsc`, `cpuid_raw` (4-output wrapper), `flush_host_tlb` (self-referential `mov cr3`), `enable_avx2_cpu` (same CR0/CR4/XCR0=7 dance), `xsave_state/xrstor_state` (XSAVE/XRSTOR with `eax=7, edx=0`, `vzeroupper` before XRSTOR), `get/set_xcr0`.
- **hv/ap_trampoline.asm (97)**: relocatable 16→32→64 trampoline at 0x8000 with a control block at 0x8F00 (host_pml4, ap_c_entry, stack_top, tid, GDTR) — same technique as 02/smp.asm but with NXE and a C entry function.
- **hv/main.c (311)**: `hv_main` — serial + framebuffer init, Multiboot2 tag walk, `svm_check_and_enable` (CPUID 0x80000001 ECX[2]; `MSR_VM_CR 0xC0010114` SVMDIS check; CPUID 0x8000000A rev/feature report; set `EFER.SVME` + `MSR_VM_HSAVE_PA 0xC0010117`), VMCB construction (intercept exception vectors 0/6/8/14 = #DE/#UD/#DF/#PF, `INTERCEPT_CPUID|MSR_PROT|SHUTDOWN|VMRUN|VMMCALL`, MSRPM bitmap intercepting only RDMSR/WRMSR on EFER 0xC0000080, `np_enable=1`, `n_cr3` from NPT, `guest_asid=1`, `tlb_control=3`, PAT 0x0007040600070406, guest CR0=0x80050033, CR4=0x20 (PAE), EFER=LME|LMA|NXE|SCE|SVME, RIP=0x01000200 `startup_64`, RSI=0x00600000 boot_params), then the `svm_vmrun` loop handling: #PF fast re-inject when CPL≠0 or CR2≥0x1000 via `eventinj`; #DE/#UD re-inject for CPL≠0; surgeon pipeline for Ring-0 NULL-deref/ud2; CPUID interception (hide SVM bit; advertise "Ring1Surgeon" at leaf 0x40000000); EFER RDMSR/WRMSR masking SVME; VMMCALL hypercalls (RAX 0x53555247 "SURG" status → RBX=heals, RCX=cores, RDX=llm_ready; 0x53555248 HUD redraw; 0x53555249 hint ingest with the packed `R1ContextHint` struct); NPT-fault (#NPF) isolation-violation logging.
- **hv/npt.c (127)**: builds the AMD Nested Page Table (PML4/PDPT/4×PD, all `P|W|U` because NPT treats guest as user), maps only 0..4 GiB, **unmaps** the hypervisor arena (0x200000–0x400000) and the LLM arena (0x70000000–0x74000000) so Ring 0 cannot touch them, maps the >4 GiB framebuffer BAR via `host_ensure_mapped` on the *host* tables; `guest_gva_to_gpa` 4-level guest page-table walk (1GiB/2MiB/4KiB page sizes) and byte-wise `guest_read_gva/guest_write_gva` (the patch write path bypassing guest CR0.WP).
- **hv/smp.c (154)**: LAPIC MMIO at 0xFEE00000 (ICR 0x300/0x310), per-AP INIT+SIPI with TSC delays and online-mask check-in, control block at 0x8F00, AP stacks at 0x73E00000 (32×64 KiB inside the isolated arena), C11-atomics generation dispatch `r1_smp_dispatch(fn, ctx)`; wipes the trampoline page before Linux boots.
- **hv/surgeon.c (393)**: fault pipeline — reads original instruction bytes via guest page walk, calls `r1_llm_*` (XSAVE buffer at 0x73DF0000 wraps the guest FPU state around AVX2 inference), renders the HUD, and applies `PATCH_BYTES` via `guest_write_gva` or delegates (`PASS_TO_LINUX` re-inject) / freezes (`HALT_FOR_DUMP`).
- **hv/x86_decode.c (220)**: static x86-64 instruction-length decoder (legacy prefixes, REX, 1-byte/0F/0F38/0F3A opcodes, ModRM/SIB/disp/imm, Group 3) used to validate patch byte-exactness.
- **hv/llm_engine.c (898) + llm_engine.h**: freestanding C AVX2+FMA+F16C engine for **GGUF Q4_K (144 B block) and Q6_K (210 B block)** dot products — `_mm256_fmadd_ps`, `_cvtsh_ss` (F16C), scalar freestanding `hv_expf/hv_sincos_d/hv_log_d/hv_pow_d`; full MiniCPM5-2B forward (token embedding, RoPE, GQA attention, RMSNorm, SwiGLU) with a `.r1m` pack header; identical code runs in host unit tests and bare-metal.
- **hv/linux_boot.c (337)**: builds the Linux x86-64 boot protocol "zero page" at 0x600000: `screen_info` with VIDEO_TYPE_EFI + GOP geometry (so built-in efifb binds), `acpi_rsdp_addr`, e820_table copied from Multiboot2 with the 2 MiB hypervisor arena carved out as E820_RESERVED, cmdline at 0x601000 (`console=tty0 console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 nokaslr panic=0`), relocates vmlinuz to `pref_address` 0x01000000 and initramfs to 0x08000000 (bounce-buffer copy), builds guest initial page tables at 0x610000.
- **hv/fb.c/serial.c**: linear 32-bpp framebuffer drawing (font8x16) and COM1 + `hv_memset/memcpy/memmove/kprintf`.
- **guest/crash_mod/surgeon_crash.c**: Linux 5.15 kernel module (kbuild) exposing `/proc/surgeon_crash` (`pf|de|ud|extable|danger|status|hud`); sends a packed `r1_ctx_hint` via inline-asm `vmmcall`; detects the hypervisor via CPUID leaf 0x40000000 signature; `danger` case holds a spinlock during the fault (proves `HALT_FOR_DUMP`).
- **guest/bench_mod/surgeon_bench.c**: Ring-0 verifier postcondition module (`/proc/surgeon_bench`) — canary buffers, lock depth, return contract, repeat-call checks.
- **verifier/kvm_verifier.py**: 3-tier verifier: L1 schema + Capstone x86-64 static safety (a forbidden-mnemonic set: jmp/call/ret/int/syscall/sysret/…), L2 safety-contract policy, L3 real QEMU/KVM Linux 5.15 execution with `surgeon_bench.ko` postconditions; SQLite cache; reward +1/0/−1/−2 (−2 for dangerous patches).
- **training/**: LoRA SFT (`sft_minicpm5.py`) and GRPO RL (`grpo_minicpm5.py`, KVM-verified rewards) for MiniCPM5-2B, `eval_model.py` (pass@1 splits), `tb_logger.py`, YAML configs. **dataset/**: 48-pilot + 600-scenario JSONL corpora (356/122/122 split), scenario generators, DeepSeek distillation script. **dashboard/server.py**: FastAPI telemetry. **scripts/**: `run_qemu.sh` (nested SVM: `-machine q35,accel=kvm,nvdimm=on -cpu EPYC,+svm`, OVMF, VNC), `run_demo_vnc.sh`, `mkiso.sh` (GRUB UEFI Multiboot2 ISO), `build_initramfs.sh`/`build_verifier_initramfs.sh` (busybox), `export_gguf.sh` + `pack_r1model.py` (GGUF → 2 GiB `.r1m` NVDIMM image), `test_r1_llm.c` (host-side engine test), `verify_stage1.py`/`verify_stage3.py` (end-to-end nested-SVM verification).

### 4.5 05-ebpf-jev (~2,600 lines C+BPF+Python)
- **bpf/ebpf_jev.bpf.c (257)**: four `lsm/*` hooks (`task_alloc`, `bprm_check_security`, `file_open`, `socket_connect`) plus a `tp_btf/sched_process_fork` telemetry probe. Maps: `models_map` (2-slot array for atomic weight hot-swap with a `readers` counter + `active_slot`), per-CPU `scratch_map`, hash maps for protected objects/binary classes/cgroups/allowlisted destinations, `BPF_MAP_TYPE_TASK_STORAGE` for the 32-byte `h[32]` recurrent state (carried across fork/exec), 4 MiB `BPF_MAP_TYPE_RINGBUF`. Recurrent forward runs via **`bpf_loop`** callbacks (`jev_gram` ×62 for FNV-1a 3-gram embedding accumulation, `jev_hidden` ×64, `jev_head` ×4); GBDT mode evaluates 32 trees × depth-4. Decision: `-EPERM` return when `deterministic_floor_deny || (exfil_risk ≥ thresh_deny && uncertainty ≤ max_uncertainty)`. Modes: noop / rule_fsm / oblivious_gbdt / stateless_mlp / recurrent_jev.
- **bpf/ebpf_jev_common.h (90)**: the frozen 21,280-byte `struct jev_model_weights` ABI (magic 0x4A455631 "JEV1", shifts, emb[1024][16] i8, W1[64][64] i8, b1[64] i32, W2[4][64] i8, b2[4] i32, sigmoid_lut[256] u8) and the bit-exact integer math (`jev_hidden`: u32 accumulate of i8×i8, `>>shift1`, ReLU, clamp; `jev_head`: `>>shift2` + 256-entry LUT).
- **src/warden.c (234)**: libbpf loader/attacher (cgroup-scoped), model packing/validation, double-buffered hot-swap (`wait for readers==0`, swap slot, bump generation), Unix control socket, ringbuf drain.
- **src/parity_check.c (49)**: replays 500 JSON parity vectors through the C forward — byte-identical to Python and eBPF (0-LSB parity).
- **src/latency.c (29)**: 10,000-UDP-connect p50/p99 hook-latency benchmark (expects EPERM).
- **ml/**: `fixed_point.py` (numpy dtype-correct 21,280 B codec; forward = int32 matmul + arithmetic shift + clip; FNV-1a 3-gram embedder; exports `ebpf_jev_weights.h`), `neural.py` (PyTorch QAT with float master weights + STE + exact integer forward in the loss), `trees.py` (GBDT), `generate_dataset.py` (workflow synthesis), `evaluate.py`, `align.py` (10-second CPU-aligned legacy replay distillation), `parity.py` (fixture generator + compiled-C parity runner), `report.py`, `train_and_eval.py`. `ml/out/` ships the pretrained 21,280 B model bin, `ebpf_jev_weights.h`, metrics and parity vectors.
- **demo/**: curses HUD (`tui_hud.py`), loopback listeners, 4 scenario scripts (normal dev, .env load, fork-chain exfil, weight hot-swap shell script). **testbed/**: disposable Debian-trixie Linux 6.12.118 KVM VM (root.ext4 + vmlinuz + initrd, `run_vm.sh` with virtfs 9p workspace mount and `lsm=...,bpf` cmdline), `guest-init`, split-screen demo, `verify.sh`/`verify.py` (7 live acceptance checks) and `verify_demo.py`.
- **SPEC_CONTRACT.md**: freezes the exact integer math contract (documented in §6.5).

### 4.6 scripts/ (root)
- **export_weights.py (382)**: HuggingFace safetensors (BF16→f32) + `tokenizer.json` → `.asmbin`. Q8_0 per-row split quantization with fp16 or fp32 scales; builds the Fibonacci-hashed 524,288-slot BPE merge table (load 0.289); 64-byte alignment of every section/row; header/flags; verifies tied embeddings bit-identical.
- **test_math.py (149)**: drives `build/test_math` with fixed+random vectors, computes NumPy references (incl. an *exact* Q8_0×Q8_0 integer reference for FAST_Q8=1), asserts tolerances (<1e-6 math kernels, <1e-12 rope freqs, <1e-5 matmul).
- **verify_ref.py (458)**: independent NumPy `.asmbin` interpreter + optional PyTorch FP32 model; compares tokenizer, prefill logits, and 64 greedy tokens against the asm binary (`--dump-logits` + `--print-tokens` protocol).
- **verify_os.py (556)**: Phase-2 suite: boots `asm-llm-os.elf` under QEMU/KVM over serial, parses VGA/serial markers with regex, asserts **token-exact parity vs Phase 1** across 5 prompts and 1..32 vCPUs, benchmarks tok/s, captures VGA (`-device VGA` + VNC screendump) for the PNGs in `assets/`.
- **verify_train_ref.py (459)**: PyTorch CPU (CUDA masked) reference for Phase 3: CE-loss parity, per-tensor gradient check over all 21 tensors (cosine >0.99999, max_abs <1e-4), 10-step AdamW+clip trajectory check, and multi-thread determinism (1/8/16 threads exact).
- **mkiso.sh (173)**: GRUB Multiboot-1 ISO builder — Path A: `grub-mkrescue` BIOS+UEFI hybrid; Path B: `grub-mkstandalone` + **pure-Python FAT16 ESP image** + xorriso (no mtools/root); embeds the model as a Multiboot `module` and passes cmdline.

---

## 5. Function inventory of the large .asm files

### shared/math.asm (876) — 15 exports (table in §3)
`fast_expf_avx2, fast_expf_scalar, fast_sincos_f64, fast_sincosf, log_f64, exp_f64, init_rope_freqs, compute_rope_cs, rope_apply_avx2, rmsnorm_avx2, softmax_avx2, silu_mul_avx2, vec_add_avx2, argmax_f32, sample_top_p`.

### shared/matmul.asm (793) — 5 exports
`matmul_set_fp16, quantize_x_q8_0 (FAST_Q8=1), dequant_row_q8_0, matmul_q8_0_range, dot_f32_avx2, saxpy_f32_avx2`.

### shared/transformer.asm (985) — 4 exports
`g_ctx, model_init, model_free, transformer_forward, gqa_attn_range (FAST_Q8=1)`.

### shared/tokenizer.asm (236) — 3 exports
`tok_encode_bpe, tok_build_chat_prompt, tok_write_stdout`.

### shared/threads.asm (439) — 4 exports
`tp_init, tp_shutdown, tp_matmul_q8_0, tp_gqa_attn` (+ internal `worker_entry`).

### shared/syscalls.asm (371) — 17 exports
`sys_openat_ro, sys_openat_wr, sys_close, sys_fstat, sys_mmap_file, sys_mmap_anon, sys_munmap, sys_write_all, sys_clock_ns, sys_exit_group, str_len, str_eq, parse_u64, parse_f32, write_cstr, write_u64, write_f64_2dp`.

### 03-minigpt-train/kernels.asm (1,924) — 17 exports + 2 internal
| Export | One line |
|---|---|
| `zero_f32_avx2` | zero float array (32/8/1-wide tails) |
| `vec_add_f32_avx2` | dst += src |
| `vec_add3_f32_avx2` | dst = a + b |
| `tp_rmsnorm_fwd` | parallel RMSNorm + inv_rms cache, partitioned over tokens |
| `tp_rmsnorm_bwd` | 2-phase: dx per token (dot(dy·w,x), c=dot·r²/D) + dw per 8-channel block, sequential over N |
| `tp_rope_batch` | batched split-half RoPE fwd/bwd (`is_bwd` flips the sin sign) over [B,T,H,hd] |
| `tp_mha_fwd` | causal MHA fwd, parallel over B·H: dot(q,k)·scale → softmax → p·v accumulation |
| `tp_mha_bwd` | 3-pass causal MHA bwd: dP/dV, softmax-bwd dot, dS; dQ/dK accumulation; 32B-aligned stack dP[T] |
| `tp_swiglu_fwd` | overflow-free SiLU(g)·u (same exp(−|g|)/blend trick as shared/math) |
| `tp_swiglu_bwd` | cancellation-free dsilu: sig and 1−sig both blended from e, `vfmadd213ps` for 1+g·oms |
| `tp_cross_entropy_fwd_bwd` | max-subtract softmax-CE, FP64 mean loss, in-place (p−y)/N |
| `tp_grad_norm` | FP64 per-thread SS partials → sqrt → f32 L2 norm |
| `tp_vec_scale` | parallel in-place scale (used for grad clip) |
| `tp_adamw_range` | decoupled AdamW (decay_mult, step_size, inv_bc2 precomputed; 8-wide + scalar tail) |
| `rng_next_u64` | xorshift64* step |
| `init_normal_f32` | Box–Muller normal fill (FP64) from xorshift64* |
| `init_ones_f32` | fill 1.0 (RMSNorm weights) |
| `compute_lr` | linear warmup + cosine decay (min_lr=0.1·max_lr), FP64 |
| internal `dot_8w` / `saxpy_8w` | register-preserving dot/saxpy for nested parallel kernels |

### 03-minigpt-train/sgemm.asm (828) — 7 exports
`tp_init, tp_shutdown, tp_get_threads, tp_run, tp_transpose_f32, tp_sgemm, tp_sgemm_nt` (+ `sgemm_worker`/`transpose_worker`/generic `worker_entry` internals; 6×16 micro-kernel + edge kernel inline in `sgemm_worker`).

### 03-minigpt-train/model.asm (1,700) — 7 exports
`g_trn, gpt_init_layout, gpt_init_weights, gpt_free, gpt_forward, gpt_backward, gpt_adamw_step, gpt_sample`.

### 01-qwen3-inference/main.asm (1,029) — 1 export
`_start` (internals: `run_tokens, read_stdin_line, pick_next_token, write_tok_csv_stderr`).

### 01-qwen3-inference/test_math.asm (222) — 1 export
`_start` (internals: `read_all`).

### 02-baremetal-os
- boot.asm: `_start (32-bit), long_mode_start, check_cpu_features, enable_avx_fpu, idt_setup_and_load, idt_load, isr_common, isr_stub_0..31` + data `gdt64/gdt64_ptr/idt64_ptr/isr_stub_table/pml4_table/pdpt_table/pd_tables/idt64/bsp_stack`.
- drivers.asm: `serial_init, serial_putc, serial_try_getc, vga_clear, vga_set_color, vga_putc_utf8, console_write, console_write_cstr, console_putc, console_readline, ps2_try_getc, pit_delay_us, timer_init, timer_ns, qemu_shutdown` (+ internals `vga_update_cursor, vga_scroll, vga_emit_ascii, pit_wait_ticks`).
- kernel.asm: `kernel_main` (+ `run_inference, pick_next_token, write_tok_csv, print_boot_banner, read_cpu_brand, parse_cmdline`).
- runtime.asm: `mem_init, sys_mmap_anon, sys_munmap, sys_write_all, sys_clock_ns, str_len, str_eq, parse_u64, parse_f32, write_cstr, write_u64, write_f64_2dp, write_hex64_raw`.
- smp.asm: `smp_init, ap_entry64, tp_shutdown, tp_matmul_q8_0, tp_gqa_attn` (+ `apic_wait_icr, apic_send_ipi, install_trampoline, acpi_discover_madt, find_rsdp_in_range` + 16/32/64-bit `ap_trampoline_*` block).

---

## 6. Numeric representation (per project)

| Project | Weights | Activations | Other precision | Conversion |
|---|---|---|---|---|
| 01 / 02 | **Q8_0**: int8 ∈ [−127,127] in 32-blocks, per-block fp16 (v2) or fp32 (v1) scales, row-split layout | FP32 in registers/memory. FAST_Q8=1: activations additionally quantized to Q8_0 per matmul (`quantize_x_q8_0`, INT8×INT8 integer dot → int32 → `vcvtdq2ps` → fp32 FMA with scale products) | RoPE inv_freq/cos/sin computed in **FP64** then stored fp32; loss/logits fp32 | `vcvtph2ps` (F16C) for fp16 scales; `vpmovsxbd`+`vcvtdq2ps` for int8; `vcvtsi2ss/sd`, `vcvtss2sd` |
| 03 | FP32 everywhere (params, grads, AdamW m/v) | FP32 | FP64 for: CE mean loss, grad-norm accumulation, AdamW βᵗ powers, LR schedule, Box–Muller, RoPE tables | `vcvtss2sd/vcvtsd2ss`, `vcvtps2pd/vfmadd231pd` |
| 04 | GGUF **Q4_K** (144 B blocks: fp16 d/dmin + 12 u8 scales + 128 nibbles) and **Q6_K** (210 B) | FP32 (C, `_mm256_fmadd_ps`) | fp16→fp32 via F16C `_cvtsh_ss`; scalar C exp/sincos/log in FP64 intermediates | `_mm256_cvtepu8_epi32`, `_mm256_cvtepi32_ps`, nibble extraction `_mm_and_si128/_mm_srli_epi16/_mm_slli_epi16/_mm_or_si128` |
| 05 | **Pure INT8 / fixed point**: i8 weights, i32 biases, u32 accumulator (two's-complement wrap is part of the contract), arithmetic `>> shift1/shift2/emb_shift`, clamp to i8, 256-entry u8 sigmoid LUT | i8 in[64] (x[32] features + h[32] state) | none — 0 floats, enforced by eBPF verifier | none needed; parity is defined as **0-LSB bit-exact** between Python/numpy int32 math, userspace C, and BPF |

Storage formats: `.asmbin` v1/v2 (01/02, mmap'd, 64B-aligned), `.gptckpt` (03), `.r1m` NVDIMM image (04, wraps a GGUF), `ebpf_jev_model.bin` (05, fixed 21,280 B struct).

---

## 7. Threading model & SMP

- **shared/threads.asm (01)**: raw `clone()` (CLONE_VM|FS|FILES|SIGHAND|THREAD → real threads sharing address space, no TLS setup), 64 KiB mmap stacks, hybrid spin-then-futex: 200 k `pause` iterations, then `lock inc tp_waiters` + recheck + `futex(FUTEX_WAIT_PRIVATE)` — "Dekker fence" to avoid sleeping while work is being published. Completion = plain TSO store into a per-worker 64-byte cache-line slot (documented as avoiding cross-CCX atomic contention on EPYC). Master uses `lock xadd` on a generation counter + `futex WAKE_PRIVATE ALL`, spins on each slot, `lfence` at the barrier exit. Determinism comes from the ceiling-balanced row partition (each row computed exactly once by one thread, per-row fp32 accumulation order fixed).
- **02-baremetal-os/smp.asm**: no OS threads at all. BSP boots physical APs (ACPI MADT discovery → INIT-SIPI-SIPI through Local APIC MMIO) with a 16→32→64 trampoline at physical 0x8000; APs run a pure **spin-barrier** worker loop (no futex — there is no kernel). Same cache-line slot completion, same partition math → bit-identical to Phase 1. Second-SIPI retry and a broadcast-IPI fallback when MADT is absent. `pause` everywhere; `lock xadd` only for tid claim and online count; `lfence` before barrier exit; `mfence` after trampoline mailbox writes.
- **03-minigpt-train/sgemm.asm**: identical clone+futex pool but generic (`tp_run(fn,arg)` function-pointer dispatch); parallelism over disjoint SGEMM output tiles and over kernel work items; FP64 per-thread partials for grad-norm.
- **04 hv/smp.c**: same LAPIC INIT-SIPI flow in C with C11 atomics (`__atomic_*`, `__sync_*`); generation-counter dispatch; APs hidden from Linux (guest `nr_cpus=1`); trampoline wiped before guest boot.
- **05**: no threads; per-CPU scratch via `BPF_MAP_TYPE_PERCPU_ARRAY`; cross-CPU state only via task storage and map atomics (`__sync_fetch_and_add` for readers/dropped counters).

**Memory-ordering note for porting:** the correctness of the "plain store to own cache line" completion protocol rests on **x86-TSO** (a normal store acts as release, a normal load as acquire). On ARM this requires explicit `dmb ish`/ldar/stlr or acquire/release atomics at each slot access — a semantic, not just syntactic, port issue.

---

## 8. Code-quality observations

- **Size discipline:** Phase-1 ELF 14,712 B; Phase-2 kernel 24,252 B; Phase-3 32,944 B; Phase-4 hypervisor 75,424 B; Phase-5 model 21,280 B. The shared core is ~3,857 lines; the entire asm corpus ~17k lines.
- **Comments:** unusually dense for assembly — every file has a header block documenting ABI, layout, and rationale; stack-frame layouts are annotated (`; [rsp + 16] = layer_idx l`); register-clobber contracts are explicit ("Clobbers ONLY ymm0..ymm5").
- **Verification culture is the standout feature:** every kernel has an independent reference and a test harness:
  - `test_math.asm` + `test_math.py` — unit-level SIMD/math parity (raw binary stdin/stdout protocol).
  - `verify_ref.py` — end-to-end logits/token parity for Phase 1 (NumPy + PyTorch).
  - `verify_os.py` — Phase 1 vs Phase 2 token-exact parity, SMP determinism 1..32 vCPU, benchmarks, VGA screenshots.
  - `verify_train_ref.py` — Phase 3 per-tensor gradients (21 tensors), AdamW trajectory, thread determinism.
  - 04: `kvm_verifier.py` (Capstone static + policy + real KVM execution), `verify_stage1/3.py`, golden self-test.
  - 05: `parity.py`/`parity_check.c` (500 vectors, Python↔C↔eBPF 0-LSB), `testbed/verify.py` (7 live checks), `latency.c`, eval reports committed in `ml/out/`.
- **Determinism engineering:** ceiling-balanced static partitions; private per-head attention score buffers; sequential (single-threaded) reduction for embedding scatter-add, CE mean, and dw accumulation; FP64 accumulators where fp32 drift would show; single-write buffered TUI.
- **Consistency quirks:** duplicated helpers between `shared/syscalls.asm` and `02/runtime.asm` (intentional ABI shim); duplicated thread-pool code between `shared/threads.asm` and `03/sgemm.asm` (phase 3 predates the shared pool); minor comment drift (e.g. `f_min_p` comment math); `02/kernel.asm` serial_putc comment block self-corrects mid-comment. No build warnings; `-Werror` in 04.
- **Repo hygiene:** `.gitignore` excludes models/checkpoints/build artifacts; `assets/` has two PNG captures; binaries under `05/ml/out/` are committed (pretrained model + metrics) so 05 works out of the box.

---

## 9. Porting-relevant x86-specific constructs (exhaustive)

### 9.1 Privileged instructions, system registers, modes
| Construct | Where | Notes |
|---|---|---|
| `cli`, `cld`, `hlt`, `sti`(absent) | 02/boot.asm, 02/kernel, 02/smp, 04/boot, 04/smp.c, 04/main | bare-metal idle/halt loops |
| `lgdt`, `lidt`, `ltr`, far jumps `jmp 0x08:label`, segment reloads (`mov ds/es/ss/fs/gs, ax`) | 02/boot.asm, 02/smp.asm (trampoline + ap_entry64), 04/boot.asm (GDT with TSS), 04/ap_trampoline.asm | selectors 0x08/0x10/0x18/0x20; GDT entries hard-coded as 64-bit constants (0x00AF9A000000FFFF etc.) |
| `rdmsr`/`wrmsr` | 02/boot.asm (IA32_EFER 0xC0000080 LME), 02/smp.asm (IA32_APIC_BASE 0x1B), 04/svm_asm.asm (`read_msr/write_msr` helpers), 04/main.c (VM_CR 0xC0010114, VM_HSAVE_PA 0xC0010117, EFER) | ARM: system register access via MSR/MRS |
| `cpuid` | 02/boot.asm (`check_cpu_features` leaves 1 & 7), 02/kernel.asm (brand 0x80000002–4), 04/svm_asm.asm (`cpuid_raw`), 04/main.c (SVM 0x80000001, 0x8000000A, leaf 0x40000000 signature), guest modules | leaf-by-leaf feature gating (AVX2/FMA/F16C/XSAVE) |
| `rdtsc` (+ `lfence` serialization) | 02/drivers.asm (`timer_init`, `timer_ns`), 02/boot.asm (boot tsc), 04/svm_asm.asm (`read_tsc`), 04/smp.c (delays) | time base; ARM: CNTVCT_EL0 |
| `xgetbv`/`xsetbv` (XCR0=7) | 02/boot.asm `enable_avx_fpu`, 04/svm_asm.asm | OS AVX enable; ARM has no XCR0 (NEON always-on) |
| `xsave`/`xrstor` (eax=7) | 04/svm_asm.asm `xsave_state/xrstor_state`, 04/surgeon.c (XSAVE buffer 0x73DF0000) | guest FPU isolation around hypervisor AVX2 inference |
| `fninit`, `ldmxcsr 0x1F80` | 02/boot.asm | x87 init + round-nearest, exceptions masked |
| AMD SVM: `vmrun`, `vmload`, `vmsave`, `clgi`, `vmmcall` | 04/svm_asm.asm, 04/main.c, guest modules (inline `asm volatile("vmmcall")`) | the entire project-4 concept; VMCB layout, MSRPM bitmap, eventinj fields, ASID/TLB control, PAT value |
| Linux `syscall` instruction | shared/syscalls.asm, shared/threads.asm, 01/main.asm, 03/main.asm, 01/test_math.asm | syscall numbers are the Linux x86-64 ABI set (see constants.inc); ARM64 uses different numbers (openat 56 vs 257, clone 220 vs 56, futex 98 vs 202, mmap 222 vs 9, etc.) |
| `pause`, `lfence`, `mfence`, `lock` prefix (`lock xadd/inc/dec`) | all thread pools, SMP spin loops, 02/smp.asm | ARM: `yield`/`isb` for pause; `dmb ish` for the fences; `ldadd` atomics; **TSO→weak ordering semantic change** (§7) |
| `rep stosd`, `rep movsb`, `rep movsd` | 02/boot.asm (bss/page-table zeroing), 02/drivers.asm (VGA clear/scroll), 02/smp.asm (trampoline copy), 04/boot.asm, 04/smp.c (via C loops) | trivial to port (memcpy/memset) |
| `in al, dx` / `out dx, al|ax` (port I/O) | 02/drivers.asm: COM1 0x3F8–0x3FD; VGA CRTC 0x3D4/0x3D5; PS/2 0x60/0x64; PIT 0x42/0x43/0x61 + gate 0x61; ACPI shutdown 0x604/0xB004/0x4004/0x501 | all classic-PC legacy I/O; ARM servers have none of these |

### 9.2 Memory maps, MMIO, hardcoded addresses
| Address | User | Meaning |
|---|---|---|
| 0x000B8000 | 02/drivers.asm | VGA text buffer (80×25×2) |
| 0x3F8..0x3FD, 0x3D4/0x3D5, 0x60/0x64, 0x42/0x43/0x61, 0x604, 0xB004, 0x4004, 0x501 | 02/drivers.asm, os_constants.inc | legacy I/O ports |
| 0xFEE00000 (+0x020 ID, 0x0F0 SVR, 0x280 ESR, 0x300/0x310 ICR) | 02/smp.asm, 04/smp.c | Local APIC MMIO; 2 MiB pages at 0xFE000000+ marked UC for it |
| 0x40E (BDA), EBDA, 0xE0000–0xFFFFF | 02/smp.asm | RSDP scan (BIOS legacy areas) |
| 0x00100000 | 02/linker.ld | kernel link/load address (phys=virt) |
| 0x00008000, 0x8F80, 0x8F88 | 02/smp.asm | AP trampoline + mailbox |
| 0x00008000, 0x8F00–0x8F28 | 04/ap_trampoline.asm, 04/smp.c | AP trampoline + control block |
| 0x00200000–0x00400000 | 04/linker.ld, 04/npt.c, 04/linux_boot.c | hypervisor arena (NPT-unmapped, E820_RESERVED) |
| 0x00600000/0x601000/0x602000/0x603000/0x60F000/0x610000 | 04/linux_boot.c | boot_params/cmdline/RSDP/GDT/stack/guest page tables |
| 0x01000000, 0x01000200, 0x08000000, 0x18000000 | 04/linux_boot.c | vmlinuz pref_address, startup_64, initramfs, bounce buffer |
| 0x70000000–0x74000000, 0x73DF0000, 0x73E00000 | 04/npt.c, 04/surgeon.c, 04/smp.c | LLM arena, XSAVE buffer, AP stacks (NPT-unmapped) |
| 0x100000000 (4 GiB) | 04/surgeon.c, 04/boot.asm | 2 GiB NVDIMM model (host-mapped, guest-NPT-unmapped) |
| page-table flags 0x83 / 0x9B / 0x07 / 0x87, PS bit 7, PWT/PCD bits 4/3 | 02/boot.asm, 04/boot.asm, 04/npt.c | 2 MiB huge-page identity maps; UC for MMIO; NPT P|W|U |
| Multiboot1 header 0x1BADB002 / bootloader magic 0x2BADB002; Multiboot2 0xE85250D6 | 02/boot.asm, 04/boot.asm | boot protocol headers |
| QEMU-specific device ports | 02/drivers.asm `qemu_shutdown` (PIIX4 PM 0x604, Bochs 0xB004, VBox 0x4004, isa-debug-exit 0x501) | guest poweroff |
| `boot_params` zero-page / `setup_header` 0x01F1 / `screen_info` VIDEO_TYPE_EFI | 04/linux_boot.c | Linux x86-64 boot protocol layout |

### 9.3 SIMD (exact instruction inventory)
- **AVX2+FMA+F16C (256-bit) is the baseline everywhere in the math code.** Observed instructions: `vmovups/vmovss/vmovsd/vmovdqa/vmovdqu/vmovq/vmovd/vmovapd`, `vbroadcastss/vpbroadcastd/vpbroadcastw/vpbroadcastb`, `vfmadd231ps/ss/sd/pd`, `vfmadd213ps/sd`, `vfnmadd231ps/sd`, `vaddps/ss/addsd/vsubss/subps`, `vmulps/ss/sd`, `vdivps/ss`, `vsqrtss`, `vcmpps` (imm 13/14 = GE_OS/GT_OS), `vucomiss/vucomisd`, `vmaxps/ss`, `vminps`, `vandps/vxorps/vxorpd`, `vblendvps`, `vroundps/roundsd 0` (round-to-nearest-even), `vextractf128`, `vinsertf128`, `vhaddps/vhaddpd`, `vshufps`, `vpermilps` (0x00/0x55/0xAA/0xFF), `vpermd`, `vcvtdq2ps/vcvtps2dq/vcvtsi2ss/vcvtsi2sd/vcvtss2sd/vcvtsd2ss/vcvtsd2si/vcvttsd2si/vcvtps2pd`, `vcvtph2ps` (F16C), `vpmovsxbd` (SSE4.1-style sign-extend byte→dword), `vpabsb`, `vpsignb`, `vpmaddubsw`, `vpmaddwd`, `vpackssdw`, `vpacksswb`, `vpermd` (AVX2), `vpaddd`, `vpslld`, `vpmaxsb`, `vextractf128` — plus `vzeroupper` before returns (AVX/SSE transition discipline) and `prefetcht0` (macro-parameterized, `Q8_PREFETCH`).
- 04's C uses intrinsics: `_mm256_fmadd_ps`, `_mm256_loadu_ps`, `_mm256_cvtepi32_ps`, `_mm256_cvtepu8_epi32`, `_mm256_sub_epi32`, `_mm_set1_epi8`, `_mm_loadl_epi64`, `_mm_and_si128`, `_mm_srli_epi16`, `_mm_slli_epi16`, `_mm_or_si128`, `_mm_hadd_ps`, `_mm256_extractf128_ps`, `_mm256_castps256_ps128`, `_mm_sqrt_ss`, `_cvtsh_ss`.
- **No AVX-512, no VNNI, no SSE-only fallback** (README: "no AVX-512 or VNNI required"). x87 appears only as `fninit`. No `pshufb`/`psadbw`/`movaps` (legacy SSE) — everything is VEX-encoded.
- Alignment assumptions: data buffers 64-byte aligned (`alignb 64`, `ALIGN64` macro), 32-byte aligned loads (`vmovdqa` on 32B-aligned `.rodata`/`.bss`; `vmovups` for unaligned rows). ARM NEON equivalents exist for all of these (FMLA, SQDMULH/SMULL for int8 dot, UDOT/SDOT on newer cores for vpmaddubsw-style math), but the 128→256-lane mapping, cross-lane shuffles (`vpermd`/`vpermilps`/`vpackss*`) and 8-lane horizontal reductions (`vhaddps` chains) are the most labor-intensive part of a port.

### 9.4 Calling convention / stack / register assumptions
- System V AMD64 everywhere (see §2). 64-bit GPRs assumed (`rax..r15`), including `r8..r15` as freely-callocable in hand-written code (fine on ARM64 x0..x30 with different aliasing).
- No use of the 128-byte red zone in asm; explicit frames; `-mno-red-zone` for the hypervisor C.
- No self-modifying code. No `int 10h/13h/16h` BIOS calls anywhere (both bare-metal projects boot via Multiboot and drive VGA text memory + serial directly; no BIOS disk/keyboard services used — PS/2 and PIT are polled via ports, RSDP found by scanning memory). No `int 0x80` (only `syscall`).
- No float-env assumptions beyond MXCSR=0x1F80 (masked, round-nearest); ARM FPSCR default matches.
- Endianness: little-endian bit tricks throughout (IEEE exponent assembly `(k+127)<<23`, FP64 exponent masking, `vmovd` fp16 packing) — directly portable to AArch64 (also little-endian).

### 9.5 Pure-computation vs platform-glue classification (per file)

**Pure computation (portable math; ISA-porting only, no OS/hardware dependency):**
- `shared/math.asm` (100% — no syscalls, no hardware)
- `shared/matmul.asm` (100%)
- `shared/transformer.asm` (≈95%; the Linux/BARE_METAL `model_init` branch calls syscalls or takes a RAM pointer, but the forward pass itself is pure)
- `shared/tokenizer.asm` (≈95%; `tok_write_stdout` tail-calls a write shim)
- `03/kernels.asm` (100% via `tp_run` indirection)
- `03/sgemm.asm` — kernels pure; the `tp_init`/`tp_run` pool is Linux-only (clone/futex)
- `03/model.asm` (≈95%; `sys_mmap_anon/munmap` arena calls, otherwise pure)
- `04/hv/llm_engine.c` + `x86_decode.c` (math/decode pure; x86 SIMD + instruction *format* knowledge respectively — the decoder is x86 by definition but portable C)
- `05/bpf/*`, `05/ml/*`, `05/src/*` (portable C semantics; BPF ISA itself is its own target — actually arch-neutral bytecode compiled to JIT, so this project is **already architecture-independent** apart from `-D__TARGET_ARCH_x86` CO-RE flag and x86 kernel headers)

**Platform glue (OS calls):**
- `shared/syscalls.asm` (Linux x86-64 syscall ABI) — must be rewritten for the target OS/arch (syscall numbers, `struct stat` layout 144 B)
- `shared/threads.asm` + `03/sgemm.asm` pool (clone/futex; needs reimplementation on any other OS, or pthreads)
- `01/main.asm`, `01/test_math.asm`, `03/main.asm`, `03/tui.asm` (stdin/stdout/ioctl/close/openat/mmap wrappers; ioctl TCGETS is Unix-y but termios layout is arch-dependent)

**Platform glue (hardware — full rewrite for non-PC platforms):**
- `02/boot.asm` (page tables, GDT/IDT, long-mode entry)
- `02/drivers.asm` (VGA/COM1/PS2/PIT/ACPI ports + MMIO)
- `02/runtime.asm` (Multiboot mmap bump allocator)
- `02/smp.asm` (ACPI MADT, APIC IPIs, 16→32→64 trampoline)
- `02/kernel.asm` (mostly logic, but VGA/console calls throughout; the inference loop logic is portable)
- `02/os_constants.inc`, `02/linker.ld` (PC memory map)
- `04/hv/boot.asm`, `04/svm_asm.asm`, `04/ap_trampoline.asm`, `04/main.c`, `04/npt.c`, `04/smp.c`, `04/surgeon.c`, `04/linux_boot.c`, `04/fb.c`, `04/serial.c` (AMD-SVM-specific; an ARM equivalent would be EL2/`hvc` + VHE — a different design, not a port)
- `scripts/mkiso.sh`, `04/scripts/*` (x86 ISO/QEMU/GRUB boot chains)

**Not assembly at all (and arch dependency):**
| File(s) | Language | Arch dependency |
|---|---|---|
| `scripts/*.py` | Python | none (offline tooling; references x86 asm binary only via subprocess) |
| `05/ml/*.py` | Python/PyTorch | none |
| `05/bpf/*.bpf.c`, `*.h` | C → eBPF | near-none (BPF is arch-neutral; `-D__TARGET_ARCH_x86` and vmlinux.h regeneration per arch; verifier behavior identical) |
| `05/src/warden.c`, `parity_check.c`, `latency.c` | C (libbpf) | none (libbpf abstracts arch) |
| `05/demo/*.py`, `05/testbed/*` | Python/bash | VM scripts assume x86_64 QEMU images (rebuildable for aarch64) |
| `04/guest/*.c` | Linux kernel modules | **x86-only**: `vmmcall` inline asm, CPUID leaf 0x40000000, #UD/div-by-zero triggers |
| `04/verifier/kvm_verifier.py` | Python + Capstone | **x86-only** (CS_ARCH_X86 static checks; KVM x86 guest) |
| `04/training/*.py`, `dataset/*`, `dashboard/server.py` | Python | none (GPU/CPU training; the RL reward pipeline assumes the x86 verifier) |
| `04/scripts/pack_r1model.py`, `test_r1_llm.c` | Python/C | packer arch-neutral; test C uses AVX2 intrinsics (x86) |
| `04/hv/llm_engine.c` | C w/ AVX2 intrinsics | x86 (intrinsics), otherwise freestanding-portable |

### 9.6 ARM-port feasibility summary (what moves, what doesn't)
- **Moves with moderate effort (ISA translation):** `shared/math.asm`, `matmul.asm`, `transformer.asm`, `tokenizer.asm`, `03/kernels.asm` + SGEMM kernels + `model.asm` — all NEON-mappable (f32 FMLA, fp16 FCVT, int8 SMLAL/SDOT, tbl for shuffles, explicit `dmb` for the TSO assumptions, `isb/yield` for pause). Linux syscall layer and thread pool need renumbering or a pthread wrapper.
- **Rewrites, not ports:** the entire `02` hardware layer (ACPI/GIC instead of MADT/APIC, UART-mmio instead of 0x3F8, no VGA text mode — framebuffer or PL011), and the whole of `04`'s hypervisor (would become an EL2 hypervisor or a KVM-based analog; SVM-specific VMCB/NPT/VMRUN do not exist on ARM).
- **Already portable:** project 05 (eBPF), all Python tooling, the verifier's *policy* tier (its Capstone tier and KVM L3 tier are x86).
- **Structural porting hazards to plan for:** (1) TSO reliance in the lock-free completion protocol; (2) 128-bit→256-bit lane width in every SIMD kernel; (3) `vpmaddubsw/vpmaddwd` INT8 dot chains (AArch64 SDOT/UDOT or SMLAL pairs); (4) unaligned-but-32B-assumed data alignment; (5) hardcoded PC memory map in 02/04; (6) Linux x86-64 syscall numbers and `struct stat`/termios layout offsets; (7) fp16-scale dequant via F16C (AArch64 FCVT is fine).

---

## 10. File-type census

- **NASM assembly (~19,900 lines, 21 files):** shared/ (7 files), 01 (2), 02 (5 asm + .inc + .ld), 03 (5 + .inc), 04/hv (3 asm + linker.ld).
- **C (~4,100 lines, 14 files):** 04/hv/*.c|*.h (11), 04/guest (2), 04/scripts/test_r1_llm.c, 05/src (3), 05/ml/verify.c.
- **BPF C (2 files):** 05/bpf.
- **Python (~4,000 lines, ~30 files):** root scripts (5), 04 verifier/training/dataset/dashboard/scripts, 05 ml/demo/testbed.
- **Build/other:** 3 Makefiles, 4 shell scripts (root + 04), 05 testbed shell (~10), 2 linker scripts, 3 .inc (header), JSONL datasets, committed model binaries in 05/ml/out, 2 PNG assets.

*Note: the two large .asm files in 03 (`main.asm` 1,922 and `tui.asm` 1,445) were inventoried at function level rather than read line-by-line; all other sources were read in full or at function granularity.*

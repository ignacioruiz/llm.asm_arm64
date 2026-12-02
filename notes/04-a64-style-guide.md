# AArch64 Porting Style Guide — llm.asm → GNU as

*Stage 0 deliverable. Governs every file in `repo/aarch64/`. Complements `notes/03-arm-port-feasibility.md` (the *what* maps; this is the *how*).*

## 1. File skeleton (every file starts like this)

```asm
// aarch64/syscalls.s — Linux AArch64 syscall wrappers (port of shared/syscalls.asm)
        .arch   armv8.2-a+dotprod+fp16
        .text
        .global sys_write
        .p2align 4                      // NASM `align 16` equivalent

sys_write:                              // labels flush-left, instrs indented (NASM style kept)
        mov     w8, #64                 // SYS_write (AArch64 number!) — syscall # in x8
        svc     #0                      // Linux aarch64 syscall (vs x86 `syscall`)
        ret
```

- Assembler: **GNU `as`** (`.s` suffix, C-preprocessor comments `//` or `/* */`; keep `;` out — it separates statements on some assemblers).
- `.arch armv8.2-a+dotprod+fp16` pinned in **every** file — makes LSE not assumed (we hand-roll `ldxr/stxr` where LSE `cas`/`ldadd` would otherwise tempt us; flip to `+lse` per-file only if used deliberately).
- NASM → GNU as syntax table: `%define X v` → `.equ X, v` (or `#define` + `.include` via `cpp`); `%macro m n` → `.macro m arg1..argn` … `.endm`; `%include` → `.include`; `section .text` → `.text`; `db/dw/dd/dq` → `.byte/.short/.word/.quad`; `align 16` → `.p2align 4` (**power**, not bytes); `default rel` → delete (RIP-relative does not exist; see §3).

## 2. Register / ABI map (System V AArch64)

| Purpose | x86-64 | AArch64 |
|---|---|---|
| Arg 1–6 | rdi rsi rdx rcx r8 r9 | **x0–x5** |
| Ret | rax | **x0** |
| Syscall # | rax | **x8** |
| Callee-saved | rbx rbp r12–r15 | **x19–x28** (+ x29 FP) |
| Caller-saved / scratch | r10 r11 | **x9–x15** |
| Call frame / indirect | — | **x30 LR** (+ x16/x17 IP0/IP1 — clobbered by veneers/PLT) |
| Flags-based logic | cmp/jcc | cmp/b.cc + **explicit** `cset/csel` |
| 32-bit ops | eax writes zero-extend | **w-regs** zero-extend (use `w8` for `int` math) |

Porting rules:
- **Anything live across a `bl` must live in x19–x28.** x0–x17 (incl. x8–x11, which NASM code habitually uses as extra locals) are caller-saved and die on every call — this bit the Stage 1a test driver on day one (segfault holding a pointer in x9 across `bl write_u64`). NASM functions that never call may keep r8–r11 mappings; call-heavy drivers cannot.
- **x86 arithmetic sets flags; AArch64 needs the S-variant** (Stage 1d, the nastiest bug yet): x86 `sub rax, rbx; jl exit` relies on `sub` updating flags — GAS emitted plain `sub` (flag-less) and the following `b.le` read *stale* flags from before the call, making the early-exit fire nondeterministically (matmul silently returned all zeros). Any AArch64 `sub/add/and` whose result feeds a conditional branch must be `subs/adds/ands` (or an explicit `cmp`).
- **Never let SIMD temps overlap FP-constant registers** (Stage 1d): the Q8 pack temps (v4/v5) were also the f127/inv_127 constant registers — the first block's `sqxtn` turned the constants into 0x7F7F7F7F (3.4e38), and the saturating narrow chain then *masked* the corruption by clamping everything back to 127. Constants belong in registers the loop provably never writes.
- **Per-block scale placement**: `acc = Σ_b (dot_b · ws_b)` — fold `ws` into the widened weights *before* the fmla, or the accumulator gets re-scaled every block (`(dot0·ws0 + dot1)·ws1`). x86's `vfmadd231ps acc, dot, scale` shape needs this care on NEON.
- **x86 FMA operand forms vs NEON** (Stage 1c, cost hours): `vfmadd231ps D,N,M` (dest = accumulator) → `fmla Vd,Vn,Vm` directly ✓; but `vfmadd213ps D,N,M` puts the OLD DEST in the MULTIPLY (`D = N*D + M`) — NEON `fmla` gives `D + N*M` instead — decompose 213-forms into `fmul D, N, D` + `fadd D, D, M`. Scalar (SD/D-regs) has **no fmla/fmls at all** — use 4-operand `fmadd Dd, Dn, Dm, Da` / `fmsub`.
- **NEON selects are bitwise** — `bsl` needs an ALL-LANES mask; x86 `vblendvps` selects whole lanes by MSB. Convert with `cmlt v.4s, v.4s, #0` (all-ones per lane) before bsl, or outputs get bit-spliced garbage (Stage 1c silu: sign-bit mask gave +1.0 for every negative input).
- **SIMD `add` has no immediate form** — `movi v.4s, #127` + register add. **GAS `.double` rejects hex literals** (use decimals, roundtrip-verify). **`ldr/str q` with register offset needs `lsl #4`** — never `lsl #2`, and reg+imm (`[x0, x5, #16]`) does not exist — precompute byte pointers.
- **Every non-leaf function must save/restore x30.** x86 `call` pushes the return address on the stack, so the NASM pattern "leaf wrapper that calls a helper then `ret`s" is safe; on AArch64 `bl` clobbers x30 and the trailing `ret` jumps back into the wrapper's own middle — an infinite self-loop (caught in Stage 1c: `fast_sincosf` spun at `fcvt s0, d0` forever, and `fast_expf_scalar` carried the same latent bug).
- **Scratch-remap collisions are the #1 silent bug class.** The x86 code freely interleaves r8–r11 temps with callee-saved state; a naive one-for-one w-register remap can collide (Stage 1a: the BPE key build loaded `toks[i+1]` into `w11`, which was also the scan-limit register — the loop bound became a token *value*, producing phantom merges like `"..."`). After remapping any function, diff every register's live range against the NASM original.
- `imul rax, rbx` → `mul x0, x1, …`; `div/idiv` → `udiv/sdiv` + remainder via `msub` (no combined form).
- `movzx/movsx` → **load with the right width** (`ldrb/ldrh/ldrsw`) or extend explicitly (`uxtw/sxtw`) — silent-size bugs live here; every narrowing that the x86 code got "for free" from 32-bit operand writes must become an explicit `w`-register use or extension.
- `mov rax, imm64` → `ldr x0, =imm` (literal pool) or `movz/movk` series; `mov eax, imm32` → `mov w8, #imm` (assembler relaxes).

## 3. Addressing: `default rel` → ADRP

- `[rel sym]` / `lea` → `adrp x0, sym ; add x0, x0, :lo12:sym` (or `ldr x0, =sym` for absolute — but ADRP+ADD is position-independent and preferred).
- `[base + idx*8 + disp]` → 64-bit offsets only: precompute `add x16, x1, x2, lsl #3` then `ldr x0, [x16, #disp]` (A64 has **no** scaled-index-with-displacement memory operand; the x86 code uses `[rax + r9*2]` patterns in matmul — each becomes 2 instructions).
- PC-relative data loads from `.rodata` are fine with ADRP; literal pools add 4-byte loads — avoid by ADRP+ADD.

## 4. Stack discipline

- **No red zone.** Every x86 leaf that touches `[rsp-8]…[rsp-128]` must open a frame (`sub sp, #16` … `stp/ldp` … `add sp, #16`) — audit each (e.g. scalar math helpers).
- 16-byte SP alignment is **hardware-enforced**; frames are multiples of 16. Pair `stp x19,x20,[sp,#-N]!` / `ldp x19,x20,[sp],#N` prologue/epilogue style (matches the repo's push/pop symmetry).
- SysV x86 passes some stack args in odd places (e.g. 7th arg) — functions with >6 args in `shared/` (check `sample_top_p`) need re-layout; x30/x29 pair save when frame pointer needed for unwind.

## 5. Syscalls & libc-free rules

- **Numbers are NOT carried over** — AArch64 Linux uses the unified asm-generic table. Correct mapping for the repo's twelve calls:

| call | x86-64 | AArch64 | | call | x86-64 | AArch64 |
|---|---|---|---|---|---|---|
| read | 0 | 63 | | clone | 56 | 220 |
| write | 1 | 64 | | exit | 60 | 93 |
| close | 3 | 57 | | futex | 202 | 98 |
| fstat | 5 | 80 | | clock_gettime | 228 | 113 |
| mmap | 9 | 222 | | exit_group | 231 | 94 |
| munmap | 11 | 215 | | openat | 257 | 56 |

- `aarch64/constants.s.inc` (converted from `constants.inc`) therefore defines the **AArch64 numbers**, not a verbatim copy — a stale number here is silent (60 = `getsockname`, not `exit`, on arm64).
- `svc #0` replaces `syscall` (the kernel ignores the immediate on arm64; `#0` is the convention).
- **`struct stat` offsets differ from x86-64** — do NOT copy `STAT_ST_SIZE 48` blindly; audit each consumed field for the aarch64 layout before use.
- `clone(2)` arg order differs on arm64: `(flags, stack, parent_tid, tls, child_tid)` — x86 code passes zeros for the tail args so behavior is unchanged, but annotate the call site.
- Zero-libc discipline carries over verbatim: no `.dynsym`, static ELF, `ld` with `--build-id=none`.

## 6. Memory model (the #1 correctness rule)

x86-TSO assumptions in the source are **bugs on AArch64 until proven otherwise**:

| x86 construct in source | Required AArch64 replacement |
|---|---|
| "plain TSO release store" (threads.asm completion slots) | `stlr` (or `str` + `dmb ish`) before flag publication |
| spin-load of completion flag | `ldar` (or `ldr` + `dmb ish`) |
| `lock xadd` / `lock cmpxchg` | `ldadd`/`cas` (needs `+lse`) or `ldxr/stxr` loop |
| Dekker fence pattern | `dmb ish` between store and load, both sides |
| `pause` | `yield` + re-tuned spin limit |

Every inter-thread/inter-core site gets a comment: `// pair: <site id> acquire/release — see PORTING.md §6`. A site without a pairing comment is unmerged.

## 7. SIMD mapping quick table (full details: notes/03 §3.2–3.3)

| AVX2 | AArch64 NEON |
|---|---|
| `vmulps/vaddps ymm` | `fmul/fadd v*.4s` (128-bit lanes!) |
| `vfmadd231ps` | `fmla v*.4s, v*.4s, v*.4s` (order: acc = acc + a*b) |
| `vroundps ymm,0` | `frintn` |
| `vcvtph2ps` | `fcvtl v.4s, v.4h` |
| `vcvtps2dq` (MXCSR-current) | pick `fcvtns`/`fcvtms`/`fcvtns` per call site — **audit each** |
| `vhaddps` | `faddp` (pairwise; two for 4-lane total reduce) |
| `vpmaddubsw/vpmaddwd/vpabsb/vpsignb` (Q8_0 dot) | 2× `sdot v.4s, v.16b, v.16b` per 32-byte block (FP16 scales: `fcvtl` + broadcast `fmla`) |
| `vinsertf128/vextractf128` | gone — restructure to pure 128-bit (simplifies the code) |
| `vzeroupper` | gone — no ABI hygiene needed |
| `prefetcht0` | `prfm pldl1keep, [x0]` |

YMM→NEON register pressure: 16 ymm → **32 v-regs**; keep the repo's ymm0–ymm5 clobber conventions by mapping to a documented v-register block in each kernel's header comment.

## 8. Data & directives

- `.rodata` float constants: keep x86 `dd/dq` blocks verbatim; `.word`/`.quad` little-endian identical — copy-paste safe.
- FP constants used via `vbroadcastss [rel c]` → `adrp/adrp:lo12` + `ldr s16, [x0]` + `dup v.4s, v16.s[0]`.
- Q8_0 data layout is width-agnostic — **no format change**; block pointers stay 32-byte-quantized.
- Literal pools: GNU as auto-emits for `ldr =`; place `.ltorg` after large constant blocks in long `.s` files.

## 9. Build integration

- `make ARM=1` routes to `AS=aarch64-linux-gnu-as` (in-container) and `LD=aarch64-linux-gnu-ld`; x86 targets untouched.
- Every ported file compiles with `-Wall`-equivalent scrutiny: `as` warnings are weaker than NASM's — CI runs `aarch64-linux-gnu-objdump -d` and diffs *branch targets* against a checklist, catching mislabeled labels the assembler silently relaxes.
- Disassembly review is a merge gate: `objdump -d` of every new kernel attached to the PR/commit, per the testing procedure (PORT-PLAN.md §3, static review gates).

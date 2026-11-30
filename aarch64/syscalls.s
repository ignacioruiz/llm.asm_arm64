// ============================================================================
// aarch64/syscalls.s — Raw Linux AArch64 syscall wrappers & formatting helpers
// Port of shared/syscalls.asm. Zero libc, zero external libraries.
//
// KEY DIFFS vs x86 (see PORTING.md §5):
//   * syscall # in w8 (not rax); `svc #0` (not `syscall`)
//   * NUMBERS from the asm-generic table: write=64, mmap=222, openat=56,
//     fstat=80, munmap=215, exit_group=94, clock_gettime=113
//   * mmap's 6 args go in x0..x5 (x86: rdi,rsi,rdx,r10,r8,r9)
//   * AArch64 SP must stay 16-byte aligned at call sites; no red zone —
//     x86's `sub rsp, 24` frames become 32B frames
//   * 64/64 division: udiv + msub (no combined quot/rem instruction)
//   * GAS has no NASM-style local labels: all labels are function-prefixed
// ============================================================================

        .arch   armv8.2-a+dotprod+fp16
        .include "constants.s.inc"

        .text

        .global sys_openat_ro
        .global sys_openat_wr
        .global sys_close
        .global sys_fstat
        .global sys_mmap_file
        .global sys_mmap_anon
        .global sys_munmap
        .global sys_write_all
        .global sys_clock_ns
        .global sys_exit_group
        .global str_len
        .global str_eq
        .global parse_u64
        .global parse_f32
        .global write_cstr
        .global write_u64
        .global write_f64_2dp

// ----------------------------------------------------------------------------
// int64 sys_openat_ro(const char *path)   x0=path -> x0=fd (or -errno)
// ----------------------------------------------------------------------------
sys_openat_ro:
        mov     x1, x0                  // path
        mov     x0, #AT_FDCWD           // dirfd = AT_FDCWD (-100)
        mov     x2, #O_RDONLY
        mov     x3, #0                  // mode
        mov     w8, #SYS_openat         // 56
        svc     #0
        ret

// ----------------------------------------------------------------------------
// int64 sys_openat_wr(const char *path)
// ----------------------------------------------------------------------------
sys_openat_wr:
        mov     x1, x0
        mov     x0, #AT_FDCWD
        mov     w2, #O_WRONLY_CREAT_TR  // 0x241
        mov     w3, #MODE_0644          // 0x1a4
        mov     w8, #SYS_openat
        svc     #0
        ret

// ----------------------------------------------------------------------------
// int64 sys_close(int fd)
// ----------------------------------------------------------------------------
sys_close:
        mov     w8, #SYS_close          // 57
        svc     #0
        ret

// ----------------------------------------------------------------------------
// int64 sys_fstat(int fd, void *statbuf)
// ----------------------------------------------------------------------------
sys_fstat:
        mov     w8, #SYS_fstat          // 80
        svc     #0
        ret

// ----------------------------------------------------------------------------
// void *sys_mmap_file(uint64 size, int fd)  x0=size, x1=fd
// ----------------------------------------------------------------------------
sys_mmap_file:
        mov     x4, x1                  // fd
        mov     x1, x0                  // length
        mov     x0, #0                  // addr = NULL
        mov     w2, #PROT_READ
        mov     x3, #MAP_PRIVATE
        mov     x5, #0                  // offset
        mov     w8, #SYS_mmap           // 222
        svc     #0
        ret

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size)  x0=size -> zeroed, page-aligned
// ----------------------------------------------------------------------------
sys_mmap_anon:
        mov     x1, x0                  // length
        mov     x0, #0
        mov     w2, #PROT_RW
        mov     x3, #MAP_PRIV_ANON
        mov     x4, #-1                 // fd = -1
        mov     x5, #0
        mov     w8, #SYS_mmap
        svc     #0
        ret

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size)
// ----------------------------------------------------------------------------
sys_munmap:
        mov     w8, #SYS_munmap         // 215
        svc     #0
        ret

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// Handles partial writes. Returns 0 on success, <0 on error.
// ----------------------------------------------------------------------------
sys_write_all:
        stp     x19, x20, [sp, #-48]!   // frame: 48B, SP stays 16-aligned
        stp     x21, x30, [sp, #16]
        mov     x19, x0                 // fd
        mov     x20, x1                 // buf
        mov     x21, x2                 // remaining
sys_write_all.loop:
        cbz     x21, sys_write_all.done
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     w8, #SYS_write          // 64
        svc     #0
        cmn     x0, #4                  // x0 == -EINTR ?
        b.eq    sys_write_all.loop
        cbz     x0, sys_write_all.err   // x86 `jle` covers 0 too
        tbnz    x0, #63, sys_write_all.err
        add     x20, x20, x0
        sub     x21, x21, x0
        b       sys_write_all.loop
sys_write_all.done:
        mov     x0, #0
        ldp     x21, x30, [sp, #16]
        ldp     x19, x20, [sp], #48
        ret
sys_write_all.err:
        ldp     x21, x30, [sp, #16]
        ldp     x19, x20, [sp], #48
        ret                             // x0 < 0 already

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void) — CLOCK_MONOTONIC in nanoseconds
// ----------------------------------------------------------------------------
sys_clock_ns:
        sub     sp, sp, #32             // 16-aligned (x86 used 24!)
        mov     w0, #CLOCK_MONOTONIC
        mov     x1, sp                  // &timespec {tv_sec, tv_nsec}
        mov     w8, #SYS_clock_gettime  // 113
        svc     #0
        ldr     x0, [sp]                // tv_sec
        mov     x9, #0xCA00             // 1e9 = 0x3B9ACA00
        movk    x9, #0x3B9A, lsl #16
        mul     x0, x0, x9              // wraps like x86 imul
        ldr     x10, [sp, #8]           // tv_nsec
        add     x0, x0, x10
        add     sp, sp, #32
        ret

// ----------------------------------------------------------------------------
// void sys_exit_group(int code)
// ----------------------------------------------------------------------------
sys_exit_group:
        mov     w8, #SYS_exit_group     // 94
        svc     #0
        brk     #0x1000                 // unreachable (x86 `hlt`)

// ----------------------------------------------------------------------------
// uint64 str_len(const char *s)
// ----------------------------------------------------------------------------
str_len:
        mov     x9, #0
str_len.lp:
        ldrb    w10, [x0, x9]
        cbz     w10, str_len.ret
        add     x9, x9, #1
        b       str_len.lp
str_len.ret:
        mov     x0, x9
        ret

// ----------------------------------------------------------------------------
// int str_eq(const char *a, const char *b) -> 1 if equal, else 0
// ----------------------------------------------------------------------------
str_eq:
str_eq.lp:
        ldrb    w10, [x0]
        ldrb    w11, [x1]
        cmp     w10, w11
        b.ne    str_eq.ne
        cbz     w10, str_eq.eq
        add     x0, x0, #1
        add     x1, x1, #1
        b       str_eq.lp
str_eq.eq:
        mov     w0, #1
        ret
str_eq.ne:
        mov     w0, #0
        ret

// ----------------------------------------------------------------------------
// uint64 parse_u64(const char *s) — unsigned decimal until non-digit
// ----------------------------------------------------------------------------
parse_u64:
        mov     x9, #0
        mov     x11, #10
parse_u64.lp:
        ldrb    w10, [x0]
        sub     w10, w10, #48
        cmp     w10, #9
        b.hi    parse_u64.done
        mul     x9, x9, x11
        add     x9, x9, x10
        add     x0, x0, #1
        b       parse_u64.lp
parse_u64.done:
        mov     x0, x9
        ret

// ----------------------------------------------------------------------------
// float parse_f32(const char *s) -> s0  ("0.0", "0.6", "0.95", "1.25")
// FP args/returns: x86 xmm0 -> AArch64 s0 (float in v0), per SysV AArch64
// ----------------------------------------------------------------------------
parse_f32:
        movi    d0, #0                  // +0.0 accumulator (FMVIMM8 can't encode zero)
        adrp    x1, d_ten
        add     x1, x1, :lo12:d_ten
        ldr     d1, [x1]                // d1 = 10.0
        mov     w9, #0                  // sign flag
        ldrb    w10, [x0]
        cmp     w10, #45                // '-'
        b.ne    parse_f32.int_lp
        mov     w9, #1
        add     x0, x0, #1
parse_f32.int_lp:
        ldrb    w10, [x0]
        sub     w10, w10, #48
        cmp     w10, #9
        b.hi    parse_f32.check_dot
        fmul    d0, d0, d1
        ucvtf   d2, w10                 // vcvtsi2sd equiv (digits 0..9)
        fadd    d0, d0, d2
        add     x0, x0, #1
        b       parse_f32.int_lp
parse_f32.check_dot:
        ldrb    w10, [x0]
        cmp     w10, #46                // '.'
        b.ne    parse_f32.finish
        add     x0, x0, #1
        adrp    x3, d_tenth
        add     x3, x3, :lo12:d_tenth
        ldr     d3, [x3]                // weight = 0.1
parse_f32.frac_lp:
        ldrb    w10, [x0]
        sub     w10, w10, #48
        cmp     w10, #9
        b.hi    parse_f32.finish
        ucvtf   d2, w10
        fmul    d2, d2, d3
        fadd    d0, d0, d2
        ldr     d4, [x3]                // weight *= 0.1
        fmul    d3, d3, d4
        add     x0, x0, #1
        b       parse_f32.frac_lp
parse_f32.finish:
        cbz     w9, parse_f32.to_f32
        fneg    d0, d0                  // replaces vxorpd signbit mask
parse_f32.to_f32:
        fcvt    s0, d0
        ret

// ----------------------------------------------------------------------------
// void write_cstr(int fd, const char *s)
// ----------------------------------------------------------------------------
write_cstr:
        stp     x19, x20, [sp, #-32]!
        stp     x21, x30, [sp, #16]
        mov     x19, x0                 // fd
        mov     x20, x1                 // s
        mov     x0, x20
        bl      str_len
        mov     x2, x0                  // len
        mov     x0, x19
        mov     x1, x20
        bl      sys_write_all
        ldp     x21, x30, [sp, #16]
        ldp     x19, x20, [sp], #32
        ret

// ----------------------------------------------------------------------------
// void write_u64(int fd, uint64 val)   x0=fd, x1=val
// Frame 96B: [0..15] x19,x30  [16..31] x20,x28 (callee-saved — MUST save!)
//            [32..95] digit buffer, writes backwards from sp+95.
// x86's `div r9` (quot+rem) becomes udiv + msub.
// ----------------------------------------------------------------------------
write_u64:
        stp     x19, x30, [sp, #-96]!
        stp     x20, x28, [sp, #16]
        mov     x19, x0                 // fd
        mov     x20, x1                 // val
        mov     x28, sp                 // frame base (end = x28 + 96)
        add     x9, sp, #96             // exclusive end (digits go below)
        mov     x11, #10
        cbnz    x20, write_u64.lp
        sub     x9, x9, #1
        mov     w10, #48                // '0'
        strb    w10, [x9]
        b       write_u64.emit
write_u64.lp:
        udiv    x12, x20, x11
        msub    x13, x12, x11, x20      // remainder (x86 div gives it free)
        add     w14, w13, #48           // +'0'
        sub     x9, x9, #1
        strb    w14, [x9]
        mov     x20, x12
        cbnz    x20, write_u64.lp
write_u64.emit:
        mov     x0, x19
        mov     x1, x9                  // first digit
        add     x2, x28, #96            // end (exclusive)
        sub     x2, x2, x9              // len
        bl      sys_write_all
        ldp     x20, x28, [sp, #16]
        ldp     x19, x30, [sp], #96
        ret

// ----------------------------------------------------------------------------
// void write_f64_2dp(int fd, double val)  x0=fd, d0=val ("123.45")
// FP constants load from .rodata, mirroring the x86 [rel d_100] pattern
// (avoids relying on FPIMM8 encodability).
// ----------------------------------------------------------------------------
write_f64_2dp:
        stp     x19, x30, [sp, #-64]!
        mov     x19, x0
        adrp    x9, d_100
        add     x9, x9, :lo12:d_100
        ldr     d10, [x9]               // 100.0
        fmul    d0, d0, d10
        adrp    x9, d_half
        add     x9, x9, :lo12:d_half
        ldr     d10, [x9]               // 0.5
        fadd    d0, d0, d10             // x86: *100 + 0.5
        fcvtzs  x9, d0                  // vcvttsd2si (truncate)
        tbnz    x9, #63, write_f64_2dp.clamp
        b       write_f64_2dp.pos
write_f64_2dp.clamp:
        mov     x9, #0
write_f64_2dp.pos:
        mov     x10, #100
        udiv    x11, x9, x10            // int part
        msub    x12, x11, x10, x9       // frac 0..99
        mov     x0, x19
        mov     x1, x11
        bl      write_u64
        // ".XX" at [sp+48..50]
        mov     w10, #46                // '.'
        strb    w10, [sp, #48]
        mov     x10, #10
        udiv    x13, x12, x10           // tens
        msub    x14, x13, x10, x12      // ones
        add     w13, w13, #48
        add     w14, w14, #48
        strb    w13, [sp, #49]
        strb    w14, [sp, #50]
        mov     x0, x19
        add     x1, sp, #48
        mov     x2, #3
        bl      sys_write_all
        ldp     x19, x30, [sp], #64
        ret

// ----------------------------------------------------------------------------
        .section .rodata
        .balign 8
d_ten:          .double 10.0
d_tenth:        .double 0.1
d_100:          .double 100.0
d_half:         .double 0.5

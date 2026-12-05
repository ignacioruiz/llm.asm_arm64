// ============================================================================
// aarch64/strutil.s — platform-independent string/number formatting helpers.
// Split out of syscalls.s on 2026-12-01 (notes/07 §4.6): no `svc` here, so this
// file is shared verbatim by the Linux build (sys_linux.s) and the bare-metal
// build (hal_bm.s). Port of the helpers of shared/syscalls.asm.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .text

        .extern sys_write_all               // defined by the platform layer
        .global str_len
        .global str_eq
        .global parse_u64
        .global parse_f32
        .global write_cstr
        .global write_u64
        .global write_f64_2dp
// ----------------------------------------------------------------------------
// uint64 str_len(const char *s)
// ----------------------------------------------------------------------------
        .type   str_len, %function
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
        .size   str_len, . - str_len

// ----------------------------------------------------------------------------
// int str_eq(const char *a, const char *b) -> 1 if equal, else 0
// ----------------------------------------------------------------------------
        .type   str_eq, %function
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
        .size   str_eq, . - str_eq

// ----------------------------------------------------------------------------
// uint64 parse_u64(const char *s) — unsigned decimal until non-digit
// ----------------------------------------------------------------------------
        .type   parse_u64, %function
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
        .size   parse_u64, . - parse_u64

// ----------------------------------------------------------------------------
// float parse_f32(const char *s) -> s0  ("0.0", "0.6", "0.95", "1.25")
// FP args/returns: x86 xmm0 -> AArch64 s0 (float in v0), per SysV AArch64
// ----------------------------------------------------------------------------
        .type   parse_f32, %function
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
        .size   parse_f32, . - parse_f32

// ----------------------------------------------------------------------------
// void write_cstr(int fd, const char *s)
// ----------------------------------------------------------------------------
        .type   write_cstr, %function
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
        .size   write_cstr, . - write_cstr

// ----------------------------------------------------------------------------
// void write_u64(int fd, uint64 val)   x0=fd, x1=val
// Frame 96B: [0..15] x19,x30  [16..31] x20,x28 (callee-saved — MUST save!)
//            [32..95] digit buffer, writes backwards from sp+95.
// x86's `div r9` (quot+rem) becomes udiv + msub.
// ----------------------------------------------------------------------------
        .type   write_u64, %function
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
        .size   write_u64, . - write_u64

// ----------------------------------------------------------------------------
// void write_f64_2dp(int fd, double val)  x0=fd, d0=val ("123.45")
// FP constants load from .rodata, mirroring the x86 [rel d_100] pattern
// (avoids relying on FPIMM8 encodability).
// ----------------------------------------------------------------------------
        .type   write_f64_2dp, %function
write_f64_2dp:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        adrp    x9, d_100
        add     x9, x9, :lo12:d_100
        ldr     d1, [x9]                // 100.0
        fmul    d0, d0, d1
        adrp    x9, d_half
        add     x9, x9, :lo12:d_half
        ldr     d1, [x9]                // 0.5
        fadd    d0, d0, d1              // x86: *100 + 0.5
        fcvtzs  x9, d0                  // vcvttsd2si (truncate)
        adds    xzr, x9, #1
        cinc    x9, x9, vs
        tbnz    x9, #63, write_f64_2dp.clamp
        b       write_f64_2dp.pos
write_f64_2dp.clamp:
        mov     x9, #0
write_f64_2dp.pos:
        mov     x10, #100
        udiv    x11, x9, x10            // int part
        msub    x20, x11, x10, x9       // frac 0..99 (callee-saved across bl)
        mov     x0, x19
        mov     x1, x11
        bl      write_u64
        // ".XX" at [sp+48..50]
        mov     w10, #46                // '.'
        strb    w10, [sp, #48]
        mov     x10, #10
        udiv    x13, x20, x10           // tens
        msub    x14, x13, x10, x20      // ones
        add     w13, w13, #48
        add     w14, w14, #48
        strb    w13, [sp, #49]
        strb    w14, [sp, #50]
        mov     x0, x19
        add     x1, sp, #48
        mov     x2, #3
        bl      sys_write_all
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size   write_f64_2dp, . - write_f64_2dp

// ----------------------------------------------------------------------------
        .section .rodata
        .balign 8
d_ten:          .quad   0x4024000000000000      // 10.0
d_tenth:        .quad   0x3FB999999999999A      // 0.1
d_100:          .quad   0x4059000000000000      // 100.0
d_half:         .quad   0x3FE0000000000000      // 0.5

        .section .note.GNU-stack,"",@progbits

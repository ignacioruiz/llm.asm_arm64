// ============================================================================
// aarch64/math.s — NEON / scalar math primitives (ZERO libm!)
// Port of shared/math.asm.
//
// Naming: `_avx2` suffixes are dropped (rope_apply, rmsnorm, softmax, silu_mul,
// vec_add). The 8-wide AVX2 exp becomes 4-wide fast_expf4 (v0 in/out).
//
// Clobber contracts (mirror the x86 conventions):
//   fast_expf4        clobbers v0-v5 ONLY — callers keep accumulators in v6+
//   fast_expf_scalar  same (wraps fast_expf4)
//   fast_sincos_f64   leaf; clobbers v0-v5, v16-v23; preserves v6-v15
//   softmax/silu_mul  call fast_expf4; keep state in v6/v7 + v16-v18 (safe)
//
// ABI notes: FP args/returns in v0-v7 (s0/d0...); loop state across calls in
// x19-x28 + d8-d15 (saved in frames). No NASM local labels — function prefixes.
// Scratch-remap discipline: x86 r8-r11 temps must be audited against AArch64
// register roles (the BPE scan-limit collision lesson applies here too).
// ============================================================================

        .arch   armv8.2-a+dotprod+fp16
        .include "constants.s.inc"

        .text

        .global fast_expf4
        .global fast_expf_scalar
        .global fast_sincos_f64
        .global fast_sincosf
        .global log_f64
        .global exp_f64
        .global init_rope_freqs
        .global compute_rope_cs
        .global rope_apply
        .global rmsnorm
        .global softmax
        .global silu_mul
        .global vec_add
        .global argmax_f32
        .global sample_top_p

// adrp/add/ldr constant load helper (x8 scratch — never live here)
        // ldr_const uses x16 (IP0): fast_expf4/scalar are called from softmax
        // with x8 live (loop counter) — x8 here would corrupt the caller.
        // x16/x17 are intra-call scratch by ABI — always safe for a leaf.
        .macro ldr_const reg, sym
        adrp    x16, \sym
        add     x16, x16, :lo12:\sym
        ldr     \reg, [x16]
        .endm

// ----------------------------------------------------------------------------
// v0 = fast_expf4(v0) — 4x float32 exp, ~2e-7 rel err
// x86: Cody-Waite reduction + degree-6 Taylor + IEEE 2^k reconstruction,
// mapped 1:1: vroundps->frintn, vfmadd213->fmla, vfnmadd231->fmls.
// ----------------------------------------------------------------------------
fast_expf4:
        ldr_const s4, f_exp_lo
        dup     v4.4s, v4.s[0]
        fcmge   v5.4s, v0.4s, v4.4s             // mask = (x >= exp_lo)
        fmax    v0.4s, v0.4s, v4.4s
        ldr_const s4, f_exp_hi
        dup     v4.4s, v4.s[0]
        fmin    v0.4s, v0.4s, v4.4s

        ldr_const s4, f_log2e
        dup     v4.4s, v4.s[0]
        fmul    v1.4s, v0.4s, v4.4s
        frintn  v1.4s, v1.4s                    // k_f = rne(x * log2e)
        fcvtns  v2.4s, v1.4s                    // k_i (exact for integral k_f)

        // r = (x - k_f*ln2_hi) - k_f*ln2_lo
        ldr_const s4, f_ln2_hi
        dup     v4.4s, v4.s[0]
        fmls    v0.4s, v1.4s, v4.4s             // v0 = v0 - v1*ln2_hi
        ldr_const s4, f_ln2_lo
        dup     v4.4s, v4.s[0]
        fmls    v0.4s, v1.4s, v4.4s             // v0 = v0 - v1*ln2_lo

        // Horner degree-6: v3 = r*v3 + cN. x86 vfmadd213ps puts the OLD DEST
        // in the MULTIPLY; NEON fmla puts it in the ACCUMULATE — decompose:
        // fmul v3, r, v3 ; fadd v3, v3, cN.
        ldr_const s3, f_exp_c6
        dup     v3.4s, v3.s[0]
        ldr_const s4, f_exp_c5
        dup     v4.4s, v4.s[0]
        fmul    v3.4s, v0.4s, v3.4s
        fadd    v3.4s, v3.4s, v4.4s
        ldr_const s4, f_exp_c4
        dup     v4.4s, v4.s[0]
        fmul    v3.4s, v0.4s, v3.4s
        fadd    v3.4s, v3.4s, v4.4s
        ldr_const s4, f_exp_c3
        dup     v4.4s, v4.s[0]
        fmul    v3.4s, v0.4s, v3.4s
        fadd    v3.4s, v3.4s, v4.4s
        ldr_const s4, f_exp_c2
        dup     v4.4s, v4.s[0]
        fmul    v3.4s, v0.4s, v3.4s
        fadd    v3.4s, v3.4s, v4.4s
        ldr_const s4, f_one
        dup     v4.4s, v4.s[0]
        fmul    v3.4s, v0.4s, v3.4s
        fadd    v3.4s, v3.4s, v4.4s
        fmul    v3.4s, v0.4s, v3.4s
        fadd    v3.4s, v3.4s, v4.4s

        // 2^k via IEEE-754 exponent shift: (k + 127) << 23
        movi    v4.4s, #127                     // SIMD add has no immediate form
        add     v2.4s, v2.4s, v4.4s
        shl     v2.4s, v2.4s, #23
        fmul    v0.4s, v3.4s, v2.4s
        and     v0.16b, v0.16b, v5.16b          // flush underflowed lanes to 0
        ret

// ----------------------------------------------------------------------------
// s0 = fast_expf_scalar(s0)
// ----------------------------------------------------------------------------
fast_expf_scalar:
        // NON-LEAF (calls fast_expf4): save/restore x30 — see fast_sincosf note.
        stp     x29, x30, [sp, #-16]!
        dup     v0.4s, v0.s[0]
        bl      fast_expf4
        ldp     x29, x30, [sp], #16
        ret                                     // lane 0 already holds result

// ----------------------------------------------------------------------------
// (d0=sin, d1=cos) = fast_sincos_f64(d0) — Cody-Waite pi/2 reduction,
// degree-11/10 Taylor, <1e-13 across [-1e7, +1e7]. Leaf.
// ----------------------------------------------------------------------------
fast_sincos_f64:
        ldr_const d16, d_inv_pio2
        fmul    d1, d0, d16
        frintn  d1, d1                          // q_d = rne(x * 2/pi)
        fcvtzs  x9, d1                          // q -> x9 (x8 is ldr_const scratch!)

        ldr_const d17, d_pio2_hi
        fmsub   d0, d1, d17, d0                     // d0 = d0 - q_d*pio2_hi
        ldr_const d18, d_pio2_lo
        fmsub   d0, d1, d18, d0                 // r in [-pi/4, +pi/4]

        fmul    d2, d0, d0                      // r^2

        // sin(r) = r * (1 + r2*(s1 + r2*(s2 + ... + r2*s5)))
        ldr_const d3, d_sin_s5                  // init accumulator (was missing!)
        ldr_const d20, d_sin_s4
        fmadd   d3, d2, d3, d20
        ldr_const d20, d_sin_s3
        fmadd   d3, d2, d3, d20
        ldr_const d20, d_sin_s2
        fmadd   d3, d2, d3, d20
        ldr_const d20, d_sin_s1
        fmadd   d3, d2, d3, d20
        ldr_const d20, d_one
        fmadd   d3, d2, d3, d20
        fmul    d3, d3, d0                      // sin(r)

        // cos(r) = 1 + r2*(c1 + ... + r2*c5)
        ldr_const d4, d_cos_c5                  // init accumulator
        ldr_const d20, d_cos_c4
        fmadd   d4, d2, d4, d20
        ldr_const d20, d_cos_c3
        fmadd   d4, d2, d4, d20
        ldr_const d20, d_cos_c2
        fmadd   d4, d2, d4, d20
        ldr_const d20, d_cos_c1
        fmadd   d4, d2, d4, d20
        ldr_const d20, d_one
        fmadd   d4, d2, d4, d20                     // cos(r)

        // quadrant q & 3
        and     x9, x9, #3
        cbz     x9, fast_sincos_f64.q0
        cmp     x9, #1
        b.eq    fast_sincos_f64.q1
        cmp     x9, #2
        b.eq    fast_sincos_f64.q2
        // q == 3: sin = -cos_r, cos = sin_r
        fneg    d0, d4
        fmov    d1, d3
        ret
fast_sincos_f64.q0:
        fmov    d0, d3
        fmov    d1, d4
        ret
fast_sincos_f64.q1:
        fmov    d0, d4
        fneg    d1, d3
        ret
fast_sincos_f64.q2:
        fneg    d0, d3
        fneg    d1, d4
        ret

// ----------------------------------------------------------------------------
// (s0=sin_f32, s1=cos_f32) = fast_sincosf(s0)
// ----------------------------------------------------------------------------
fast_sincosf:
        // NON-LEAF: bl clobbers x30 (x86 `call` pushed it on the stack — the
        // NASM original could skip this; AArch64 cannot). Without the frame,
        // `ret` jumps back into fast_sincosf+8 = infinite self-loop.
        stp     x29, x30, [sp, #-16]!
        fcvt    d0, s0
        bl      fast_sincos_f64
        fcvt    s0, d0
        fcvt    s1, d1
        ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// d0 = log_f64(d0 = x > 0) — exact m*2^e reduction + atanh series
// ----------------------------------------------------------------------------
log_f64:
        fmov    x8, d0                          // IEEE bits
        mov     x9, x8
        lsr     x9, x9, #52
        and     x9, x9, #0x7FF
        sub     x9, x9, #1023                   // e

        movz    x10, #0xFFFF                    // 0x000FFFFFFFFFFFFF
        movk    x10, #0xFFFF, lsl #16
        movk    x10, #0xFFFF, lsl #32
        movk    x10, #0x000F, lsl #48
        and     x8, x8, x10
        movz    x10, #0x0000                    // 0x3FF0000000000000
        movk    x10, #0x3FF0, lsl #48
        orr     x8, x8, x10
        fmov    d0, x8                          // m in [1, 2)

        ldr_const d16, d_sqrt2
        fcmp    d0, d16
        b.lt    log_f64.reduced
        ldr_const d16, d_half
        fmul    d0, d0, d16
        add     x9, x9, #1
log_f64.reduced:
        ldr_const d16, d_one
        fsub    d2, d0, d16
        fadd    d3, d0, d16
        fdiv    d0, d2, d3                      // u
        fmul    d2, d0, d0                      // u^2

        ldr_const d3, d_inv13
        ldr_const d4, d_inv11
        fmadd   d3, d2, d3, d4
        ldr_const d4, d_inv9
        fmadd   d3, d2, d3, d4
        ldr_const d4, d_inv7
        fmadd   d3, d2, d3, d4
        ldr_const d4, d_inv5
        fmadd   d3, d2, d3, d4
        ldr_const d4, d_inv3
        fmadd   d3, d2, d3, d4
        ldr_const d4, d_one
        fmadd   d3, d2, d3, d4
        fmul    d3, d3, d0
        fadd    d3, d3, d3                      // 2u * poly = ln(m)

        scvtf   d4, x9                          // (double)e — signed like x86
        ldr_const d5, d_ln2_full
        fmadd   d3, d4, d5, d3                      // += e * ln2
        fmov    d0, d3
        ret

// ----------------------------------------------------------------------------
// d0 = exp_f64(d0) — range reduction + degree-10 Taylor (~1e-13)
// ----------------------------------------------------------------------------
exp_f64:
        ldr_const d16, d_log2e
        fmul    d1, d0, d16
        frintn  d1, d1                          // k_d
        fcvtzs  x9, d1                          // k -> x9 (x8 is ldr_const scratch!)

        ldr_const d17, d_ln2_hi
        fmsub   d0, d1, d17, d0
        ldr_const d17, d_ln2_lo
        fmsub   d0, d1, d17, d0                     // r in [-ln2/2, ln2/2]

        ldr_const d3, d_e10
        ldr_const d4, d_e9
        fmadd   d3, d0, d3, d4
        ldr_const d4, d_e8
        fmadd   d3, d0, d3, d4
        ldr_const d4, d_e7
        fmadd   d3, d0, d3, d4
        ldr_const d4, d_e6
        fmadd   d3, d0, d3, d4
        ldr_const d4, d_e5
        fmadd   d3, d0, d3, d4
        ldr_const d4, d_e4
        fmadd   d3, d0, d3, d4
        ldr_const d4, d_e3
        fmadd   d3, d0, d3, d4
        ldr_const d4, d_half
        fmadd   d3, d0, d3, d4
        ldr_const d4, d_one
        fmadd   d3, d0, d3, d4
        fmadd   d3, d0, d3, d4

        add     x9, x9, #1023
        lsl     x9, x9, #52
        fmov    d2, x9                          // 2^k
        fmul    d0, d3, d2
        ret

// ----------------------------------------------------------------------------
// void init_rope_freqs(double *out, uint64 head_dim, float rope_theta)
// x0=out, x1=head_dim, s0=theta
// ----------------------------------------------------------------------------
init_rope_freqs:
        stp     x19, x30, [sp, #-48]!
        stp     x20, x21, [sp, #16]
        str     d8, [sp, #32]

        mov     x19, x0                         // out
        mov     x20, x1                         // head_dim
        fcvt    d0, s0                          // theta -> f64
        bl      log_f64                         // d0 = ln(theta)
        ucvtf   d1, x20                         // (double)head_dim
        fdiv    d0, d0, d1
        fneg    d0, d0                          // step = -ln(theta)/head_dim
        fmov    d8, d0                          // step (callee-saved, saved)

        lsr     x20, x20, #1                    // half_dim
        mov     x21, #0                         // i
init_rope_freqs.lp:
        cmp     x21, x20
        b.hs    init_rope_freqs.done
        add     x8, x21, x21                    // 2*i
        ucvtf   d0, x8
        fmul    d0, d0, d8
        bl      exp_f64
        str     d0, [x19, x21, lsl #3]
        add     x21, x21, #1
        b       init_rope_freqs.lp
init_rope_freqs.done:
        ldr     d8, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// void compute_rope_cs(float *cos_out, float *sin_out, const double *inv_freq,
//                      uint64 half_dim, uint64 pos)
// x0=cos_out, x1=sin_out, x2=inv_freq, x3=half_dim, x4=pos
// ----------------------------------------------------------------------------
compute_rope_cs:
        stp     x19, x30, [sp, #-64]!
        stp     x20, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     d8, d9, [sp, #48]

        mov     x19, x0                         // cos_out
        mov     x20, x1                         // sin_out
        mov     x22, x2                         // inv_freq
        mov     x23, x3                         // half_dim
        ucvtf   d8, x4                          // (double)pos

        mov     x24, #0
compute_rope_cs.lp:
        cmp     x24, x23
        b.hs    compute_rope_cs.done
        ldr     d0, [x22, x24, lsl #3]
        fmul    d0, d8, d0                      // angle = pos * inv_freq[i]
        bl      fast_sincos_f64                 // d0=sin, d1=cos
        fcvt    s0, d0
        fcvt    s1, d1
        str     s0, [x20, x24, lsl #2]          // sin_out[i]
        str     s1, [x19, x24, lsl #2]          // cos_out[i]
        add     x24, x24, #1
        b       compute_rope_cs.lp
compute_rope_cs.done:
        ldp     d8, d9, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x20, x22, [sp, #16]
        ldp     x19, x30, [sp], #64
        ret

// ----------------------------------------------------------------------------
// void rope_apply(float *vec, const float *cos_b, const float *sin_b,
//                 uint64 n_heads, uint64 head_dim)
// x0=vec, x1=cos, x2=sin, x3=n_heads, x4=head_dim (half_dim multiple of 4)
// Split-half RoPE: out1 = x1*cos - x2*sin ; out2 = x2*cos + x1*sin
// ----------------------------------------------------------------------------
rope_apply:
        lsr     x5, x4, #1                      // half_dim
        lsl     x5, x5, #2                      // half_bytes
        add     x6, x5, x5                      // head_bytes
rope_apply.head_lp:
        cbz     x3, rope_apply.done
        add     x7, x0, x5                      // x2_ptr = x1_ptr + half_bytes
        mov     x8, #0                          // byte offset
rope_apply.dim_lp:
        cmp     x8, x5
        b.hs    rope_apply.next_head
        ldr     q0, [x0, x8]                    // x1
        ldr     q1, [x7, x8]                    // x2
        ldr     q2, [x1, x8]                    // cos
        ldr     q3, [x2, x8]                    // sin
        fmul    v4.4s, v0.4s, v2.4s             // x1 * cos
        fmls    v4.4s, v1.4s, v3.4s             // x1 * cos - x2 * sin
        fmul    v5.4s, v1.4s, v2.4s             // x2 * cos
        fmla    v5.4s, v0.4s, v3.4s             // x2 * cos + x1 * sin
        str     q4, [x0, x8]
        str     q5, [x7, x8]
        add     x8, x8, #16
        b       rope_apply.dim_lp
rope_apply.next_head:
        add     x0, x0, x6
        sub     x3, x3, #1
        b       rope_apply.head_lp
rope_apply.done:
        ret

// ----------------------------------------------------------------------------
// void rmsnorm(float *out, const float *x, const float *w, uint64 n, float eps)
// x0=out, x1=x, x2=w, x3=n (multiple of 32), s0=eps. In-place safe.
// ----------------------------------------------------------------------------
rmsnorm:
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        lsl     x4, x3, #2                      // n_bytes
        mov     x5, #0
rmsnorm.ss_lp:
        cmp     x5, x4
        b.hs    rmsnorm.ss_red
        add     x6, x1, x5
        ldr     q5, [x6]
        ldr     q6, [x6, #16]
        ldr     q16, [x6, #32]
        ldr     q17, [x6, #48]
        fmla    v1.4s, v5.4s, v5.4s
        fmla    v2.4s, v6.4s, v6.4s
        fmla    v3.4s, v16.4s, v16.4s
        fmla    v4.4s, v17.4s, v17.4s
        add     x5, x5, #64
        b       rmsnorm.ss_lp
rmsnorm.ss_red:
        faddp   v5.4s, v1.4s, v2.4s
        faddp   v6.4s, v3.4s, v4.4s
        faddp   v1.4s, v5.4s, v6.4s
        faddp   v1.4s, v1.4s, v1.4s
        faddp   s1, v1.2s                       // sum(x^2)

        lsr     x8, x4, #2                      // n
        ucvtf   s2, x8
        fdiv    s1, s1, s2                      // mean(x^2)
        fadd    s1, s1, s0                      // + eps
        fsqrt   s1, s1                          // rms
        fmov    s2, #1.0
        fdiv    s1, s2, s1                      // inv_rms
        dup     v1.4s, v1.s[0]

        mov     x5, #0
rmsnorm.scale_lp:
        cmp     x5, x4
        b.hs    rmsnorm.done
        add     x6, x1, x5
        ldr     q2, [x6]
        ldr     q3, [x6, #16]
        add     x6, x2, x5
        ldr     q16, [x6]
        ldr     q17, [x6, #16]
        fmul    v2.4s, v2.4s, v1.4s
        fmul    v3.4s, v3.4s, v1.4s
        fmul    v2.4s, v2.4s, v16.4s
        fmul    v3.4s, v3.4s, v17.4s
        add     x6, x0, x5
        str     q2, [x6]
        str     q3, [x6, #16]
        add     x5, x5, #32
        b       rmsnorm.scale_lp
rmsnorm.done:
        ret

// ----------------------------------------------------------------------------
// void softmax(float *x, uint64 n)   x0=x, x1=n (arbitrary n >= 1)
// ----------------------------------------------------------------------------
softmax:
        // frame 48B: x19 (buf) and x20 (n) are both live across the internal
        // loops AND both caller-saved — x20 in particular must be restored,
        // sample_top_p keeps its probs pointer in x20 across `bl softmax`.
        stp     x19, x30, [sp, #-48]!
        stp     x20, x21, [sp, #16]
        mov     x19, x0                         // x
        mov     x20, x1                         // n

        ldr     s6, [x19]                       // max = x[0]
        mov     x8, #1
softmax.max_lp:
        cmp     x8, x20
        b.hs    softmax.max_done
        ldr     s2, [x19, x8, lsl #2]
        fmax    s6, s6, s2
        add     x8, x8, #1
        b       softmax.max_lp
softmax.max_done:
        dup     v6.4s, v6.s[0]                  // v6 = max (survives fast_expf4)
        movi    v7.4s, #0                       // v7 = sum acc (survives too)
        mov     x8, #0

softmax.exp4_lp:
        add     x9, x8, #4
        cmp     x9, x20
        b.hi    softmax.exp1_lp
        add     x10, x19, x8, lsl #2            // byte ptr (reg+imm addressing invalid)
        ldr     q0, [x10]
        fsub    v0.4s, v0.4s, v6.4s
        bl      fast_expf4
        str     q0, [x10]
        fadd    v7.4s, v7.4s, v0.4s
        add     x8, x8, #4
        b       softmax.exp4_lp

softmax.exp1_lp:
        faddp   v5.4s, v7.4s, v7.4s             // [p01, p23, p01, p23]
        faddp   v5.4s, v5.4s, v5.4s             // [S, S, S, S]  (S = 4-lane total)
        mov     s7, v5.s[0]                     // scalar sum = lane 0 — a third
                                                // faddp here computes 2S; the x86
                                                // vhaddps chain has only two levels

softmax.tail_lp:
        cmp     x8, x20
        b.hs    softmax.norm
        ldr     s0, [x19, x8, lsl #2]
        fsub    s0, s0, s6
        bl      fast_expf_scalar
        str     s0, [x19, x8, lsl #2]
        fadd    s7, s7, s0
        add     x8, x8, #1
        b       softmax.tail_lp

softmax.norm:
        fmov    s2, #1.0
        fdiv    s7, s2, s7                      // inv_sum
        dup     v7.4s, v7.s[0]
        mov     x8, #0
softmax.norm4_lp:
        add     x9, x8, #4
        cmp     x9, x20
        b.hi    softmax.norm1_lp
        add     x10, x19, x8, lsl #2
        ldr     q0, [x10]
        fmul    v0.4s, v0.4s, v7.4s
        str     q0, [x10]
        add     x8, x8, #4
        b       softmax.norm4_lp
softmax.norm1_lp:
        cmp     x8, x20
        b.hs    softmax.done
        ldr     s0, [x19, x8, lsl #2]
        fmul    s0, s0, s7
        str     s0, [x19, x8, lsl #2]
        add     x8, x8, #1
        b       softmax.norm1_lp
softmax.done:
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// void silu_mul(float *gate_inout, const float *up, uint64 n)
// x0=gate, x1=up, x2=n (multiple of 8). Overflow-free SiLU:
//   e = exp(-|x|); num = (x<0) ? e : 1.0; out = (x*num/(1+e)) * up
// ----------------------------------------------------------------------------
silu_mul:
        stp     x19, x30, [sp, #-32]!
        stp     x20, x21, [sp, #16]
        mov     x19, x0                         // gate
        mov     x20, x1                         // up
        lsl     x21, x2, #2                     // n_bytes

        ldr_const s16, i_abs_mask
        dup     v16.4s, v16.s[0]                // 0x7FFFFFFF (survives expf4)
        ldr_const s17, i_sign_mask
        dup     v17.4s, v17.s[0]                // 0x80000000
        ldr_const s18, f_one
        dup     v18.4s, v18.s[0]                // 1.0f

        mov     x11, #0                         // counter — NOT x8: fast_expf4's
silu_mul.lp:                                    // ldr_const clobbers x8 every call!
        cmp     x11, x21
        b.hs    silu_mul.done
        add     x9, x19, x11
        ldr     q6, [x9]                        // x = gate
        add     x10, x20, x11
        ldr     q7, [x10]                       // up
        and     v0.16b, v6.16b, v16.16b         // |x|
        eor     v0.16b, v0.16b, v17.16b         // -|x| <= 0
        bl      fast_expf4                      // e = exp(-|x|) in [0,1]
        // BSL is a BITWISE select — it needs a full-lane mask (all 32 bits),
        // not the single sign bit x86 vblendvps uses as a selector. cmlt #0
        // produces all-ones per lane where x < 0.
        cmlt    v20.4s, v6.4s, #0
        mov     v1.16b, v20.16b
        bsl     v1.16b, v0.16b, v18.16b         // (x<0) ? e : 1.0f
        fadd    v0.4s, v0.4s, v18.4s            // 1 + e
        fmul    v1.4s, v1.4s, v6.4s             // x * num
        fdiv    v1.4s, v1.4s, v0.4s             // silu(x)
        fmul    v1.4s, v1.4s, v7.4s             // * up
        str     q1, [x9]
        add     x11, x11, #16
        b       silu_mul.lp
silu_mul.done:
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// void vec_add(float *dst, const float *src, uint64 n)  x0,x1,x2 (n mult of 32)
// ----------------------------------------------------------------------------
vec_add:
        lsl     x4, x2, #2                      // n_bytes
        mov     x5, #0
vec_add.lp:
        cmp     x5, x4
        b.hs    vec_add.done
        add     x6, x0, x5
        add     x7, x1, x5
        ldr     q0, [x6]
        ldr     q1, [x6, #16]
        ldr     q2, [x6, #32]
        ldr     q3, [x6, #48]
        ldr     q16, [x7]
        ldr     q17, [x7, #16]
        ldr     q18, [x7, #32]
        ldr     q19, [x7, #48]
        fadd    v0.4s, v0.4s, v16.4s
        fadd    v1.4s, v1.4s, v17.4s
        fadd    v2.4s, v2.4s, v18.4s
        fadd    v3.4s, v3.4s, v19.4s
        str     q0, [x6]
        str     q1, [x6, #16]
        str     q2, [x6, #32]
        str     q3, [x6, #48]
        add     x5, x5, #64
        b       vec_add.lp
vec_add.done:
        ret

// ----------------------------------------------------------------------------
// uint64 argmax_f32(const float *x, uint64 n)  x0=x, x1=n -> x0 (first on tie)
// ----------------------------------------------------------------------------
argmax_f32:
        cmp     x1, #4
        b.hs    argmax_f32.vec_init

argmax_f32.scalar_init:
        mov     x9, #0                          // best_idx
        ldr     s0, [x0]                        // best_val
        mov     x8, #1
argmax_f32.tail_lp:
        cmp     x8, x1
        b.hs    argmax_f32.done
        ldr     s1, [x0, x8, lsl #2]
        fcmp    s1, s0
        b.le    argmax_f32.tail_next            // <= keep old (strict > wins, NaN skipped)
        fmov    s0, s1
        mov     x9, x8
argmax_f32.tail_next:
        add     x8, x8, #1
        b       argmax_f32.tail_lp

argmax_f32.vec_init:
        stp     x19, x30, [sp, #-64]!
        ldr     q0, [x0]                        // best_vals = x[0..3]
        adrp    x8, i_iota4
        add     x8, x8, :lo12:i_iota4
        ldr     q1, [x8]                        // best_idxs = [0,1,2,3]
        movi    v3.4s, #4                       // step = [4,4,4,4]
        add     v2.4s, v1.4s, v3.4s             // cur_idxs = [4,5,6,7]
        mov     x8, #4
        and     x10, x1, #-4                    // n4 = n & ~3
argmax_f32.v_lp:
        cmp     x8, x10
        b.hs    argmax_f32.v_red
        add     x11, x0, x8, lsl #2             // byte ptr
        ldr     q4, [x11]
        fcmgt   v5.4s, v4.4s, v0.4s             // strict > (first index wins)
        bit     v0.16b, v4.16b, v5.16b          // v0 = mask ? v4 : v0
        bit     v1.16b, v2.16b, v5.16b
        add     v2.4s, v2.4s, v3.4s
        add     x8, x8, #4
        b       argmax_f32.v_lp

argmax_f32.v_red:
        sub     sp, sp, #64
        str     q0, [sp]
        str     q1, [sp, #16]
        ldr     s0, [sp]                        // best_val
        ldr     w9, [sp, #16]                   // best_idx
        mov     w10, #1
argmax_f32.red4:
        cmp     w10, #4
        b.hs    argmax_f32.v_tail
        ldr     s1, [sp, x10, lsl #2]
        add     x11, sp, #16
        ldr     w11, [x11, x10, lsl #2]
        fcmp    s1, s0
        b.gt    argmax_f32.take4
        b.lt    argmax_f32.next4
        cmp     x11, x9                         // tie: keep smaller index
        b.hs    argmax_f32.next4
argmax_f32.take4:
        fmov    s0, s1
        mov     x9, x11
argmax_f32.next4:
        add     w10, w10, #1
        b       argmax_f32.red4

argmax_f32.v_tail:
        add     sp, sp, #64
        ldp     x19, x30, [sp], #64
        b       argmax_f32.tail_lp

argmax_f32.done:
        mov     x0, x9
        ret

// ----------------------------------------------------------------------------
// uint64 sample_top_p(float *logits, float *probs, uint64 vocab,
//                     float temp, float topp, uint64 *rng_state)
// x0=logits, x1=probs, x2=vocab, s0=temp, s1=topp, x3=&rng -> x0 = token id
// ----------------------------------------------------------------------------
sample_top_p:
        // frame 80B: x19-x23 are callee-saved by the ABI and this function
        // uses x19 (logits), x20 (probs), x21 (vocab), x22 (&rng) across
        // `bl softmax` — ALL must be saved. (x20 not being saved garbled the
        // caller's prompt-length counter in the run_tokens stats print.)
        stp     x19, x30, [sp, #-80]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     d8, d9, [sp, #48]

        mov     x19, x0                         // logits
        mov     x20, x1                         // probs
        mov     x21, x2                         // vocab
        mov     x22, x3                         // &rng
        fmov    d8, d1                          // topp (callee-saved, saved)

        // probs[i] = logits[i] * (1/temp)
        fmov    s2, #1.0
        fdiv    s2, s2, s0                      // inv_temp
        dup     v2.4s, v2.s[0]
        mov     x8, #0
sample_top_p.sc4_lp:
        add     x9, x8, #4
        cmp     x9, x21
        b.hi    sample_top_p.sc_tail
        add     x10, x19, x8, lsl #2
        ldr     q3, [x10]
        fmul    v3.4s, v3.4s, v2.4s
        add     x11, x20, x8, lsl #2
        str     q3, [x11]
        add     x8, x8, #4
        b       sample_top_p.sc4_lp
sample_top_p.sc_tail:
        cmp     x8, x21
        b.hs    sample_top_p.do_sm
        ldr     s3, [x19, x8, lsl #2]
        fmul    s3, s3, s2
        str     s3, [x20, x8, lsl #2]
        add     x8, x8, #1
        b       sample_top_p.sc_tail

sample_top_p.do_sm:
        mov     x0, x20
        mov     x1, x21
        bl      softmax

        // xorshift64* -> u in [0,1)
        ldr     x9, [x22]
        lsr     x10, x9, #12
        eor     x9, x9, x10
        lsl     x10, x9, #25
        eor     x9, x9, x10
        lsr     x10, x9, #27
        eor     x9, x9, x10
        str     x9, [x22]
        mov     x10, #0xDD1D
        movk    x10, #0x4F6C, lsl #16
        movk    x10, #0xF491, lsl #32
        movk    x10, #0x2545, lsl #48           // 0x2545F4914F6CDD1D
        mul     x9, x9, x10
        lsr     x9, x9, #40                     // top 24 bits
        ucvtf   s0, w9
        ldr_const s2, f_inv_2p24
        fmul    s0, s0, s2                      // u in [0,1)

        // topp filter (s8 already holds topp — low lane of saved d8)
        fmov    s4, #1.0
        fsub    s5, s4, s8                      // 1 - topp
        ldr_const s2, f_tiny
        fcmp    s5, s2
        b.le    sample_top_p.full_cdf

        // min_p = max_p * (1 - topp); keep p >= min_p
        ldr     s3, [x20]
        mov     x8, #1
sample_top_p.mp_lp:
        cmp     x8, x21
        b.hs    sample_top_p.mp_done
        ldr     s2, [x20, x8, lsl #2]
        fmax    s3, s3, s2
        add     x8, x8, #1
        b       sample_top_p.mp_lp
sample_top_p.mp_done:
        fmul    s3, s3, s5                      // min_p

        // kept-sum
        movi    v6.4s, #0                       // s6 = 0
        mov     x8, #0
sample_top_p.sum_lp:
        cmp     x8, x21
        b.hs    sample_top_p.sum_done
        ldr     s7, [x20, x8, lsl #2]
        fcmp    s7, s3
        b.lt    sample_top_p.sum_skip
        fadd    s6, s6, s7
sample_top_p.sum_skip:
        add     x8, x8, #1
        b       sample_top_p.sum_lp
sample_top_p.sum_done:
        fmul    s0, s0, s6                      // target = u * kept_sum
        movi    v6.4s, #0
        mov     x9, #0                          // idx
        mov     x10, #0                         // last valid idx
sample_top_p.cdf_filt:
        cmp     x9, x21
        b.hs    sample_top_p.ret_last
        ldr     s7, [x20, x9, lsl #2]
        fcmp    s7, s3
        b.lt    sample_top_p.cf_next
        mov     x10, x9
        fadd    s6, s6, s7
        fcmp    s6, s0
        b.ge    sample_top_p.ret_rax
sample_top_p.cf_next:
        add     x9, x9, #1
        b       sample_top_p.cdf_filt
sample_top_p.ret_last:
        mov     x9, x10
        b       sample_top_p.ret_rax

sample_top_p.full_cdf:
        movi    v6.4s, #0
        mov     x9, #0
sample_top_p.cdf_lp:
        cmp     x9, x21
        b.hs    sample_top_p.ret_end
        ldr     s7, [x20, x9, lsl #2]
        fadd    s6, s6, s7
        fcmp    s6, s0
        b.ge    sample_top_p.ret_rax
        add     x9, x9, #1
        b       sample_top_p.cdf_lp
sample_top_p.ret_end:
        sub     x9, x21, #1
sample_top_p.ret_rax:
        mov     x0, x9
        ldp     d8, d9, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #80
        ret

// ----------------------------------------------------------------------------
        .section .rodata
        .balign 16
i_iota4:        .word 0, 1, 2, 3
// Float32 constants (mirror shared/math.asm rodata verbatim)
f_one:          .float 1.0
f_exp_hi:       .float 88.3762626647949
f_exp_lo:       .float -87.3365447504000
f_log2e:        .float 1.4426950408889634
f_ln2_hi:       .float 0.693359375
f_ln2_lo:       .float -0.000212194440
f_exp_c2:       .float 0.5
f_exp_c3:       .float 0.1666666716337204
f_exp_c4:       .float 0.0416666679084301
f_exp_c5:       .float 0.008333333767950535
f_exp_c6:       .float 0.0013888889225199819
f_inv_2p24:     .float 5.960464477539063e-8
f_tiny:         .float 1.0e-5
i_abs_mask:     .word 0x7FFFFFFF
i_sign_mask:    .word 0x80000000

        .balign 16
// Float64 constants (mirror shared/math.asm rodata verbatim)
d_one:          .double 1.0
d_half:         .double 0.5
d_sqrt2:        .double 1.4142135623730951
d_ln2_full:     .double 0.69314718055994530942
d_log2e:        .double 1.44269504088896340736
d_ln2_hi:       .double 0.69314718055994530942
d_ln2_lo:       .double 0.0
d_inv_pio2:     .double 0.63661977236758134308
d_pio2_hi:      .double 1.5707963267341256      // = 0x3FF921FB54400000 (exact hi 33 bits of pi/2)
d_pio2_lo:      .double 6.077100506506192e-11   // = 0x3DD0B4611A626331 (pi/2 - pio2_hi)

// sin(r) odd Taylor coefficients: -1/3!, 1/5!, -1/7!, 1/9!, -1/11!
d_sin_s1:       .double -0.16666666666666666667
d_sin_s2:       .double 0.00833333333333333333
d_sin_s3:       .double -0.00019841269841269841
d_sin_s4:       .double 0.00000275573192239859
d_sin_s5:       .double -0.00000002505210838544

// cos(r) even Taylor coefficients: -1/2!, 1/4!, -1/6!, 1/8!, -1/10!
d_cos_c1:       .double -0.5
d_cos_c2:       .double 0.04166666666666666667
d_cos_c3:       .double -0.00138888888888888889
d_cos_c4:       .double 0.00002480158730158730
d_cos_c5:       .double -0.00000027557319223986

// log_f64 series coefficients: 1/3, 1/5, 1/7, 1/9, 1/11, 1/13
d_inv3:         .double 0.33333333333333333333
d_inv5:         .double 0.2
d_inv7:         .double 0.14285714285714285714
d_inv9:         .double 0.11111111111111111111
d_inv11:        .double 0.09090909090909090909
d_inv13:        .double 0.07692307692307692308

// exp_f64 Taylor coefficients: 1/3! .. 1/10!
d_e3:           .double 0.16666666666666666667
d_e4:           .double 0.04166666666666666667
d_e5:           .double 0.00833333333333333333
d_e6:           .double 0.00138888888888888889
d_e7:           .double 0.00019841269841269841
d_e8:           .double 0.00002480158730158730
d_e9:           .double 0.00000275573192239859
d_e10:          .double 0.00000027557319223986

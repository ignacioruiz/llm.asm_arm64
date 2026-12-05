// ============================================================================
// aarch64/matmul.s — NEON + SDOT Q8_0 matmul kernels (zero libc)
// Port of shared/matmul.asm.
//
// Weight layout (per-row split Q8_0, block size = 32, int8 in [-127, 127]):
//   v2 (FP16 scales): row_stride = K + (K >> 4); scales = K/32 fp16
//   v1 (FP32 scales): row_stride = K + (K >> 3); scales = K/32 fp32
//
// Function mapping vs x86:
//   matmul_q8_0_range  = x86 FAST_Q8=1 path (INT8xINT8). The x86
//                        vpabsb/vpsignb/vpmaddubsw/vpmaddwd chain collapses to
//                        2x `sdot v.4s, w.16b, x.16b` per 32-byte block —
//                        SDOT does signed 8-bit 4-way dots natively.
//   matmul_f32_range   = x86 FAST_Q8=0 path (Q8_0 x FP32 activations), kept
//                        as a separate entry point for exact-parity runs.
//   dot_f32 / saxpy_f32 = dot_f32_avx2 / saxpy_f32_avx2.
//
// Accumulation note: int32 block dots are exact (|dot| <= 32*127*127 < 2^24,
// exactly representable in f32). A single sequential f32 accumulator per row
// matches the NumPy reference's block order exactly.
//
// matmul_q8_0_range_fast (opt-in, --fast / matmul_set_fast(1)): same int8
// dots, but scaled into a 4-lane f32 accumulator with ONE horizontal reduce
// per row (llama.cpp's decode scheme). Removes per-block compute, so it pays
// only while the engine is compute-bound (M2: +7.8% at t=1, flat at t>=2 where
// the M2 is bandwidth-bound). The FP summation tree differs from x86, so it
// is NOT bit-exact and must never be the default.
// Dispatch: a single cbnz on g_fast at the top of matmul_q8_0_range (tail
// call, args untouched) — covers all call sites (main slice, worker, 1-thread).
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .text

        .global matmul_set_fp16
        .global quantize_x_q8_0
        .global dequant_row_q8_0
        .global matmul_q8_0_range
        .global matmul_q8_0_range_fast
        .global matmul_set_fast
        .global matmul_f32_range
        .global dot_f32
        .global saxpy_f32

        .macro ldr_const reg, sym
        adrp    x8, \sym
        add     x8, x8, :lo12:\sym
        ldr     \reg, [x8]
        .endm

// ----------------------------------------------------------------------------
// void matmul_set_fp16(uint64 is_fp16)   x0
// ----------------------------------------------------------------------------
        .type   matmul_set_fp16, %function
matmul_set_fp16:
        adrp    x8, g_fp16_scales
        add     x8, x8, :lo12:g_fp16_scales
        cbnz    x0, matmul_set_fp16.one
        str     wzr, [x8]
        ret
matmul_set_fp16.one:
        mov     w9, #1
        str     w9, [x8]
        ret
        .size   matmul_set_fp16, . - matmul_set_fp16

// ----------------------------------------------------------------------------
// void quantize_x_q8_0(const float *x, uint64 K)   x0=x, x1=K (mult of 32)
// Per 32-float block: xs[b] = max|x|/127; q = clamp(rint(x*127/max), -127,127)
// packed linearly into q8_xq[b*32..]. NEON sqxtn/sqxtn2 narrowing preserves
// linear element order — no permute fixup needed (vs x86 vpermd).
// Register map: v6=abs_mask const, v7=-127 clamp const, v24=127, v25=1/127,
// v16-v23 original x, v0-v5 temps. Originals stay intact through the max tree
// (abs goes to temps). Frameless leaf (x0-x12, v0-v7, v16-v25).
// ----------------------------------------------------------------------------
        .type   quantize_x_q8_0, %function
quantize_x_q8_0:
        lsr     x9, x1, #5                      // nb = K / 32
        adrp    x10, q8_xq
        add     x10, x10, :lo12:q8_xq           // q8_xq ptr
        adrp    x11, q8_xs
        add     x11, x11, :lo12:q8_xs           // q8_xs ptr

        adrp    x8, q8_tbl
        add     x8, x8, :lo12:q8_tbl
        ldp     s6, s24, [x8, #0]               // s6 = abs_mask, s24 = 127.0f
        ldp     s25, s7, [x8, #8]               // s25 = 1/127, s7 = min_i8b
        dup     v6.4s, v6.s[0]
        dup     v7.16b, v7.b[0]

        mov     x12, #0                         // b
quantize_x_q8_0.lp:
        cmp     x12, x9
        b.hs    quantize_x_q8_0.done

        // load 32 floats (8 q-regs, originals preserved)
        ldp     q16, q17, [x0]
        ldp     q18, q19, [x0, #32]
        ldp     q20, q21, [x0, #64]
        ldp     q22, q23, [x0, #96]
        add     x0, x0, #128

        // abs copies (temps only — originals untouched), fold into v0.
        // NOTE: pairwise-max is NOT faddp (that ADDS!) — the across-lane max
        // is `fmaxv s, v.4s` (no FMAXP exists in NEON).
        and     v0.16b, v16.16b, v6.16b
        and     v1.16b, v17.16b, v6.16b
        and     v2.16b, v18.16b, v6.16b
        and     v3.16b, v19.16b, v6.16b
        fmax    v0.4s, v0.4s, v1.4s
        fmax    v0.4s, v0.4s, v2.4s
        fmax    v0.4s, v0.4s, v3.4s
        and     v1.16b, v20.16b, v6.16b
        and     v2.16b, v21.16b, v6.16b
        and     v3.16b, v22.16b, v6.16b
        fmax    v0.4s, v0.4s, v1.4s
        fmax    v0.4s, v0.4s, v2.4s
        fmax    v0.4s, v0.4s, v3.4s
        and     v1.16b, v23.16b, v6.16b
        fmax    v0.4s, v0.4s, v1.4s
        fmaxv   s0, v0.4s                       // lane0 = max_abs

        // xs[b] = max_abs * (1/127). NOTE: scalar aliases s1/s2/s0 map to
        // v1/v2/v0 — consumed max-tree temps, NOT to the original-x registers
        // v16-v23 (an s17/s18 extract would silently destroy x elements).
        fmul    s1, s0, s25
        str     s1, [x11], #4

        // inv = (max_abs > 0) ? 127/max_abs : 0
        fmov    s2, s0
        fcmp    s2, #0.0
        b.le    quantize_x_q8_0.zinv
        fdiv    s0, s24, s2
        b       quantize_x_q8_0.inv_ok
quantize_x_q8_0.zinv:
        movi    v0.4s, #0
quantize_x_q8_0.inv_ok:
        dup     v0.4s, v0.s[0]

        // q = rint(x * inv)  (RNE — matches x86 vcvtps2dq under MXCSR RNE)
        fmul    v16.4s, v16.4s, v0.4s
        fmul    v17.4s, v17.4s, v0.4s
        fmul    v18.4s, v18.4s, v0.4s
        fmul    v19.4s, v19.4s, v0.4s
        fmul    v20.4s, v20.4s, v0.4s
        fmul    v21.4s, v21.4s, v0.4s
        fmul    v22.4s, v22.4s, v0.4s
        fmul    v23.4s, v23.4s, v0.4s
        fcvtns  v16.4s, v16.4s
        fcvtns  v17.4s, v17.4s
        fcvtns  v18.4s, v18.4s
        fcvtns  v19.4s, v19.4s
        fcvtns  v20.4s, v20.4s
        fcvtns  v21.4s, v21.4s
        fcvtns  v22.4s, v22.4s
        fcvtns  v23.4s, v23.4s

        // narrow s32 -> s16 -> s8 (saturating), linear order preserved
        sqxtn   v0.4h, v16.4s
        sqxtn2  v0.8h, v17.4s                   // elements 0..7
        sqxtn   v1.4h, v18.4s
        sqxtn2  v1.8h, v19.4s                   // elements 8..15
        sqxtn   v2.4h, v20.4s
        sqxtn2  v2.8h, v21.4s                   // elements 16..23
        sqxtn   v3.4h, v22.4s
        sqxtn2  v3.8h, v23.4s                   // elements 24..31
        sqxtn   v4.8b, v0.8h
        sqxtn2  v4.16b, v1.8h                   // elements 0..15
        sqxtn   v5.8b, v2.8h
        sqxtn2  v5.16b, v3.8h                   // elements 16..31
        // clamp >= -127 (prevents -128 overflow)
        smax    v4.16b, v4.16b, v7.16b
        smax    v5.16b, v5.16b, v7.16b
        stp     q4, q5, [x10], #32

        add     x12, x12, #1
        b       quantize_x_q8_0.lp
quantize_x_q8_0.done:
        ret
        .size   quantize_x_q8_0, . - quantize_x_q8_0

// ----------------------------------------------------------------------------
// void dequant_row_q8_0(const void *row, float *out, uint64 K)
// x0=row, x1=out, x2=K (mult of 32). s8 -> f32 * scale per 32-block.
// ----------------------------------------------------------------------------
        .type   dequant_row_q8_0, %function
dequant_row_q8_0:
        lsr     x11, x2, #5                     // nb
        add     x12, x0, x2                     // scales ptr
        adrp    x8, g_fp16_scales
        add     x8, x8, :lo12:g_fp16_scales
        ldr     w9, [x8]
        mov     x10, #0                         // b
dequant_row_q8_0.lp:
        cmp     x10, x11
        b.hs    dequant_row_q8_0.done
        cbnz    w9, dequant_row_q8_0.f16
        ldr     s4, [x12], #4                   // fp32 scale
        b       dequant_row_q8_0.sc_ok
dequant_row_q8_0.f16:
        ldr     h4, [x12], #2                   // fp16 scale
        fcvt    s4, h4
dequant_row_q8_0.sc_ok:
        ldp     q0, q1, [x0], #32
        sxtl    v2.8h, v0.8b
        sxtl2   v3.8h, v0.16b
        sxtl    v5.4s, v2.4h
        sxtl2   v6.4s, v2.8h
        sxtl    v7.4s, v3.4h
        sxtl2   v16.4s, v3.8h
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        scvtf   v16.4s, v16.4s
        fmul    v5.4s, v5.4s, v4.s[0]
        fmul    v6.4s, v6.4s, v4.s[0]
        fmul    v7.4s, v7.4s, v4.s[0]
        fmul    v16.4s, v16.4s, v4.s[0]
        stp     q5, q6, [x1]
        stp     q7, q16, [x1, #32]

        sxtl    v2.8h, v1.8b
        sxtl2   v3.8h, v1.16b
        sxtl    v5.4s, v2.4h
        sxtl2   v6.4s, v2.8h
        sxtl    v7.4s, v3.4h
        sxtl2   v16.4s, v3.8h
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        scvtf   v7.4s, v7.4s
        scvtf   v16.4s, v16.4s
        fmul    v5.4s, v5.4s, v4.s[0]
        fmul    v6.4s, v6.4s, v4.s[0]
        fmul    v7.4s, v7.4s, v4.s[0]
        fmul    v16.4s, v16.4s, v4.s[0]
        stp     q5, q6, [x1, #64]
        stp     q7, q16, [x1, #96]
        add     x1, x1, #128

        add     x10, x10, #1
        b       dequant_row_q8_0.lp
dequant_row_q8_0.done:
        ret
        .size   dequant_row_q8_0, . - dequant_row_q8_0

// ----------------------------------------------------------------------------
// void matmul_q8_0_range(const void *W, const float *x, float *out,
//                        uint64 K, uint64 r0, uint64 r1)
// x0=W, x1=x (unused — Q8 activations come from q8_xq/q8_xs), x2=out,
// x3=K, x4=r0, x5=r1. INT8xINT8 via exact x86 vpabsb/vpsignb/vpmaddubsw
// parity (handles w == -128 wrapping negation) + single integer block sum:
//   total = sum_b ((float)sum32(vpabsb(x)*vpsignb(w,x))) * (ws[b]*xs[b])
// Single sequential accumulator — matches x86 & NumPy bit-exact block order.
// ----------------------------------------------------------------------------
// void matmul_set_fast(uint64 on)  x0 — select the llama-style 4-lane-acc kernel.
// NOT bit-exact with x86 (different FP summation tree; changes ~86% of outputs
// by ~1 ulp). Default = 0 = bit-exact kernel. See notes/06-g5-assessment.md.
        .type   matmul_set_fast, %function
matmul_set_fast:
        adrp    x8, g_fast
        add     x8, x8, :lo12:g_fast
        str     w0, [x8]
        ret
        .size   matmul_set_fast, . - matmul_set_fast

        .type   matmul_q8_0_range, %function
matmul_q8_0_range:
        adrp    x8, g_fast
        add     x8, x8, :lo12:g_fast
        ldr     w8, [x8]
        cbnz    w8, matmul_q8_0_range_fast    // tail-call: args untouched
        stp     x19, x30, [sp, #-80]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]

        subs    x21, x5, x4                     // rows_left — SUBS: x86 `sub`
        b.le    matmul_q8_0_range.exit          // set flags; plain `sub` does NOT!
        lsl     x22, x4, #2
        add     x22, x2, x22                    // out ptr
        lsr     x23, x3, #5                     // nb = K / 32

        adrp    x24, g_fp16_scales
        add     x24, x24, :lo12:g_fp16_scales
        ldr     w24, [x24]                      // is_fp16

        mov     x25, x3                         // row_stride = K + K>>(4|3)
        cbnz    x24, matmul_q8_0_range.stride16
        lsr     x25, x25, #3
        b       matmul_q8_0_range.stride_ok
matmul_q8_0_range.stride16:
        lsr     x25, x25, #4
matmul_q8_0_range.stride_ok:
        add     x25, x25, x3
        mul     x8, x4, x25
        add     x19, x0, x8                     // w ptr (advanced per row)

        mov     x20, x21                        // rows remaining
matmul_q8_0_range.row_lp:
        mov     x8, x19                         // w_q ptr
        add     x9, x19, x3                     // ws ptr
        adrp    x10, q8_xq
        add     x10, x10, :lo12:q8_xq           // xq ptr (reset per row)
        adrp    x11, q8_xs
        add     x11, x11, :lo12:q8_xs           // xs ptr

        movi    v24.4s, #0                      // f32 row accumulator (lane 0)
        mov     x12, #0                         // b

        cbnz    w24, matmul_q8_0_range.v2_entry

// G5 finding (2026-11-29): 4-row interleaved variants (shared/unshared x-block)
// win +7-22% in isolated benchmarks but LOSE ~18% in-engine (decode 53->44
// tok/s): the engine streams 5 disjoint cold weight regions per layer and the
// wider per-iteration footprint inverts the ILP/bandwidth tradeoff. The
// original 1-row loop is the best measured in-engine kernel; both experiments
// and the variant bench are preserved in golden/g5/ and bench_matmul.s.
        // odd nb: run one single block first so the pair loop stays aligned;
        // accumulation order (b=0,1,2,...) is preserved either way.
        tbz     x23, #0, matmul_q8_0_range.blk2_v1
        movi    v16.4s, #0
        ldp     q0, q1, [x8], #32
        ldp     q4, q5, [x10], #32
        abs     v25.16b, v4.16b
        cmlt    v26.16b, v4.16b, #0
        neg     v27.16b, v0.16b
        bit     v0.16b, v27.16b, v26.16b
        sdot    v16.4s, v25.16b, v0.16b
        abs     v28.16b, v5.16b
        cmlt    v29.16b, v5.16b, #0
        neg     v30.16b, v1.16b
        bit     v1.16b, v30.16b, v29.16b
        sdot    v16.4s, v28.16b, v1.16b
        addv    s16, v16.4s
        scvtf   s16, s16
        ldr     s18, [x9], #4
        ldr     s20, [x11], #4
        fmul    s18, s18, s20
        fmul    s16, s16, s18
        fadd    s24, s24, s16
matmul_q8_0_range.blk2_v1:
        // 2 blocks per iteration, INDEPENDENT chains (v16/v17), ordered adds:
        // s24 += S(b) then S(b+1) — identical FP sequence to the 1-row loop,
        // so results are bit-exact; the two chains' loads/FP overlap (G5 fix).
        lsr     x12, x23, #1                    // pairs
        cbz     x12, matmul_q8_0_range.row_end
        // Reg map for both pair loops (all caller-saved; zero v8-v15):
        //   loads: v0-v3 (w), v4-v7 (x) | dot temps: v16,v17 | row acc: s24
        //   vpsignb temps: v25-v30 | ws: s18,s19 | xs: s20,s21
matmul_q8_0_range.blk_v1:
        movi    v16.4s, #0
        movi    v17.4s, #0
        ldp     q0, q1, [x8]
        ldp     q2, q3, [x8, #32]
        add     x8, x8, #64
        ldp     q4, q5, [x10]
        ldp     q6, q7, [x10, #32]
        add     x10, x10, #64
        abs     v25.16b, v4.16b
        cmlt    v26.16b, v4.16b, #0
        neg     v27.16b, v0.16b
        bit     v0.16b, v27.16b, v26.16b
        sdot    v16.4s, v25.16b, v0.16b
        abs     v28.16b, v5.16b
        cmlt    v29.16b, v5.16b, #0
        neg     v30.16b, v1.16b
        bit     v1.16b, v30.16b, v29.16b
        sdot    v16.4s, v28.16b, v1.16b
        abs     v25.16b, v6.16b
        cmlt    v26.16b, v6.16b, #0
        neg     v27.16b, v2.16b
        bit     v2.16b, v27.16b, v26.16b
        sdot    v17.4s, v25.16b, v2.16b
        abs     v28.16b, v7.16b
        cmlt    v29.16b, v7.16b, #0
        neg     v30.16b, v3.16b
        bit     v3.16b, v30.16b, v29.16b
        sdot    v17.4s, v28.16b, v3.16b
        addv    s16, v16.4s
        addv    s17, v17.4s
        scvtf   s16, s16
        scvtf   s17, s17
        ldp     s18, s19, [x9], #8              // ws[b], ws[b+1]
        ldp     s20, s21, [x11], #8             // xs[b], xs[b+1]
        fmul    s18, s18, s20
        fmul    s19, s19, s21
        fmul    s16, s16, s18
        fmul    s17, s17, s19
        fadd    s24, s24, s16                   // block b (in order)
        fadd    s24, s24, s17                   // block b+1 (in order)
        subs    x12, x12, #1
        b.ne    matmul_q8_0_range.blk_v1
        b       matmul_q8_0_range.row_end

matmul_q8_0_range.v2_entry:
        tbz     x23, #0, matmul_q8_0_range.blk2_v2
        movi    v16.4s, #0
        ldp     q0, q1, [x8], #32
        ldp     q4, q5, [x10], #32
        abs     v25.16b, v4.16b
        cmlt    v26.16b, v4.16b, #0
        neg     v27.16b, v0.16b
        bit     v0.16b, v27.16b, v26.16b
        sdot    v16.4s, v25.16b, v0.16b
        abs     v28.16b, v5.16b
        cmlt    v29.16b, v5.16b, #0
        neg     v30.16b, v1.16b
        bit     v1.16b, v30.16b, v29.16b
        sdot    v16.4s, v28.16b, v1.16b
        addv    s16, v16.4s
        scvtf   s16, s16
        ldr     h18, [x9], #2
        fcvt    s18, h18
        ldr     s20, [x11], #4
        fmul    s18, s18, s20
        fmul    s16, s16, s18
        fadd    s24, s24, s16
matmul_q8_0_range.blk2_v2:
        // 2-block unroll, independent chains, ordered adds (bit-exact).
        lsr     x12, x23, #1
        cbz     x12, matmul_q8_0_range.row_end
matmul_q8_0_range.blk_v2:
        movi    v16.4s, #0
        movi    v17.4s, #0
        ldp     q0, q1, [x8]
        ldp     q2, q3, [x8, #32]
        add     x8, x8, #64
        ldp     q4, q5, [x10]
        ldp     q6, q7, [x10, #32]
        add     x10, x10, #64
        abs     v25.16b, v4.16b
        cmlt    v26.16b, v4.16b, #0
        neg     v27.16b, v0.16b
        bit     v0.16b, v27.16b, v26.16b
        sdot    v16.4s, v25.16b, v0.16b
        abs     v28.16b, v5.16b
        cmlt    v29.16b, v5.16b, #0
        neg     v30.16b, v1.16b
        bit     v1.16b, v30.16b, v29.16b
        sdot    v16.4s, v28.16b, v1.16b
        abs     v25.16b, v6.16b
        cmlt    v26.16b, v6.16b, #0
        neg     v27.16b, v2.16b
        bit     v2.16b, v27.16b, v26.16b
        sdot    v17.4s, v25.16b, v2.16b
        abs     v28.16b, v7.16b
        cmlt    v29.16b, v7.16b, #0
        neg     v30.16b, v3.16b
        bit     v3.16b, v30.16b, v29.16b
        sdot    v17.4s, v28.16b, v3.16b
        addv    s16, v16.4s
        addv    s17, v17.4s
        scvtf   s16, s16
        scvtf   s17, s17
        ldr     h18, [x9], #2                   // ws[b] fp16
        fcvt    s18, h18
        ldr     h19, [x9], #2                   // ws[b+1]
        fcvt    s19, h19
        ldp     s20, s21, [x11], #8             // xs[b], xs[b+1]
        fmul    s18, s18, s20
        fmul    s19, s19, s21
        fmul    s16, s16, s18
        fmul    s17, s17, s19
        fadd    s24, s24, s16                   // block b (in order)
        fadd    s24, s24, s17                   // block b+1 (in order)
        subs    x12, x12, #1
        b.ne    matmul_q8_0_range.blk_v2
        b       matmul_q8_0_range.row_end

matmul_q8_0_range.row_end:
        str     s24, [x22], #4
        add     x19, x19, x25                   // next row
        sub     x20, x20, #1
        cbnz    x20, matmul_q8_0_range.row_lp

matmul_q8_0_range.exit:
        ldp     x24, x25, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #80
        ret
        .size   matmul_q8_0_range, . - matmul_q8_0_range

// ----------------------------------------------------------------------------
// void matmul_f32_range(const void *W, const float *x, float *out,
//                       uint64 K, uint64 r0, uint64 r1)
// FAST_Q8=0 equivalent: Q8_0 weights x FP32 activations.
// out[r] = sum_b ws[b] * (sum_i wq_i * x_f32_i)  — per-lane accumulate.
// Reg map: v16-v23 = 8 lane accumulators (64 f32 values), v24-v31 = x vectors,
// v0-v7 = widened weight temps.
// ----------------------------------------------------------------------------
        .type   matmul_f32_range, %function
matmul_f32_range:
        stp     x19, x30, [sp, #-80]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]

        subs    x21, x5, x4                     // rows_left (flags!)
        b.le    matmul_f32_range.exit
        lsl     x22, x4, #2
        add     x22, x2, x22                    // out ptr
        lsr     x23, x3, #5                     // nb

        adrp    x24, g_fp16_scales
        add     x24, x24, :lo12:g_fp16_scales
        ldr     w24, [x24]                      // is_fp16

        mov     x25, x3
        cbnz    x24, matmul_f32_range.stride16
        lsr     x25, x25, #3
        b       matmul_f32_range.stride_ok
matmul_f32_range.stride16:
        lsr     x25, x25, #4
matmul_f32_range.stride_ok:
        add     x25, x25, x3
        mul     x8, x4, x25
        add     x19, x0, x8                     // w ptr

        mov     x20, x21
matmul_f32_range.row_lp:
        mov     x8, x19                         // w_q ptr
        add     x9, x19, x3                     // ws ptr
        mov     x10, x1                         // x f32 ptr (reset per row)
        mov     x12, #0                         // b

        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0

        cbnz    w24, matmul_f32_range.blk_v2

matmul_f32_range.blk_v1:
        // NOTE: the per-block scale must multiply the BLOCK DOT, not the whole
        // accumulator (the x86 does acc += dot*ws per block). Folding ws into
        // the widened weights before the fmla achieves exactly that.
        ldr     s7, [x9], #4                    // ws[b] fp32
        // x[0..15] + w[0..31] via ldp
        ldp     q24, q25, [x10]
        ldp     q26, q27, [x10, #32]
        ldp     q0, q28, [x8], #32
        // widen w 0..15 -> 4x f32, scale by ws, fmla into acc (v16-v19)
        sxtl    v1.8h, v0.8b
        sxtl2   v2.8h, v0.16b
        sxtl    v3.4s, v1.4h
        sxtl2   v4.4s, v1.8h
        sxtl    v5.4s, v2.4h
        sxtl2   v6.4s, v2.8h
        scvtf   v3.4s, v3.4s
        scvtf   v4.4s, v4.4s
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        fmul    v3.4s, v3.4s, v7.s[0]
        fmul    v4.4s, v4.4s, v7.s[0]
        fmul    v5.4s, v5.4s, v7.s[0]
        fmul    v6.4s, v6.4s, v7.s[0]
        fmla    v16.4s, v3.4s, v24.4s
        fmla    v17.4s, v4.4s, v25.4s
        fmla    v18.4s, v5.4s, v26.4s
        fmla    v19.4s, v6.4s, v27.4s
        // elements 16..31
        mov     v0.16b, v28.16b
        ldp     q28, q29, [x10, #64]
        ldp     q30, q31, [x10, #96]
        add     x10, x10, #128
        sxtl    v1.8h, v0.8b
        sxtl2   v2.8h, v0.16b
        sxtl    v3.4s, v1.4h
        sxtl2   v4.4s, v1.8h
        sxtl    v5.4s, v2.4h
        sxtl2   v6.4s, v2.8h
        scvtf   v3.4s, v3.4s
        scvtf   v4.4s, v4.4s
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        fmul    v3.4s, v3.4s, v7.s[0]
        fmul    v4.4s, v4.4s, v7.s[0]
        fmul    v5.4s, v5.4s, v7.s[0]
        fmul    v6.4s, v6.4s, v7.s[0]
        fmla    v20.4s, v3.4s, v28.4s
        fmla    v21.4s, v4.4s, v29.4s
        fmla    v22.4s, v5.4s, v30.4s
        fmla    v23.4s, v6.4s, v31.4s
        add     x12, x12, #1
        cmp     x12, x23
        b.lo    matmul_f32_range.blk_v1
        b       matmul_f32_range.row_end

matmul_f32_range.blk_v2:
        ldr     h7, [x9], #2                    // ws[b] fp16
        fcvt    s7, h7
        ldp     q24, q25, [x10]
        ldp     q26, q27, [x10, #32]
        ldp     q0, q28, [x8], #32
        sxtl    v1.8h, v0.8b
        sxtl2   v2.8h, v0.16b
        sxtl    v3.4s, v1.4h
        sxtl2   v4.4s, v1.8h
        sxtl    v5.4s, v2.4h
        sxtl2   v6.4s, v2.8h
        scvtf   v3.4s, v3.4s
        scvtf   v4.4s, v4.4s
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        fmul    v3.4s, v3.4s, v7.s[0]
        fmul    v4.4s, v4.4s, v7.s[0]
        fmul    v5.4s, v5.4s, v7.s[0]
        fmul    v6.4s, v6.4s, v7.s[0]
        fmla    v16.4s, v3.4s, v24.4s
        fmla    v17.4s, v4.4s, v25.4s
        fmla    v18.4s, v5.4s, v26.4s
        fmla    v19.4s, v6.4s, v27.4s
        mov     v0.16b, v28.16b
        ldp     q28, q29, [x10, #64]
        ldp     q30, q31, [x10, #96]
        add     x10, x10, #128
        sxtl    v1.8h, v0.8b
        sxtl2   v2.8h, v0.16b
        sxtl    v3.4s, v1.4h
        sxtl2   v4.4s, v1.8h
        sxtl    v5.4s, v2.4h
        sxtl2   v6.4s, v2.8h
        scvtf   v3.4s, v3.4s
        scvtf   v4.4s, v4.4s
        scvtf   v5.4s, v5.4s
        scvtf   v6.4s, v6.4s
        fmul    v3.4s, v3.4s, v7.s[0]
        fmul    v4.4s, v4.4s, v7.s[0]
        fmul    v5.4s, v5.4s, v7.s[0]
        fmul    v6.4s, v6.4s, v7.s[0]
        fmla    v20.4s, v3.4s, v28.4s
        fmla    v21.4s, v4.4s, v29.4s
        fmla    v22.4s, v5.4s, v30.4s
        fmla    v23.4s, v6.4s, v31.4s
        add     x12, x12, #1
        cmp     x12, x23
        b.lo    matmul_f32_range.blk_v2

matmul_f32_range.row_end:
        // Match x86 4xYMM reduction tree: YMM0=(v16,v17), YMM1=(v18,v19),
        // YMM2=(v20,v21), YMM3=(v22,v23)
        fadd    v16.4s, v16.4s, v20.4s
        fadd    v17.4s, v17.4s, v21.4s
        fadd    v18.4s, v18.4s, v22.4s
        fadd    v19.4s, v19.4s, v23.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v17.4s, v17.4s, v19.4s
        fadd    v16.4s, v16.4s, v17.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        str     s16, [x22], #4
        add     x19, x19, x25
        sub     x20, x20, #1
        cbnz    x20, matmul_f32_range.row_lp

matmul_f32_range.exit:
        ldp     x24, x25, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #80
        ret
        .size   matmul_f32_range, . - matmul_f32_range

// ----------------------------------------------------------------------------
// float dot_f32(const float *a, const float *b, uint64 n) -> s0
// x0=a, x1=b, x2=n (mult of 32). Frameless: 8x4 = 32-lane accumulators
// (v0-v7), loads in v16-v31, matching x86 4xYMM reduction tree. Zero v8-v15.
// ----------------------------------------------------------------------------
        .type   dot_f32, %function
dot_f32:
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        lsl     x4, x2, #2
        mov     x5, #0
dot_f32.lp:
        cmp     x5, x4
        b.hs    dot_f32.red
        add     x6, x0, x5
        add     x7, x1, x5
        ldp     q16, q17, [x6]
        ldp     q18, q19, [x6, #32]
        ldp     q20, q21, [x6, #64]
        ldp     q22, q23, [x6, #96]
        ldp     q24, q25, [x7]
        ldp     q26, q27, [x7, #32]
        ldp     q28, q29, [x7, #64]
        ldp     q30, q31, [x7, #96]
        fmla    v0.4s, v16.4s, v24.4s
        fmla    v1.4s, v17.4s, v25.4s
        fmla    v2.4s, v18.4s, v26.4s
        fmla    v3.4s, v19.4s, v27.4s
        fmla    v4.4s, v20.4s, v28.4s
        fmla    v5.4s, v21.4s, v29.4s
        fmla    v6.4s, v22.4s, v30.4s
        fmla    v7.4s, v23.4s, v31.4s
        add     x5, x5, #128
        b       dot_f32.lp
dot_f32.red:
        // Match x86 4xYMM tree: YMM0=(v0,v1), YMM1=(v2,v3),
        // YMM2=(v4,v5), YMM3=(v6,v7)
        fadd    v0.4s, v0.4s, v4.4s
        fadd    v1.4s, v1.4s, v5.4s
        fadd    v2.4s, v2.4s, v6.4s
        fadd    v3.4s, v3.4s, v7.4s
        fadd    v0.4s, v0.4s, v2.4s
        fadd    v1.4s, v1.4s, v3.4s
        fadd    v0.4s, v0.4s, v1.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        ret
        .size   dot_f32, . - dot_f32

// ----------------------------------------------------------------------------
// void saxpy_f32(float *dst, const float *src, uint64 n, float alpha)
// x0=dst, x1=src, x2=n (mult of 32), s0=alpha. dst[i] += alpha * src[i]
// ----------------------------------------------------------------------------
        .type   saxpy_f32, %function
saxpy_f32:
        lsl     x4, x2, #2
        mov     x5, #0
saxpy_f32.lp:
        cmp     x5, x4
        b.hs    saxpy_f32.done
        add     x6, x0, x5
        add     x7, x1, x5
        ldp     q1, q2, [x6]
        ldp     q3, q4, [x6, #32]
        ldp     q16, q17, [x7]
        ldp     q18, q19, [x7, #32]
        fmla    v1.4s, v16.4s, v0.s[0]
        fmla    v2.4s, v17.4s, v0.s[0]
        fmla    v3.4s, v18.4s, v0.s[0]
        fmla    v4.4s, v19.4s, v0.s[0]
        stp     q1, q2, [x6]
        stp     q3, q4, [x6, #32]
        add     x5, x5, #64
        b       saxpy_f32.lp
saxpy_f32.done:
        ret
        .size   saxpy_f32, . - saxpy_f32

// ----------------------------------------------------------------------------
// matmul_q8_0_range_fast — SAME ABI as matmul_q8_0_range, llama-style scheme:
// per block, the int32 dot (4 lanes) is converted and scaled straight into a
// 4-LANE f32 accumulator (fmla); ONE horizontal reduce per row at the end.
// Removes the per-block faddp x2 + scalar fadd (the measured compute cost).
// NOT bit-exact with the x86 engine (summation tree differs). Opt-in via
// matmul_set_fast(1). Reg map: acc v0,v1 | dot v2,v3 | w loads v4-v7 |
// x loads v24-v27 | scales s16-s19 (v16,v18 indexed) | row acc extract s20 |
// ptrs x0-x13. All SIMD regs caller-saved (zero d8-d15).
// ----------------------------------------------------------------------------
        .type   matmul_q8_0_range_fast, %function
matmul_q8_0_range_fast:
        stp     x19, x30, [sp, #-80]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]

        subs    x21, x5, x4
        b.le    matmul_q8_0_range_fast.exit
        lsl     x22, x4, #2
        add     x22, x2, x22                    // out ptr
        lsr     x23, x3, #5                     // nb

        adrp    x24, g_fp16_scales
        add     x24, x24, :lo12:g_fp16_scales
        ldr     w24, [x24]                      // is_fp16

        mov     x25, x3
        cbnz    x24, matmul_q8_0_range_fast.stride16
        lsr     x25, x25, #3
        b       matmul_q8_0_range_fast.stride_ok
matmul_q8_0_range_fast.stride16:
        lsr     x25, x25, #4
matmul_q8_0_range_fast.stride_ok:
        add     x25, x25, x3
        mul     x8, x4, x25
        add     x19, x0, x8                     // w ptr row0

        mov     x20, x21
matmul_q8_0_range_fast.row_lp:
        mov     x8, x19                         // w
        add     x9, x19, x3                     // ws
        adrp    x10, q8_xq
        add     x10, x10, :lo12:q8_xq
        adrp    x11, q8_xs
        add     x11, x11, :lo12:q8_xs
        movi    v0.4s, #0                       // 4-lane acc A
        movi    v1.4s, #0                       // 4-lane acc B
        mov     x12, x23
        lsr     x13, x23, #1                    // pairs

        cbnz    w24, matmul_q8_0_range_fast.v2_entry

        // ---- v1 (fp32 scales) ----
        cbz     x13, matmul_q8_0_range_fast.tail_v1
matmul_q8_0_range_fast.lp_v1:
        ldp     q4, q5, [x8]
        ldp     q6, q7, [x8, #32]
        add     x8, x8, #64
        ldp     q24, q25, [x10]
        ldp     q26, q27, [x10, #32]
        add     x10, x10, #64
        movi    v2.4s, #0
        movi    v3.4s, #0
        sdot    v2.4s, v4.16b, v24.16b
        sdot    v2.4s, v5.16b, v25.16b
        sdot    v3.4s, v6.16b, v26.16b
        sdot    v3.4s, v7.16b, v27.16b
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        ldp     s16, s18, [x9], #8
        ldp     s17, s19, [x11], #8
        fmul    s16, s16, s17
        fmul    s18, s18, s19
        fmla    v0.4s, v2.4s, v16.s[0]
        fmla    v1.4s, v3.4s, v18.s[0]
        subs    x13, x13, #1
        b.ne    matmul_q8_0_range_fast.lp_v1
        tbz     x12, #0, matmul_q8_0_range_fast.row_end
matmul_q8_0_range_fast.tail_v1:
        ldp     q4, q5, [x8], #32
        ldp     q24, q25, [x10], #32
        movi    v2.4s, #0
        sdot    v2.4s, v4.16b, v24.16b
        sdot    v2.4s, v5.16b, v25.16b
        scvtf   v2.4s, v2.4s
        ldr     s16, [x9], #4
        ldr     s17, [x11], #4
        fmul    s16, s16, s17
        fmla    v0.4s, v2.4s, v16.s[0]
        b       matmul_q8_0_range_fast.row_end

        // ---- v2 (fp16 scales) — the engine's model format ----
matmul_q8_0_range_fast.v2_entry:
        cbz     x13, matmul_q8_0_range_fast.tail_v2
matmul_q8_0_range_fast.lp_v2:
        ldp     q4, q5, [x8]
        ldp     q6, q7, [x8, #32]
        add     x8, x8, #64
        ldp     q24, q25, [x10]
        ldp     q26, q27, [x10, #32]
        add     x10, x10, #64
        movi    v2.4s, #0
        movi    v3.4s, #0
        sdot    v2.4s, v4.16b, v24.16b
        sdot    v2.4s, v5.16b, v25.16b
        sdot    v3.4s, v6.16b, v26.16b
        sdot    v3.4s, v7.16b, v27.16b
        scvtf   v2.4s, v2.4s
        scvtf   v3.4s, v3.4s
        ldr     h16, [x9], #2
        fcvt    s16, h16
        ldr     h18, [x9], #2
        fcvt    s18, h18
        ldp     s17, s19, [x11], #8
        fmul    s16, s16, s17
        fmul    s18, s18, s19
        fmla    v0.4s, v2.4s, v16.s[0]
        fmla    v1.4s, v3.4s, v18.s[0]
        subs    x13, x13, #1
        b.ne    matmul_q8_0_range_fast.lp_v2
        tbz     x12, #0, matmul_q8_0_range_fast.row_end
matmul_q8_0_range_fast.tail_v2:
        ldp     q4, q5, [x8], #32
        ldp     q24, q25, [x10], #32
        movi    v2.4s, #0
        sdot    v2.4s, v4.16b, v24.16b
        sdot    v2.4s, v5.16b, v25.16b
        scvtf   v2.4s, v2.4s
        ldr     h16, [x9], #2
        fcvt    s16, h16
        ldr     s17, [x11], #4
        fmul    s16, s16, s17
        fmla    v0.4s, v2.4s, v16.s[0]

matmul_q8_0_range_fast.row_end:
        // one horizontal reduce per row: (v0+v1) lanes -> (l0+l1)+(l2+l3)
        fadd    v0.4s, v0.4s, v1.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   v0.4s, v0.4s, v0.4s
        mov     s20, v0.s[0]
        str     s20, [x22], #4
        add     x19, x19, x25
        sub     x20, x20, #1
        cbnz    x20, matmul_q8_0_range_fast.row_lp
matmul_q8_0_range_fast.exit:
        ldp     x24, x25, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #80
        ret
        .size   matmul_q8_0_range_fast, . - matmul_q8_0_range_fast


        .bss
        .balign 64
        .global g_fp16_scales
        .global g_fast
g_fp16_scales:  .space 4
g_fast:         .space 4
        .balign 64
        .global q8_xq
q8_xq:          .space 16384                    // Q8_MAX_K
        .balign 64
        .global q8_xs
q8_xs:          .space 2048                     // (Q8_MAX_K / 32) * 4

// ----------------------------------------------------------------------------
        .section .rodata
        .balign 16
q8_tbl:
q8_abs_mask:    .word 0x7FFFFFFF                //  +0: abs mask
q8_f127:        .word 0x42FE0000                //  +4: 127.0f
q8_inv_127:     .word 0x3C010204                //  +8: 1.0f / 127.0f
q8_min_i8b:     .word 0xFFFFFF81                // +12: -127 as s8 (per byte)

        .section .note.GNU-stack,"",@progbits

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

        // Phase 4A: interleaved q8il repacking, batch quantizer & A5 dotprod kernels
        .extern matmul_q8il_i8mm
        .extern matmul_q8b_i8mm
        .global matmul_set_i8mm
        .global matmul_get_i8mm
        .global repack_q8_0_to_q8il
        .global quantize_x_q8b
        .global matmul_q8il_range
        .global matmul_q8il_dotprod
        .global matmul_q8b_range
        .global matmul_q8b_dotprod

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

// ============================================================================
// Phase 4A: Interleaved q8il Weight Repacking, Batch Quantizer (q8b),
//           A5 Vertical-Accumulator DotProd Kernels & i8mm Dispatch
//
// Unified 4-row x 32-element q8il block layout (shared verbatim by dotprod
// decode, i8mm decode, dotprod 4x4 prefill, and i8mm 4x4 prefill):
//   +0..31:   [w0[0..7],   w1[0..7],   w2[0..7],   w3[0..7]]
//   +32..63:  [w0[8..15],  w1[8..15],  w2[8..15],  w3[8..15]]
//   +64..95:  [w0[16..23], w1[16..23], w2[16..23], w3[16..23]]
//   +96..127: [w0[24..31], w1[24..31], w2[24..31], w3[24..31]]
//   +128..:   4 inline scales [ws0, ws1, ws2, ws3]:
//               v2 (fp16): 8B  (total Q8IL_BLK_V2 = 136B)
//               v1 (fp32): 16B (total Q8IL_BLK_V1 = 144B)
//
// All Phase 4A functions are frameless (zero x19-x28, zero x18, zero v8-v15).
// ============================================================================

// ----------------------------------------------------------------------------
// void matmul_set_i8mm(uint64 on)   x0
// ----------------------------------------------------------------------------
        .type   matmul_set_i8mm, %function
matmul_set_i8mm:
        adrp    x8, g_use_i8mm
        add     x8, x8, :lo12:g_use_i8mm
        cmp     x0, #0
        cset    w9, ne
        str     w9, [x8]
        ret
        .size   matmul_set_i8mm, . - matmul_set_i8mm

// ----------------------------------------------------------------------------
// uint64 matmul_get_i8mm(void) -> x0
// ----------------------------------------------------------------------------
        .type   matmul_get_i8mm, %function
matmul_get_i8mm:
        adrp    x8, g_use_i8mm
        add     x8, x8, :lo12:g_use_i8mm
        ldr     w0, [x8]
        ret
        .size   matmul_get_i8mm, . - matmul_get_i8mm

// ----------------------------------------------------------------------------
// void repack_q8_0_to_q8il(const void *src_raw, void *dst_il,
//                          uint64 M, uint64 K, uint64 is_fp16)
// x0=src_raw, x1=dst_il, x2=M, x3=K (mult of 32), x4=is_fp16 (0=v1, nz=v2).
// Repacks rows in 4-row panels into unified 8-byte paired q8il layout; rows
// >= M in a partial final panel are zero-padded (zero weights & zero scales)
// without dereferencing past row M-1.
// Reg map: x0=row_base, x1=dst_il, x2=rem, x3=K, x4=is_fp16, x5=nb,
// x6=row_stride, x7=4*row_stride, x8-x11=w0..w3, x12-x15=s0..s3, x16=b_left,
// v0-v7=raw weights, v16-v23=interleaved weights, v24=packed scales.
// Frameless (zero x19-x28, zero x18, zero v8-v15).
// ----------------------------------------------------------------------------
        .type   repack_q8_0_to_q8il, %function
repack_q8_0_to_q8il:
        cbz     x2, repack_q8_0_to_q8il.done
        lsr     x5, x3, #5                      // nb = K / 32
        cbz     x5, repack_q8_0_to_q8il.done

        cbnz    x4, repack_q8_0_to_q8il.stride_f16
        add     x6, x3, x3, lsr #3              // v1: row_stride = K + (K >> 3)
        b       repack_q8_0_to_q8il.stride_ok
repack_q8_0_to_q8il.stride_f16:
        add     x6, x3, x3, lsr #4              // v2: row_stride = K + (K >> 4)
repack_q8_0_to_q8il.stride_ok:
        lsl     x7, x6, #2                      // 4 * row_stride

repack_q8_0_to_q8il.panel_lp:
        cmp     x2, #4
        b.lo    repack_q8_0_to_q8il.tail_check

        mov     x8, x0                          // w0
        add     x9, x8, x6                      // w1
        add     x10, x9, x6                     // w2
        add     x11, x10, x6                    // w3
        add     x12, x8, x3                     // s0
        add     x13, x9, x3                     // s1
        add     x14, x10, x3                    // s2
        add     x15, x11, x3                    // s3
        mov     x16, x5                         // b_left = nb
        cbnz    x4, repack_q8_0_to_q8il.blk_v2

repack_q8_0_to_q8il.blk_v1:
        ldp     q0, q1, [x8], #32
        ldp     q2, q3, [x9], #32
        ldp     q4, q5, [x10], #32
        ldp     q6, q7, [x11], #32
        zip1    v16.2d, v0.2d, v2.2d            // w0[0..7],   w1[0..7]
        zip1    v17.2d, v4.2d, v6.2d            // w2[0..7],   w3[0..7]
        zip2    v18.2d, v0.2d, v2.2d            // w0[8..15],  w1[8..15]
        zip2    v19.2d, v4.2d, v6.2d            // w2[8..15],  w3[8..15]
        zip1    v20.2d, v1.2d, v3.2d            // w0[16..23], w1[16..23]
        zip1    v21.2d, v5.2d, v7.2d            // w2[16..23], w3[16..23]
        zip2    v22.2d, v1.2d, v3.2d            // w0[24..31], w1[24..31]
        zip2    v23.2d, v5.2d, v7.2d            // w2[24..31], w3[24..31]
        stp     q16, q17, [x1, #0]
        stp     q18, q19, [x1, #32]
        stp     q20, q21, [x1, #64]
        stp     q22, q23, [x1, #96]
        ld1     {v24.s}[0], [x12], #4
        ld1     {v24.s}[1], [x13], #4
        ld1     {v24.s}[2], [x14], #4
        ld1     {v24.s}[3], [x15], #4
        str     q24, [x1, #128]
        add     x1, x1, #Q8IL_BLK_V1
        subs    x16, x16, #1
        b.ne    repack_q8_0_to_q8il.blk_v1
        b       repack_q8_0_to_q8il.panel_next

repack_q8_0_to_q8il.blk_v2:
        ldp     q0, q1, [x8], #32
        ldp     q2, q3, [x9], #32
        ldp     q4, q5, [x10], #32
        ldp     q6, q7, [x11], #32
        zip1    v16.2d, v0.2d, v2.2d
        zip1    v17.2d, v4.2d, v6.2d
        zip2    v18.2d, v0.2d, v2.2d
        zip2    v19.2d, v4.2d, v6.2d
        zip1    v20.2d, v1.2d, v3.2d
        zip1    v21.2d, v5.2d, v7.2d
        zip2    v22.2d, v1.2d, v3.2d
        zip2    v23.2d, v5.2d, v7.2d
        stp     q16, q17, [x1, #0]
        stp     q18, q19, [x1, #32]
        stp     q20, q21, [x1, #64]
        stp     q22, q23, [x1, #96]
        ld1     {v24.h}[0], [x12], #2
        ld1     {v24.h}[1], [x13], #2
        ld1     {v24.h}[2], [x14], #2
        ld1     {v24.h}[3], [x15], #2
        str     d24, [x1, #128]
        add     x1, x1, #Q8IL_BLK_V2
        subs    x16, x16, #1
        b.ne    repack_q8_0_to_q8il.blk_v2

repack_q8_0_to_q8il.panel_next:
        add     x0, x0, x7                      // row_base += 4 * row_stride
        sub     x2, x2, #4
        b       repack_q8_0_to_q8il.panel_lp

        // Partial last panel: x2 in {1, 2, 3}. Never dereference rows >= M.
repack_q8_0_to_q8il.tail_check:
        cbz     x2, repack_q8_0_to_q8il.done
        mov     x8, x0                          // w0 (valid: rem >= 1)
        add     x9, x8, x6                      // w1 (deref only if rem >= 2)
        add     x10, x9, x6                     // w2 (deref only if rem >= 3)
        add     x12, x8, x3                     // s0
        add     x13, x9, x3                     // s1
        add     x14, x10, x3                    // s2
        mov     x16, x5                         // b_left = nb

repack_q8_0_to_q8il.tail_blk:
        ldp     q0, q1, [x8], #32
        movi    v2.16b, #0
        movi    v3.16b, #0
        movi    v4.16b, #0
        movi    v5.16b, #0
        movi    v6.16b, #0
        movi    v7.16b, #0
        movi    v24.16b, #0
        cmp     x2, #2
        b.lo    repack_q8_0_to_q8il.tail_w_ok
        ldp     q2, q3, [x9], #32
        cmp     x2, #3
        b.lo    repack_q8_0_to_q8il.tail_w_ok
        ldp     q4, q5, [x10], #32
repack_q8_0_to_q8il.tail_w_ok:
        zip1    v16.2d, v0.2d, v2.2d
        zip1    v17.2d, v4.2d, v6.2d
        zip2    v18.2d, v0.2d, v2.2d
        zip2    v19.2d, v4.2d, v6.2d
        zip1    v20.2d, v1.2d, v3.2d
        zip1    v21.2d, v5.2d, v7.2d
        zip2    v22.2d, v1.2d, v3.2d
        zip2    v23.2d, v5.2d, v7.2d
        stp     q16, q17, [x1, #0]
        stp     q18, q19, [x1, #32]
        stp     q20, q21, [x1, #64]
        stp     q22, q23, [x1, #96]
        cbnz    x4, repack_q8_0_to_q8il.tail_s_f16
        ld1     {v24.s}[0], [x12], #4
        cmp     x2, #2
        b.lo    repack_q8_0_to_q8il.tail_s_f32_st
        ld1     {v24.s}[1], [x13], #4
        cmp     x2, #3
        b.lo    repack_q8_0_to_q8il.tail_s_f32_st
        ld1     {v24.s}[2], [x14], #4
repack_q8_0_to_q8il.tail_s_f32_st:
        str     q24, [x1, #128]
        add     x1, x1, #Q8IL_BLK_V1
        b       repack_q8_0_to_q8il.tail_next
repack_q8_0_to_q8il.tail_s_f16:
        ld1     {v24.h}[0], [x12], #2
        cmp     x2, #2
        b.lo    repack_q8_0_to_q8il.tail_s_f16_st
        ld1     {v24.h}[1], [x13], #2
        cmp     x2, #3
        b.lo    repack_q8_0_to_q8il.tail_s_f16_st
        ld1     {v24.h}[2], [x14], #2
repack_q8_0_to_q8il.tail_s_f16_st:
        str     d24, [x1, #128]
        add     x1, x1, #Q8IL_BLK_V2
repack_q8_0_to_q8il.tail_next:
        subs    x16, x16, #1
        b.ne    repack_q8_0_to_q8il.tail_blk

repack_q8_0_to_q8il.done:
        ret
        .size   repack_q8_0_to_q8il, . - repack_q8_0_to_q8il

// ----------------------------------------------------------------------------
// void quantize_x_q8b(const float *X, uint64 B, uint64 K)
// x0=X [B, K] (f32 row-major), x1=B (1..4), x2=K (mult of 32).
// Quantizes up to 4 tokens with identical Q8_0 arithmetic to quantize_x_q8_0
// and packs them into q8b_xq (nb x 128B, 8-byte paired layout) and q8b_xs
// (nb x 16B). Unused token slots (t >= B) are zeroed.
// Reg map: x0=X+b*128, x1=B, x3=K*4, x8=q8_tbl, x9=nb, x10=q8b_xq,
// x11=q8b_xs, x12=b, x13=t, x14=src_t, x15=dst_t; v6=abs_mask, v7=-127,
// v24=127.0f, v25=1/127.0f, v26=0, v16-v23=x floats, v0-v5=temps.
// Frameless (zero x19-x28, zero x18, zero v8-v15).
// ----------------------------------------------------------------------------
        .type   quantize_x_q8b, %function
quantize_x_q8b:
        cbz     x1, quantize_x_q8b.done
        cmp     x1, #Q8B_MAX_BATCH
        b.ls    quantize_x_q8b.b_ok
        mov     x1, #Q8B_MAX_BATCH
quantize_x_q8b.b_ok:
        lsr     x9, x2, #5                      // nb = K / 32
        cbz     x9, quantize_x_q8b.done
        lsl     x3, x2, #2                      // row_bytes = K * 4

        adrp    x10, q8b_xq
        add     x10, x10, :lo12:q8b_xq
        adrp    x11, q8b_xs
        add     x11, x11, :lo12:q8b_xs

        adrp    x8, q8_tbl
        add     x8, x8, :lo12:q8_tbl
        ldp     s6, s24, [x8, #0]               // s6 = abs_mask, s24 = 127.0f
        ldp     s25, s7, [x8, #8]               // s25 = 1/127,   s7 = min_i8b
        dup     v6.4s, v6.s[0]
        dup     v7.16b, v7.b[0]
        movi    v26.16b, #0                     // zero vector for partial batch

        mov     x12, #0                         // b = 0..nb-1
quantize_x_q8b.blk_lp:
        cmp     x12, x9
        b.hs    quantize_x_q8b.done

        // Zero unused token slots whenever B < 4
        cmp     x1, #Q8B_MAX_BATCH
        b.eq    quantize_x_q8b.tok_init
        stp     q26, q26, [x10, #0]
        stp     q26, q26, [x10, #32]
        stp     q26, q26, [x10, #64]
        stp     q26, q26, [x10, #96]
        str     q26, [x11]

quantize_x_q8b.tok_init:
        mov     x13, #0                         // t = 0..B-1
        mov     x14, x0                         // src_t = X + b*128
quantize_x_q8b.tok_lp:
        ldp     q16, q17, [x14, #0]
        ldp     q18, q19, [x14, #32]
        ldp     q20, q21, [x14, #64]
        ldp     q22, q23, [x14, #96]

        // Exact same max-abs tree as quantize_x_q8_0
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
        fmaxv   s0, v0.4s

        // xs[b][t] = max_abs * (1/127)
        fmul    s1, s0, s25
        str     s1, [x11, x13, lsl #2]

        // inv = (max_abs > 0) ? 127/max_abs : 0  (ordered b.le handles NaN)
        fmov    s2, s0
        fcmp    s2, #0.0
        b.le    quantize_x_q8b.zinv
        fdiv    s0, s24, s2
        b       quantize_x_q8b.inv_ok
quantize_x_q8b.zinv:
        movi    v0.4s, #0
quantize_x_q8b.inv_ok:
        dup     v0.4s, v0.s[0]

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

        sqxtn   v0.4h, v16.4s
        sqxtn2  v0.8h, v17.4s
        sqxtn   v1.4h, v18.4s
        sqxtn2  v1.8h, v19.4s
        sqxtn   v2.4h, v20.4s
        sqxtn2  v2.8h, v21.4s
        sqxtn   v3.4h, v22.4s
        sqxtn2  v3.8h, v23.4s
        sqxtn   v4.8b, v0.8h
        sqxtn2  v4.16b, v1.8h                   // elements 0..15
        sqxtn   v5.8b, v2.8h
        sqxtn2  v5.16b, v3.8h                   // elements 16..31
        smax    v4.16b, v4.16b, v7.16b
        smax    v5.16b, v5.16b, v7.16b

        // Scatter 4x 8-byte subblocks to q8b_xq + b*128 + t*8 + {0,32,64,96}
        add     x15, x10, x13, lsl #3
        str     d4, [x15, #0]
        dup     d0, v4.d[1]
        str     d0, [x15, #32]
        str     d5, [x15, #64]
        dup     d1, v5.d[1]
        str     d1, [x15, #96]

        add     x14, x14, x3                    // next token row in X
        add     x13, x13, #1
        cmp     x13, x1
        b.lo    quantize_x_q8b.tok_lp

        add     x0, x0, #128                    // next 32-float block in X
        add     x10, x10, #128                  // next 128B block in q8b_xq
        add     x11, x11, #16                   // next 16B scale block in q8b_xs
        add     x12, x12, #1
        b       quantize_x_q8b.blk_lp

quantize_x_q8b.done:
        ret
        .size   quantize_x_q8b, . - quantize_x_q8b

// ----------------------------------------------------------------------------
// void matmul_q8il_range(const void *W_il, const float *x_unused, float *out,
//                        uint64 K, uint64 r0, uint64 r1)
// Dispatch to matmul_q8il_i8mm if g_use_i8mm != 0, else matmul_q8il_dotprod.
// ----------------------------------------------------------------------------
        .type   matmul_q8il_range, %function
matmul_q8il_range:
        adrp    x8, g_use_i8mm
        add     x8, x8, :lo12:g_use_i8mm
        ldr     w8, [x8]
        cbz     w8, matmul_q8il_dotprod
        b       matmul_q8il_i8mm                // tail-call: args untouched
        .size   matmul_q8il_range, . - matmul_q8il_range

// ----------------------------------------------------------------------------
// void matmul_q8il_dotprod(const void *W_il, const float *x_unused, float *out,
//                          uint64 K, uint64 r0, uint64 r1)
// x0=W_il, x1=x_unused (reads q8_xq/q8_xs), x2=out, x3=K, x4=r0, x5=r1.
// A5 vertical-accumulator SDOT kernel: processes 4 rows per panel in strict
// sequential block order b = 0..nb-1 (0-ULP identical to matmul_q8il_i8mm and
// matmul_q8b_dotprod/i8mm). Handles arbitrary r0/r1 alignment cleanly.
// Reg map: x0=w_ptr, x1=q8_xq_base, x2=out, x3=nb, x4=r0, x5=r1,
// x6=q8_xs_base, x7=is_fp16, x8-x10=temps, x11=panel_row, x12=xq, x13=xs,
// x14=b_left; v0-v1=xq, s2=xs, v3-v6=dup xq, v16=f32 acc, v20-v21=sdot accs,
// v22-v29=W loads & scales. Frameless (zero x19-x28, zero x18, zero v8-v15).
// ----------------------------------------------------------------------------
        .type   matmul_q8il_dotprod, %function
matmul_q8il_dotprod:
        cmp     x4, x5
        b.hs    matmul_q8il_dotprod.exit

        lsr     x3, x3, #5                      // x3 = nb = K / 32
        adrp    x8, g_fp16_scales
        add     x8, x8, :lo12:g_fp16_scales
        ldr     w7, [x8]                        // x7 = is_fp16

        mov     x8, #Q8IL_BLK_V1                // 144
        mov     x9, #Q8IL_BLK_V2                // 136
        cmp     w7, #0
        csel    x8, x9, x8, ne                  // blk_bytes
        mul     x9, x3, x8                      // panel_stride = nb * blk_bytes

        lsr     x10, x4, #2                     // g = r0 >> 2
        madd    x0, x10, x9, x0                 // w_ptr = W_il + g * panel_stride
        lsl     x11, x10, #2                    // panel_row = g << 2

        adrp    x1, q8_xq
        add     x1, x1, :lo12:q8_xq
        adrp    x6, q8_xs
        add     x6, x6, :lo12:q8_xs

matmul_q8il_dotprod.panel_lp:
        movi    v16.4s, #0                      // vertical acc [r0, r1, r2, r3]
        cbz     x3, matmul_q8il_dotprod.store
        mov     x12, x1                         // xq
        mov     x13, x6                         // xs
        mov     x14, x3                         // b_left = nb
        cbnz    w7, matmul_q8il_dotprod.blk_v2

matmul_q8il_dotprod.blk_v1:
        ldp     q0, q1, [x12], #32
        ldr     s2, [x13], #4
        dup     v3.2d, v0.d[0]
        dup     v4.2d, v0.d[1]
        dup     v5.2d, v1.d[0]
        dup     v6.2d, v1.d[1]
        movi    v20.4s, #0
        movi    v21.4s, #0
        ldp     q22, q23, [x0, #0]
        sdot    v20.4s, v22.16b, v3.16b
        sdot    v21.4s, v23.16b, v3.16b
        ldp     q24, q25, [x0, #32]
        sdot    v20.4s, v24.16b, v4.16b
        sdot    v21.4s, v25.16b, v4.16b
        ldp     q26, q27, [x0, #64]
        sdot    v20.4s, v26.16b, v5.16b
        sdot    v21.4s, v27.16b, v5.16b
        ldp     q28, q29, [x0, #96]
        ldr     q22, [x0, #128]                 // 4x fp32 scales
        add     x0, x0, #Q8IL_BLK_V1
        sdot    v20.4s, v28.16b, v6.16b
        sdot    v21.4s, v29.16b, v6.16b
        addp    v20.4s, v20.4s, v21.4s          // [dot32(r0..r3)]
        scvtf   v20.4s, v20.4s
        fmul    v22.4s, v22.4s, v2.s[0]
        fmla    v16.4s, v20.4s, v22.4s
        subs    x14, x14, #1
        b.ne    matmul_q8il_dotprod.blk_v1
        b       matmul_q8il_dotprod.store

matmul_q8il_dotprod.blk_v2:
        ldp     q0, q1, [x12], #32
        ldr     s2, [x13], #4
        dup     v3.2d, v0.d[0]
        dup     v4.2d, v0.d[1]
        dup     v5.2d, v1.d[0]
        dup     v6.2d, v1.d[1]
        movi    v20.4s, #0
        movi    v21.4s, #0
        ldp     q22, q23, [x0, #0]
        sdot    v20.4s, v22.16b, v3.16b
        sdot    v21.4s, v23.16b, v3.16b
        ldp     q24, q25, [x0, #32]
        sdot    v20.4s, v24.16b, v4.16b
        sdot    v21.4s, v25.16b, v4.16b
        ldp     q26, q27, [x0, #64]
        sdot    v20.4s, v26.16b, v5.16b
        sdot    v21.4s, v27.16b, v5.16b
        ldp     q28, q29, [x0, #96]
        ldr     d22, [x0, #128]                 // 4x fp16 scales
        add     x0, x0, #Q8IL_BLK_V2
        sdot    v20.4s, v28.16b, v6.16b
        sdot    v21.4s, v29.16b, v6.16b
        addp    v20.4s, v20.4s, v21.4s          // [dot32(r0..r3)]
        fcvtl   v22.4s, v22.4h
        scvtf   v20.4s, v20.4s
        fmul    v22.4s, v22.4s, v2.s[0]
        fmla    v16.4s, v20.4s, v22.4s
        subs    x14, x14, #1
        b.ne    matmul_q8il_dotprod.blk_v2

matmul_q8il_dotprod.store:
        cmp     x11, x4                         // panel_row >= r0?
        b.lo    matmul_q8il_dotprod.store_partial
        add     x8, x11, #4
        cmp     x8, x5                          // panel_row + 4 <= r1?
        b.hi    matmul_q8il_dotprod.store_partial
        add     x9, x2, x11, lsl #2
        str     q16, [x9]
        b       matmul_q8il_dotprod.next_panel

matmul_q8il_dotprod.store_partial:
        sub     sp, sp, #16
        str     q16, [sp]
        mov     x8, #0                          // j = 0..3
matmul_q8il_dotprod.sp_lp:
        add     x9, x11, x8                     // row = panel_row + j
        cmp     x9, x4
        b.lo    matmul_q8il_dotprod.sp_skip
        cmp     x9, x5
        b.hs    matmul_q8il_dotprod.sp_skip
        ldr     w10, [sp, x8, lsl #2]
        str     w10, [x2, x9, lsl #2]
matmul_q8il_dotprod.sp_skip:
        add     x8, x8, #1
        cmp     x8, #4
        b.lo    matmul_q8il_dotprod.sp_lp
        add     sp, sp, #16

matmul_q8il_dotprod.next_panel:
        add     x11, x11, #4
        cmp     x11, x5
        b.lo    matmul_q8il_dotprod.panel_lp

matmul_q8il_dotprod.exit:
        ret
        .size   matmul_q8il_dotprod, . - matmul_q8il_dotprod

// ----------------------------------------------------------------------------
// Helper macro for one 8-element subblock k in matmul_q8b_dotprod:
// loads W_01_k, W_23_k (32B) and X_01_k, X_23_k (32B), broadcasts each of
// 4 tokens, and accumulates 8x SDOT into v20-v27. Zero v8-v15.
// ----------------------------------------------------------------------------
        .macro q8b_sdot_sub off
        ldp     q0, q1, [x0, #\off]
        ldp     q2, q3, [x12, #\off]
        dup     v4.2d, v2.d[0]
        dup     v5.2d, v2.d[1]
        dup     v6.2d, v3.d[0]
        dup     v7.2d, v3.d[1]
        sdot    v20.4s, v0.16b, v4.16b
        sdot    v21.4s, v1.16b, v4.16b
        sdot    v22.4s, v0.16b, v5.16b
        sdot    v23.4s, v1.16b, v5.16b
        sdot    v24.4s, v0.16b, v6.16b
        sdot    v25.4s, v1.16b, v6.16b
        sdot    v26.4s, v0.16b, v7.16b
        sdot    v27.4s, v1.16b, v7.16b
        .endm

// ----------------------------------------------------------------------------
// void matmul_q8b_range(const void *W_il, uint64 B_M_packed, float *out,
//                       uint64 K, uint64 r0, uint64 r1)
// Dispatch to matmul_q8b_i8mm if g_use_i8mm != 0, else matmul_q8b_dotprod.
// ----------------------------------------------------------------------------
        .type   matmul_q8b_range, %function
matmul_q8b_range:
        adrp    x8, g_use_i8mm
        add     x8, x8, :lo12:g_use_i8mm
        ldr     w8, [x8]
        cbz     w8, matmul_q8b_dotprod
        b       matmul_q8b_i8mm                 // tail-call: args untouched
        .size   matmul_q8b_range, . - matmul_q8b_range

// ----------------------------------------------------------------------------
// void matmul_q8b_dotprod(const void *W_il, uint64 B_M_packed, float *out,
//                         uint64 K, uint64 r0, uint64 r1)
// x0=W_il, x1=(B<<32)|M, x2=out [B, M], x3=K, x4=r0, x5=r1.
// 4x4 tiled prefill SDOT kernel reading q8b_xq/q8b_xs and W_il in exact A5
// sequential block order b = 0..nb-1. Produces 0-ULP bit-identical output to
// matmul_q8il_dotprod and matmul_q8b_i8mm.
// Reg map: x0=w_ptr, x1=q8b_xq_base, x2=out, x3=nb, x4=r0, x5=r1,
// x6=q8b_xs_base, x7=is_fp16, x8-x10,x17=temps, x11=panel_row, x12=xq,
// x13=xs, x14=b_left, x15=B, x16=out_stride (M*4).
// SIMD: v0-v1=W, v2-v3=X, v4-v7=dup X, v16-v19=4 FP accs (t=0..3),
// v20-v27=8 sdot accs, v28=ws, v29=xs, v30-v31=ws*xs[t].
// Frameless (zero x19-x28, zero x18, zero v8-v15).
// ----------------------------------------------------------------------------
        .type   matmul_q8b_dotprod, %function
matmul_q8b_dotprod:
        cmp     x4, x5
        b.hs    matmul_q8b_dotprod.exit

        lsr     x15, x1, #32                    // x15 = B
        cbz     x15, matmul_q8b_dotprod.exit
        cmp     x15, #Q8B_MAX_BATCH
        b.ls    matmul_q8b_dotprod.b_ok
        mov     x15, #Q8B_MAX_BATCH
matmul_q8b_dotprod.b_ok:
        ubfiz   x16, x1, #2, #32                // x16 = out_stride = (M & 0xFFFFFFFF) * 4

        lsr     x3, x3, #5                      // x3 = nb = K / 32
        adrp    x8, g_fp16_scales
        add     x8, x8, :lo12:g_fp16_scales
        ldr     w7, [x8]                        // x7 = is_fp16

        mov     x8, #Q8IL_BLK_V1                // 144
        mov     x9, #Q8IL_BLK_V2                // 136
        cmp     w7, #0
        csel    x8, x9, x8, ne                  // blk_bytes
        mul     x9, x3, x8                      // panel_stride = nb * blk_bytes

        lsr     x10, x4, #2                     // g = r0 >> 2
        madd    x0, x10, x9, x0                 // w_ptr = W_il + g * panel_stride
        lsl     x11, x10, #2                    // panel_row = g << 2

        adrp    x1, q8b_xq
        add     x1, x1, :lo12:q8b_xq
        adrp    x6, q8b_xs
        add     x6, x6, :lo12:q8b_xs

matmul_q8b_dotprod.panel_lp:
        movi    v16.4s, #0                      // acc t=0 [r0..r3]
        movi    v17.4s, #0                      // acc t=1 [r0..r3]
        movi    v18.4s, #0                      // acc t=2 [r0..r3]
        movi    v19.4s, #0                      // acc t=3 [r0..r3]
        cbz     x3, matmul_q8b_dotprod.store
        mov     x12, x1                         // xq
        mov     x13, x6                         // xs
        mov     x14, x3                         // b_left = nb
        cbnz    w7, matmul_q8b_dotprod.blk_v2

matmul_q8b_dotprod.blk_v1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        q8b_sdot_sub 0
        q8b_sdot_sub 32
        q8b_sdot_sub 64
        q8b_sdot_sub 96
        add     x12, x12, #128
        ldr     q29, [x13], #16                 // xs[0..3]
        ldr     q28, [x0, #128]                 // 4x fp32 ws[0..3]
        add     x0, x0, #Q8IL_BLK_V1
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v24.4s, v24.4s, v25.4s
        addp    v26.4s, v26.4s, v27.4s
        scvtf   v20.4s, v20.4s
        scvtf   v22.4s, v22.4s
        scvtf   v24.4s, v24.4s
        scvtf   v26.4s, v26.4s
        fmul    v30.4s, v28.4s, v29.s[0]
        fmul    v31.4s, v28.4s, v29.s[1]
        fmla    v16.4s, v20.4s, v30.4s
        fmla    v17.4s, v22.4s, v31.4s
        fmul    v30.4s, v28.4s, v29.s[2]
        fmul    v31.4s, v28.4s, v29.s[3]
        fmla    v18.4s, v24.4s, v30.4s
        fmla    v19.4s, v26.4s, v31.4s
        subs    x14, x14, #1
        b.ne    matmul_q8b_dotprod.blk_v1
        b       matmul_q8b_dotprod.store

matmul_q8b_dotprod.blk_v2:
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        q8b_sdot_sub 0
        q8b_sdot_sub 32
        q8b_sdot_sub 64
        q8b_sdot_sub 96
        add     x12, x12, #128
        ldr     q29, [x13], #16                 // xs[0..3]
        ldr     d28, [x0, #128]                 // 4x fp16 ws[0..3]
        add     x0, x0, #Q8IL_BLK_V2
        addp    v20.4s, v20.4s, v21.4s
        addp    v22.4s, v22.4s, v23.4s
        addp    v24.4s, v24.4s, v25.4s
        addp    v26.4s, v26.4s, v27.4s
        fcvtl   v28.4s, v28.4h
        scvtf   v20.4s, v20.4s
        scvtf   v22.4s, v22.4s
        scvtf   v24.4s, v24.4s
        scvtf   v26.4s, v26.4s
        fmul    v30.4s, v28.4s, v29.s[0]
        fmul    v31.4s, v28.4s, v29.s[1]
        fmla    v16.4s, v20.4s, v30.4s
        fmla    v17.4s, v22.4s, v31.4s
        fmul    v30.4s, v28.4s, v29.s[2]
        fmul    v31.4s, v28.4s, v29.s[3]
        fmla    v18.4s, v24.4s, v30.4s
        fmla    v19.4s, v26.4s, v31.4s
        subs    x14, x14, #1
        b.ne    matmul_q8b_dotprod.blk_v2

matmul_q8b_dotprod.store:
        cmp     x11, x4                         // panel_row >= r0?
        b.lo    matmul_q8b_dotprod.store_partial
        add     x8, x11, #4
        cmp     x8, x5                          // panel_row + 4 <= r1?
        b.hi    matmul_q8b_dotprod.store_partial

        add     x8, x2, x11, lsl #2             // out + panel_row * 4
        str     q16, [x8]                       // t = 0
        cmp     x15, #2
        b.lo    matmul_q8b_dotprod.next_panel
        add     x8, x8, x16
        str     q17, [x8]                       // t = 1
        cmp     x15, #3
        b.lo    matmul_q8b_dotprod.next_panel
        add     x8, x8, x16
        str     q18, [x8]                       // t = 2
        cmp     x15, #4
        b.lo    matmul_q8b_dotprod.next_panel
        add     x8, x8, x16
        str     q19, [x8]                       // t = 3
        b       matmul_q8b_dotprod.next_panel

matmul_q8b_dotprod.store_partial:
        sub     sp, sp, #64
        stp     q16, q17, [sp, #0]
        stp     q18, q19, [sp, #32]
        mov     x8, #0                          // t = 0..B-1
        mov     x10, x2                         // out_t = out + t * out_stride
matmul_q8b_dotprod.sp_t_lp:
        add     x14, sp, x8, lsl #4             // &scratch[t][0]
        mov     x9, #0                          // j = 0..3
matmul_q8b_dotprod.sp_j_lp:
        add     x17, x11, x9                    // row = panel_row + j
        cmp     x17, x4
        b.lo    matmul_q8b_dotprod.sp_j_skip
        cmp     x17, x5
        b.hs    matmul_q8b_dotprod.sp_j_skip
        ldr     w12, [x14, x9, lsl #2]
        str     w12, [x10, x17, lsl #2]
matmul_q8b_dotprod.sp_j_skip:
        add     x9, x9, #1
        cmp     x9, #4
        b.lo    matmul_q8b_dotprod.sp_j_lp
        add     x10, x10, x16                   // out_t += out_stride
        add     x8, x8, #1
        cmp     x8, x15
        b.lo    matmul_q8b_dotprod.sp_t_lp
        add     sp, sp, #64

matmul_q8b_dotprod.next_panel:
        add     x11, x11, #4
        cmp     x11, x5
        b.lo    matmul_q8b_dotprod.panel_lp

matmul_q8b_dotprod.exit:
        ret
        .size   matmul_q8b_dotprod, . - matmul_q8b_dotprod


        .bss
        .balign 64
        .global g_fp16_scales
        .type   g_fp16_scales, %object
g_fp16_scales:  .space 4
        .size   g_fp16_scales, 4
        .global g_fast
        .type   g_fast, %object
g_fast:         .space 4
        .size   g_fast, 4
        .global g_use_i8mm
        .type   g_use_i8mm, %object
g_use_i8mm:     .space 4
        .size   g_use_i8mm, 4
        .balign 64
        .global q8_xq
        .type   q8_xq, %object
q8_xq:          .space 16384                    // Q8_MAX_K
        .size   q8_xq, 16384
        .balign 64
        .global q8_xs
        .type   q8_xs, %object
q8_xs:          .space 2048                     // (Q8_MAX_K / 32) * 4
        .size   q8_xs, 2048
        .balign 128
        .global q8b_xq
        .type   q8b_xq, %object
q8b_xq:         .space 65536                    // 4 * Q8_MAX_K (nb blocks x 128B)
        .size   q8b_xq, 65536
        .balign 128
        .global q8b_xs
        .type   q8b_xs, %object
q8b_xs:         .space 8192                     // 4 * (Q8_MAX_K / 32) * 4 (nb blocks x 16B)
        .size   q8b_xs, 8192

// ----------------------------------------------------------------------------
        .section .rodata
        .balign 16
q8_tbl:
q8_abs_mask:    .word 0x7FFFFFFF                //  +0: abs mask
q8_f127:        .word 0x42FE0000                //  +4: 127.0f
q8_inv_127:     .word 0x3C010204                //  +8: 1.0f / 127.0f
q8_min_i8b:     .word 0xFFFFFF81                // +12: -127 as s8 (per byte)

        .section .note.GNU-stack,"",@progbits

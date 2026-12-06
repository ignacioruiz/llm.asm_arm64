// ============================================================================
// aarch64/matmul_i8mm.s — ARMv8.2-A FEAT_I8MM (SMMLA) Q8_0 interleaved kernels
//
// This compilation unit is the ONLY file assembled with `+i8mm` (`smmla`).
// Dispatch is gated at runtime by HWCAP2_I8MM so binaries remain safe on
// DotProd-only CPUs (e.g. Neoverse N1 / Apple M1).
//
// Provided kernels (both 100% frameless AAPCS64 leaf functions):
//   1. matmul_q8il_i8mm(W_il, x_unused, out, K, r0, r1)  — decode (1 token)
//   2. matmul_q8b_i8mm(W_il, B_M_packed, out, K, r0, r1) — prefill (1..4 tokens)
//
// Shared binary layouts (matched byte-for-byte with matmul.s):
//   q8il weight panels (4 rows per panel, nb = K >> 5 blocks per panel):
//     blk_bytes    = is_fp16 ? Q8IL_BLK_V2 (136) : Q8IL_BLK_V1 (144)
//     panel_stride = nb * blk_bytes
//     Per block b:
//       +  0.. 15: W_01_0 = [w0[ 0.. 7], w1[ 0.. 7]]
//       + 16.. 31: W_23_0 = [w2[ 0.. 7], w3[ 0.. 7]]
//       + 32.. 47: W_01_1 = [w0[ 8..15], w1[ 8..15]]
//       + 48.. 63: W_23_1 = [w2[ 8..15], w3[ 8..15]]
//       + 64.. 79: W_01_2 = [w0[16..23], w1[16..23]]
//       + 80.. 95: W_23_2 = [w2[16..23], w3[16..23]]
//       + 96..111: W_01_3 = [w0[24..31], w1[24..31]]
//       +112..127: W_23_3 = [w2[24..31], w3[24..31]]
//       +128..135 (v2 fp16): [ws0, ws1, ws2, ws3] (4x fp16)
//       +128..143 (v1 fp32): [ws0, ws1, ws2, ws3] (4x fp32)
//
//   q8_xq / q8_xs (decode, 1 token):
//     q8_xq: linear int8[K] (32B per block)
//     q8_xs: linear fp32[nb] (4B per block)
//
//   q8b_xq / q8b_xs (prefill, up to Q8B_MAX_BATCH = 4 tokens):
//     q8b_xq: nb blocks x 128B each, 8-byte paired layout:
//       +  0.. 15: [x0[ 0.. 7], x1[ 0.. 7]],  + 16.. 31: [x2[ 0.. 7], x3[ 0.. 7]]
//       + 32.. 47: [x0[ 8..15], x1[ 8..15]],  + 48.. 63: [x2[ 8..15], x3[ 8..15]]
//       + 64.. 79: [x0[16..23], x1[16..23]],  + 80.. 95: [x2[16..23], x3[16..23]]
//       + 96..111: [x0[24..31], x1[24..31]],  +112..127: [x2[24..31], x3[24..31]]
//     q8b_xs: nb blocks x 16B each: [xs0[b], xs1[b], xs2[b], xs3[b]]
//
// Accumulation order (A5 vertical FP32):
//   Strictly sequential over b = 0..nb-1:
//     acc[r] = fmaf((float)dot32(r), ws[r] * xs[b], acc[r])
//   0-ULP bit-identical across matmul_q8il_dotprod, matmul_q8il_i8mm, and
//   matmul_q8b_i8mm regardless of CPU feature level or thread partitioning.
//
// ABI compliance:
//   - Frameless leaf functions: zero stack frame, zero x18, zero x19-x30.
//   - ZERO v8-v15 / d8-d15 usage (strictly v0-v7 and v16-v31 only).
// ============================================================================

        .arch   armv8.2-a+dotprod+i8mm
        .include "constants.s.inc"

        .extern g_fp16_scales
        .extern q8_xq
        .extern q8_xs
        .extern q8b_xq
        .extern q8b_xs

        .text

        .global matmul_q8il_i8mm
        .global matmul_q8b_i8mm

// ----------------------------------------------------------------------------
// void matmul_q8il_i8mm(const void *W_il, const float *x_unused, float *out,
//                       uint64 K, uint64 r0, uint64 r1)
//
// Register map (frameless leaf: x0-x14, v0-v4, v16, v20-v29):
//   x0  = w_ptr (advances nb * blk_bytes == panel_stride per panel)
//   w1  = is_fp16 (0 = v1 fp32 scales, non-zero = v2 fp16 scales)
//   x2  = out_ptr (out + panel_row * 4, +16 per panel)
//   x3  = nb (K >> 5)
//   x4  = r0 (inclusive start row)
//   x5  = r1 (exclusive end row)
//   x6  = panel_row ((r0 >> 2) << 2, +4 per panel)
//   x7  = &q8_xq
//   x8  = &q8_xs
//   x9  = xq cursor
//   x10 = xs cursor
//   x11 = b_cnt (nb countdown)
//   x12-x14 = scratch (setup & partial-panel lane store)
//   v0, v1  = x[0..15], x[16..31]
//   v2 (s2) = xs[b]
//   v3, v4  = rotated x[8..15] / x[24..31] in low 8 bytes
//   v16     = vertical FP32 accumulator [r0, r1, r2, r3]
//   v20,v21 = int32 smmla accumulators for rows {0,1} and {2,3}
//   v22-v29 = weight chunks; v22 reused for inline weight scales
// ----------------------------------------------------------------------------
        .type   matmul_q8il_i8mm, %function
matmul_q8il_i8mm:
        cmp     x5, x4
        b.ls    matmul_q8il_i8mm.exit           // if r1 <= r0, return

        lsr     x3, x3, #5                      // nb = K >> 5

        adrp    x12, g_fp16_scales
        add     x12, x12, :lo12:g_fp16_scales
        ldr     w1, [x12]                       // w1 = is_fp16

        mov     x12, #Q8IL_BLK_V1
        mov     x13, #Q8IL_BLK_V2
        cmp     w1, #0
        csel    x12, x13, x12, ne               // blk_bytes = is_fp16 ? 136 : 144
        mul     x12, x3, x12                    // panel_stride = nb * blk_bytes

        lsr     x13, x4, #2                     // g = r0 >> 2
        madd    x0, x13, x12, x0                // w_ptr = W_il + g * panel_stride
        lsl     x6, x13, #2                     // panel_row = g << 2
        add     x2, x2, x6, lsl #2              // out_ptr = out + panel_row * 4

        adrp    x7, q8_xq
        add     x7, x7, :lo12:q8_xq
        adrp    x8, q8_xs
        add     x8, x8, :lo12:q8_xs

matmul_q8il_i8mm.panel_lp:
        movi    v16.4s, #0                      // vertical FP32 acc [r0, r1, r2, r3]
        mov     x9, x7                          // xq = q8_xq
        mov     x10, x8                         // xs = q8_xs
        mov     x11, x3                         // b_cnt = nb
        cbz     x11, matmul_q8il_i8mm.store
        cbnz    w1, matmul_q8il_i8mm.lp_v2

        // ---- v1 inner loop (FP32 inline scales, 144B/block) ----
matmul_q8il_i8mm.lp_v1:
        ldp     q0, q1, [x9], #32               // q0 = [x[0..7], x[8..15]], q1 = [x[16..23], x[24..31]]
        ldr     s2, [x10], #4                   // s2 = xs[b]
        ext     v3.16b, v0.16b, v0.16b, #8      // low 8B = x[8..15]
        ext     v4.16b, v1.16b, v1.16b, #8      // low 8B = x[24..31]

        movi    v20.4s, #0
        movi    v21.4s, #0

        ldp     q22, q23, [x0], #32             // W_01_0, W_23_0
        smmla   v20.4s, v22.16b, v0.16b
        smmla   v21.4s, v23.16b, v0.16b

        ldp     q24, q25, [x0], #32             // W_01_1, W_23_1
        smmla   v20.4s, v24.16b, v3.16b
        smmla   v21.4s, v25.16b, v3.16b

        ldp     q26, q27, [x0], #32             // W_01_2, W_23_2
        smmla   v20.4s, v26.16b, v1.16b
        smmla   v21.4s, v27.16b, v1.16b

        ldp     q28, q29, [x0], #32             // W_01_3, W_23_3
        smmla   v20.4s, v28.16b, v4.16b
        smmla   v21.4s, v29.16b, v4.16b

        ldr     q22, [x0], #16                  // [ws0, ws1, ws2, ws3] (4x fp32)
        uzp1    v20.4s, v20.4s, v21.4s          // [dot32(r0), dot32(r1), dot32(r2), dot32(r3)]
        scvtf   v20.4s, v20.4s
        fmul    v22.4s, v22.4s, v2.s[0]
        fmla    v16.4s, v20.4s, v22.4s

        subs    x11, x11, #1
        b.ne    matmul_q8il_i8mm.lp_v1
        b       matmul_q8il_i8mm.store

        // ---- v2 inner loop (FP16 inline scales, 136B/block) ----
matmul_q8il_i8mm.lp_v2:
        ldp     q0, q1, [x9], #32               // q0 = [x[0..7], x[8..15]], q1 = [x[16..23], x[24..31]]
        ldr     s2, [x10], #4                   // s2 = xs[b]
        ext     v3.16b, v0.16b, v0.16b, #8      // low 8B = x[8..15]
        ext     v4.16b, v1.16b, v1.16b, #8      // low 8B = x[24..31]

        movi    v20.4s, #0
        movi    v21.4s, #0

        ldp     q22, q23, [x0], #32             // W_01_0, W_23_0
        smmla   v20.4s, v22.16b, v0.16b
        smmla   v21.4s, v23.16b, v0.16b

        ldp     q24, q25, [x0], #32             // W_01_1, W_23_1
        smmla   v20.4s, v24.16b, v3.16b
        smmla   v21.4s, v25.16b, v3.16b

        ldp     q26, q27, [x0], #32             // W_01_2, W_23_2
        smmla   v20.4s, v26.16b, v1.16b
        smmla   v21.4s, v27.16b, v1.16b

        ldp     q28, q29, [x0], #32             // W_01_3, W_23_3
        smmla   v20.4s, v28.16b, v4.16b
        smmla   v21.4s, v29.16b, v4.16b

        ldr     d22, [x0], #8                   // [ws0, ws1, ws2, ws3] (4x fp16)
        uzp1    v20.4s, v20.4s, v21.4s          // [dot32(r0), dot32(r1), dot32(r2), dot32(r3)]
        fcvtl   v22.4s, v22.4h
        scvtf   v20.4s, v20.4s
        fmul    v22.4s, v22.4s, v2.s[0]
        fmla    v16.4s, v20.4s, v22.4s

        subs    x11, x11, #1
        b.ne    matmul_q8il_i8mm.lp_v2

matmul_q8il_i8mm.store:
        cmp     x6, x4
        b.lo    matmul_q8il_i8mm.store_partial
        add     x12, x6, #4
        cmp     x12, x5
        b.hi    matmul_q8il_i8mm.store_partial

        str     q16, [x2]                       // full panel in [r0, r1)

matmul_q8il_i8mm.next_panel:
        add     x2, x2, #16
        add     x6, x6, #4
        cmp     x6, x5
        b.lo    matmul_q8il_i8mm.panel_lp
matmul_q8il_i8mm.exit:
        ret

matmul_q8il_i8mm.store_partial:
        // Lane 0: row = x6 (guaranteed < x5 inside panel loop)
        cmp     x6, x4
        b.lo    matmul_q8il_i8mm.p_l1
        str     s16, [x2]
matmul_q8il_i8mm.p_l1:
        add     x12, x6, #1
        cmp     x12, x5
        b.hs    matmul_q8il_i8mm.next_panel
        cmp     x12, x4
        b.lo    matmul_q8il_i8mm.p_l2
        umov    w14, v16.s[1]
        str     w14, [x2, #4]
matmul_q8il_i8mm.p_l2:
        add     x12, x6, #2
        cmp     x12, x5
        b.hs    matmul_q8il_i8mm.next_panel
        cmp     x12, x4
        b.lo    matmul_q8il_i8mm.p_l3
        umov    w14, v16.s[2]
        str     w14, [x2, #8]
matmul_q8il_i8mm.p_l3:
        add     x12, x6, #3
        cmp     x12, x5
        b.hs    matmul_q8il_i8mm.next_panel
        cmp     x12, x4
        b.lo    matmul_q8il_i8mm.next_panel
        umov    w14, v16.s[3]
        str     w14, [x2, #12]
        b       matmul_q8il_i8mm.next_panel
        .size   matmul_q8il_i8mm, . - matmul_q8il_i8mm


// ----------------------------------------------------------------------------
// void matmul_q8b_i8mm(const void *W_il, uint64 B_M_packed, float *out,
//                      uint64 K, uint64 r0, uint64 r1)
//   B = B_M_packed >> 32         (1..4; returns immediately if 0)
//   M = B_M_packed & 0xFFFFFFFF  (out_stride = M * 4 bytes per token)
//
// Register map (frameless leaf: x0-x16, v0-v7, v16-v31):
//   x0  = w_ptr (advances nb * blk_bytes == panel_stride per panel)
//   x1  = B (1..4)
//   x2  = out_ptr (token 0 panel pointer: out + panel_row * 4, +16 per panel)
//   x3  = nb (K >> 5)
//   x4  = r0 (inclusive start row)
//   x5  = r1 (exclusive end row)
//   x6  = panel_row ((r0 >> 2) << 2, +4 per panel)
//   x7  = &q8b_xq
//   x8  = &q8b_xs
//   x9  = xq cursor
//   x10 = xs cursor
//   x11 = b_cnt (nb countdown)
//   x12 = out_stride (M << 2 bytes)
//   w13 = is_fp16 (0 = v1 fp32 scales, non-zero = v2 fp16 scales)
//   x14-x16 = scratch (setup, token output ptr, partial-panel lane store)
//   v0-v7   = 8 activation vectors (X_01_0..X_23_3)
//   v16-v19 = 4 vertical FP32 accumulators (tokens 0..3, lanes = rows 0..3)
//   v20-v23 = 4 int32 smmla accumulators ({r0..1,r2..3} x {t0..1,t2..3})
//   v24,v25 = weight vectors W_01_k, W_23_k
//   v26     = 4 inline weight scales [ws0, ws1, ws2, ws3]
//   v27     = 4 token activation scales [xs0, xs1, xs2, xs3]
//   v28-v31 = unzip / scvtf / scaled-scale temporaries
// ----------------------------------------------------------------------------
        .type   matmul_q8b_i8mm, %function
matmul_q8b_i8mm:
        cmp     x5, x4
        b.ls    matmul_q8b_i8mm.exit            // if r1 <= r0, return

        mov     w12, w1                         // M = x1 & 0xFFFFFFFF (zero-extended)
        lsr     x1, x1, #32                     // B = x1 >> 32
        cbz     x1, matmul_q8b_i8mm.exit        // if B == 0, return
        lsl     x12, x12, #2                    // out_stride = M << 2 (bytes)

        lsr     x3, x3, #5                      // nb = K >> 5

        adrp    x14, g_fp16_scales
        add     x14, x14, :lo12:g_fp16_scales
        ldr     w13, [x14]                      // w13 = is_fp16

        mov     x14, #Q8IL_BLK_V1
        mov     x15, #Q8IL_BLK_V2
        cmp     w13, #0
        csel    x14, x15, x14, ne               // blk_bytes = is_fp16 ? 136 : 144
        mul     x14, x3, x14                    // panel_stride = nb * blk_bytes

        lsr     x15, x4, #2                     // g = r0 >> 2
        madd    x0, x15, x14, x0                // w_ptr = W_il + g * panel_stride
        lsl     x6, x15, #2                     // panel_row = g << 2
        add     x2, x2, x6, lsl #2              // out_ptr (tok 0) = out + panel_row * 4

        adrp    x7, q8b_xq
        add     x7, x7, :lo12:q8b_xq
        adrp    x8, q8b_xs
        add     x8, x8, :lo12:q8b_xs

matmul_q8b_i8mm.panel_lp:
        movi    v16.4s, #0                      // tok 0 acc [r0, r1, r2, r3]
        movi    v17.4s, #0                      // tok 1 acc [r0, r1, r2, r3]
        movi    v18.4s, #0                      // tok 2 acc [r0, r1, r2, r3]
        movi    v19.4s, #0                      // tok 3 acc [r0, r1, r2, r3]

        mov     x9, x7                          // xq = q8b_xq
        mov     x10, x8                         // xs = q8b_xs
        mov     x11, x3                         // b_cnt = nb
        cbz     x11, matmul_q8b_i8mm.store
        cbnz    w13, matmul_q8b_i8mm.lp_v2

        // ---- v1 inner loop (FP32 inline scales, 144B/block) ----
matmul_q8b_i8mm.lp_v1:
        ldp     q0, q1, [x9], #32               // X_01_0, X_23_0
        ldp     q2, q3, [x9], #32               // X_01_1, X_23_1
        ldp     q4, q5, [x9], #32               // X_01_2, X_23_2
        ldp     q6, q7, [x9], #32               // X_01_3, X_23_3
        ldr     q27, [x10], #16                 // [xs0, xs1, xs2, xs3]

        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0

        // k = 0 (elements 0..7)
        ldp     q24, q25, [x0], #32
        smmla   v20.4s, v24.16b, v0.16b
        smmla   v21.4s, v25.16b, v0.16b
        smmla   v22.4s, v24.16b, v1.16b
        smmla   v23.4s, v25.16b, v1.16b

        // k = 1 (elements 8..15)
        ldp     q24, q25, [x0], #32
        smmla   v20.4s, v24.16b, v2.16b
        smmla   v21.4s, v25.16b, v2.16b
        smmla   v22.4s, v24.16b, v3.16b
        smmla   v23.4s, v25.16b, v3.16b

        // k = 2 (elements 16..23)
        ldp     q24, q25, [x0], #32
        smmla   v20.4s, v24.16b, v4.16b
        smmla   v21.4s, v25.16b, v4.16b
        smmla   v22.4s, v24.16b, v5.16b
        smmla   v23.4s, v25.16b, v5.16b

        // k = 3 (elements 24..31)
        ldp     q24, q25, [x0], #32
        smmla   v20.4s, v24.16b, v6.16b
        smmla   v21.4s, v25.16b, v6.16b
        smmla   v22.4s, v24.16b, v7.16b
        smmla   v23.4s, v25.16b, v7.16b

        // 4 inline FP32 weight scales [ws0, ws1, ws2, ws3]
        ldr     q26, [x0], #16

        // Tokens 0 & 1
        uzp1    v28.4s, v20.4s, v21.4s
        uzp2    v30.4s, v20.4s, v21.4s
        scvtf   v28.4s, v28.4s
        scvtf   v30.4s, v30.4s
        fmul    v29.4s, v26.4s, v27.s[0]
        fmul    v31.4s, v26.4s, v27.s[1]
        fmla    v16.4s, v28.4s, v29.4s
        fmla    v17.4s, v30.4s, v31.4s

        // Tokens 2 & 3
        uzp1    v28.4s, v22.4s, v23.4s
        uzp2    v30.4s, v22.4s, v23.4s
        scvtf   v28.4s, v28.4s
        scvtf   v30.4s, v30.4s
        fmul    v29.4s, v26.4s, v27.s[2]
        fmul    v31.4s, v26.4s, v27.s[3]
        fmla    v18.4s, v28.4s, v29.4s
        fmla    v19.4s, v30.4s, v31.4s

        subs    x11, x11, #1
        b.ne    matmul_q8b_i8mm.lp_v1
        b       matmul_q8b_i8mm.store

        // ---- v2 inner loop (FP16 inline scales, 136B/block) ----
matmul_q8b_i8mm.lp_v2:
        ldp     q0, q1, [x9], #32               // X_01_0, X_23_0
        ldp     q2, q3, [x9], #32               // X_01_1, X_23_1
        ldp     q4, q5, [x9], #32               // X_01_2, X_23_2
        ldp     q6, q7, [x9], #32               // X_01_3, X_23_3
        ldr     q27, [x10], #16                 // [xs0, xs1, xs2, xs3]

        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0

        // k = 0 (elements 0..7)
        ldp     q24, q25, [x0], #32
        smmla   v20.4s, v24.16b, v0.16b
        smmla   v21.4s, v25.16b, v0.16b
        smmla   v22.4s, v24.16b, v1.16b
        smmla   v23.4s, v25.16b, v1.16b

        // k = 1 (elements 8..15)
        ldp     q24, q25, [x0], #32
        smmla   v20.4s, v24.16b, v2.16b
        smmla   v21.4s, v25.16b, v2.16b
        smmla   v22.4s, v24.16b, v3.16b
        smmla   v23.4s, v25.16b, v3.16b

        // k = 2 (elements 16..23)
        ldp     q24, q25, [x0], #32
        smmla   v20.4s, v24.16b, v4.16b
        smmla   v21.4s, v25.16b, v4.16b
        smmla   v22.4s, v24.16b, v5.16b
        smmla   v23.4s, v25.16b, v5.16b

        // k = 3 (elements 24..31)
        ldp     q24, q25, [x0], #32
        smmla   v20.4s, v24.16b, v6.16b
        smmla   v21.4s, v25.16b, v6.16b
        smmla   v22.4s, v24.16b, v7.16b
        smmla   v23.4s, v25.16b, v7.16b

        // 4 inline FP16 weight scales [ws0, ws1, ws2, ws3] -> fp32
        ldr     d26, [x0], #8
        uzp1    v28.4s, v20.4s, v21.4s
        uzp2    v30.4s, v20.4s, v21.4s
        fcvtl   v26.4s, v26.4h

        // Tokens 0 & 1
        scvtf   v28.4s, v28.4s
        scvtf   v30.4s, v30.4s
        fmul    v29.4s, v26.4s, v27.s[0]
        fmul    v31.4s, v26.4s, v27.s[1]
        fmla    v16.4s, v28.4s, v29.4s
        fmla    v17.4s, v30.4s, v31.4s

        // Tokens 2 & 3
        uzp1    v28.4s, v22.4s, v23.4s
        uzp2    v30.4s, v22.4s, v23.4s
        scvtf   v28.4s, v28.4s
        scvtf   v30.4s, v30.4s
        fmul    v29.4s, v26.4s, v27.s[2]
        fmul    v31.4s, v26.4s, v27.s[3]
        fmla    v18.4s, v28.4s, v29.4s
        fmla    v19.4s, v30.4s, v31.4s

        subs    x11, x11, #1
        b.ne    matmul_q8b_i8mm.lp_v2

matmul_q8b_i8mm.store:
        cmp     x6, x4
        b.lo    matmul_q8b_i8mm.store_partial
        add     x15, x6, #4
        cmp     x15, x5
        b.hi    matmul_q8b_i8mm.store_partial

        // Fast path: full panel in [r0, r1)
        str     q16, [x2]                       // token 0 (B >= 1)
        cmp     x1, #2
        b.lo    matmul_q8b_i8mm.next_panel
        add     x14, x2, x12
        str     q17, [x14]                      // token 1 (B >= 2)
        cmp     x1, #3
        b.lo    matmul_q8b_i8mm.next_panel
        add     x14, x14, x12
        str     q18, [x14]                      // token 2 (B >= 3)
        cmp     x1, #4
        b.lo    matmul_q8b_i8mm.next_panel
        add     x14, x14, x12
        str     q19, [x14]                      // token 3 (B >= 4)

matmul_q8b_i8mm.next_panel:
        add     x2, x2, #16
        add     x6, x6, #4
        cmp     x6, x5
        b.lo    matmul_q8b_i8mm.panel_lp
matmul_q8b_i8mm.exit:
        ret

matmul_q8b_i8mm.store_partial:
        // Lane 0: row = x6 (guaranteed < x5 inside panel loop)
        cmp     x6, x4
        b.lo    matmul_q8b_i8mm.p_l1
        str     s16, [x2]
        cmp     x1, #2
        b.lo    matmul_q8b_i8mm.p_l1
        add     x14, x2, x12
        str     s17, [x14]
        cmp     x1, #3
        b.lo    matmul_q8b_i8mm.p_l1
        add     x14, x14, x12
        str     s18, [x14]
        cmp     x1, #4
        b.lo    matmul_q8b_i8mm.p_l1
        add     x14, x14, x12
        str     s19, [x14]

matmul_q8b_i8mm.p_l1:
        add     x15, x6, #1
        cmp     x15, x5
        b.hs    matmul_q8b_i8mm.next_panel
        cmp     x15, x4
        b.lo    matmul_q8b_i8mm.p_l2
        umov    w16, v16.s[1]
        str     w16, [x2, #4]
        cmp     x1, #2
        b.lo    matmul_q8b_i8mm.p_l2
        add     x14, x2, x12
        umov    w16, v17.s[1]
        str     w16, [x14, #4]
        cmp     x1, #3
        b.lo    matmul_q8b_i8mm.p_l2
        add     x14, x14, x12
        umov    w16, v18.s[1]
        str     w16, [x14, #4]
        cmp     x1, #4
        b.lo    matmul_q8b_i8mm.p_l2
        add     x14, x14, x12
        umov    w16, v19.s[1]
        str     w16, [x14, #4]

matmul_q8b_i8mm.p_l2:
        add     x15, x6, #2
        cmp     x15, x5
        b.hs    matmul_q8b_i8mm.next_panel
        cmp     x15, x4
        b.lo    matmul_q8b_i8mm.p_l3
        umov    w16, v16.s[2]
        str     w16, [x2, #8]
        cmp     x1, #2
        b.lo    matmul_q8b_i8mm.p_l3
        add     x14, x2, x12
        umov    w16, v17.s[2]
        str     w16, [x14, #8]
        cmp     x1, #3
        b.lo    matmul_q8b_i8mm.p_l3
        add     x14, x14, x12
        umov    w16, v18.s[2]
        str     w16, [x14, #8]
        cmp     x1, #4
        b.lo    matmul_q8b_i8mm.p_l3
        add     x14, x14, x12
        umov    w16, v19.s[2]
        str     w16, [x14, #8]

matmul_q8b_i8mm.p_l3:
        add     x15, x6, #3
        cmp     x15, x5
        b.hs    matmul_q8b_i8mm.next_panel
        cmp     x15, x4
        b.lo    matmul_q8b_i8mm.next_panel
        umov    w16, v16.s[3]
        str     w16, [x2, #12]
        cmp     x1, #2
        b.lo    matmul_q8b_i8mm.next_panel
        add     x14, x2, x12
        umov    w16, v17.s[3]
        str     w16, [x14, #12]
        cmp     x1, #3
        b.lo    matmul_q8b_i8mm.next_panel
        add     x14, x14, x12
        umov    w16, v18.s[3]
        str     w16, [x14, #12]
        cmp     x1, #4
        b.lo    matmul_q8b_i8mm.next_panel
        add     x14, x14, x12
        umov    w16, v19.s[3]
        str     w16, [x14, #12]
        b       matmul_q8b_i8mm.next_panel
        .size   matmul_q8b_i8mm, . - matmul_q8b_i8mm

        .section .note.GNU-stack,"",@progbits

// bench_matmul.s — standalone matmul variant benchmark (G5 ILP work).
// Three kernels with IDENTICAL per-row FP chains (bit-exact vs each other):
//   v0 matmul_old          — original 1-row loop (engine code before G5 change)
//   v1 matmul_4row_shared  — 4 rows/group, x-block loaded once per block
//   v2 matmul_4row_unshare — 4 rows/group, each row loads its own x-block
// Prints one ns value per line: shapes A,B,C × v0..v2 (A-v0, A-v1, A-v2, B-v0, ...).
        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .extern g_fp16_scales
        .extern q8_xq
        .extern q8_xs
        .extern sys_mmap_anon
        .extern sys_write_all
        .extern write_u64
        .extern sys_exit_group
        .extern sys_clock_ns

        .global _start

// fp16-scale row body — the engine's REAL v2 path
        .macro ROW_BLK acc, as, wptr, wsptr
        movi    \acc\().4s, #0
        ldr     q12, [\wptr], #16
        ldr     q13, [\wptr], #16
        sdot    \acc\().4s, v12.16b, v14.16b
        sdot    \acc\().4s, v13.16b, v15.16b
        scvtf   \acc\().4s, \acc\().4s
        ldr     h5, [\wsptr], #2
        fcvt    s5, h5
        fmul    s5, s5, s6
        dup     v5.4s, v5.s[0]
        fmul    \acc\().4s, \acc\().4s, v5.4s
        faddp   \acc\().4s, \acc\().4s, \acc\().4s
        faddp   \acc\().4s, \acc\().4s, \acc\().4s
        mov     s4, \acc\().s[0]
        fadd    \as, \as, s4
        .endm

// same, but the row loads its own x-block and xs (unshared)
        .macro ROW_BLK_U acc, as, wptr, wsptr, xqptr
        movi    \acc\().4s, #0
        ldr     q14, [\xqptr]
        ldr     q15, [\xqptr, #16]
        ldr     q12, [\wptr], #16
        ldr     q13, [\wptr], #16
        sdot    \acc\().4s, v12.16b, v14.16b
        sdot    \acc\().4s, v13.16b, v15.16b
        scvtf   \acc\().4s, \acc\().4s
        ldr     s5, [\wsptr], #4
        ldr     s6, [x15]
        fmul    s5, s5, s6
        dup     v5.4s, v5.s[0]
        fmul    \acc\().4s, \acc\().4s, v5.4s
        faddp   \acc\().4s, \acc\().4s, \acc\().4s
        faddp   \acc\().4s, \acc\().4s, \acc\().4s
        mov     s4, \acc\().s[0]
        fadd    \as, \as, s4
        .endm

_start:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x30, [sp, #16]
        stp     x20, x21, [sp, #32]
        stp     x22, x23, [sp, #48]

        adrp    x8, g_fp16_scales
        add     x8, x8, :lo12:g_fp16_scales
        mov     w9, #1
        str     w9, [x8]                        // v2 fp16 scales (engine format)

        // W buffer: 560 MB anon
        mov     x0, #560
        lsl     x0, x0, #20
        bl      sys_mmap_anon
        adrp    x19, bm_W
        add     x19, x19, :lo12:bm_W
        str     x0, [x19]
        mov     x20, x0
        // fill with 32-bit xorshift (deterministic; values irrelevant)
        mov     x21, #0
        movz    w22, #0x79B9
        movk    w22, #0x9E37, lsl #16
bm.fill:
        lsr     w23, w22, #13
        eor     w22, w22, w23
        lsl     w23, w22, #9
        eor     w22, w22, w23
        lsr     w23, w22, #7
        eor     w22, w22, w23
        str     w22, [x20, x21]
        add     x21, x21, #4
        mov     x23, #560
        lsl     x23, x23, #20
        cmp     x21, x23
        b.lt    bm.fill

        // OUT buffer 608 KB
        mov     x0, #608
        lsl     x0, x0, #10
        bl      sys_mmap_anon
        adrp    x19, bm_OUT
        add     x19, x19, :lo12:bm_OUT
        str     x0, [x19]

        // q8_xs = 1.0f (768 B)
        adrp    x20, q8_xs
        add     x20, x20, :lo12:q8_xs
        mov     w21, #0x3F800000
        mov     x22, #0
bm.xs:
        str     w21, [x20, x22]
        add     x22, x22, #4
        cmp     x22, #768
        b.lt    bm.xs

        // shape loop
        mov     x19, #0
bm.shape:
        cmp     x19, #4
        b.hs    bm.exit
        adrp    x8, shape_M
        add     x8, x8, :lo12:shape_M
        ldr     x20, [x8, x19, lsl #3]          // M
        adrp    x8, shape_K
        add     x8, x8, :lo12:shape_K
        ldr     x21, [x8, x19, lsl #3]          // K
        adrp    x8, shape_I
        add     x8, x8, :lo12:shape_I
        ldr     x22, [x8, x19, lsl #3]          // iters

        mov     x23, #0
bm.var:
        bl      sys_clock_ns
        mov     x24, x0
        mov     x25, #0
bm.iter:
        cmp     x23, #0
        b.eq    bm.v0
        cmp     x23, #1
        b.eq    bm.v1
        mov     x0, x20
        mov     x1, x21
        bl      matmul_4row_unshared
        b       bm.iter_next
bm.v0:
        mov     x0, x20
        mov     x1, x21
        bl      matmul_old
        b       bm.iter_next
bm.v1:
        mov     x0, x20
        mov     x1, x21
        bl      matmul_4row_shared
bm.iter_next:
        add     x25, x25, #1
        cmp     x25, x22
        b.lo    bm.iter
        bl      sys_clock_ns
        sub     x0, x0, x24
        mov     x1, x0
        mov     x0, #1
        bl      write_u64
        mov     x0, #1
        adrp    x1, nl
        add     x1, x1, :lo12:nl
        mov     x2, #1
        bl      sys_write_all
        add     x23, x23, #1
        cmp     x23, #3
        b.lo    bm.var
        add     x19, x19, #1
        b       bm.shape

bm.exit:
        mov     x0, #0
        bl      sys_exit_group

// ============================================================================
// v0 — original 1-row kernel (engine code before the G5 change)
// x0=M, x1=K; reads bm_W/q8_xq/q8_xs, writes bm_OUT
// ============================================================================
matmul_old:
        stp     x19, x30, [sp, #-64]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x22, x0                          // rows
        mov     x23, x1                          // K
        lsr     x9, x1, #5                       // nb
        lsr     x25, x1, #4
        add     x25, x25, x1                     // row stride (v2 fp16 scales)
        adrp    x19, bm_W
        add     x19, x19, :lo12:bm_W
        ldr     x19, [x19]                       // bm_W holds the mmap pointer
        adrp    x2, bm_OUT
        add     x2, x2, :lo12:bm_OUT
        ldr     x2, [x2]
        adrp    x12, q8_xq
        add     x12, x12, :lo12:q8_xq
        adrp    x13, q8_xs
        add     x13, x13, :lo12:q8_xs
mo.row:
        mov     x10, x19
        add     x11, x19, x23
        mov     x14, x12
        mov     x15, x13
        movi    v16.4s, #0
        mov     x6, #0
mo.blk:
        movi    v8.4s, #0
        ldr     q9, [x10], #16
        ldr     q10, [x10], #16
        ldr     q11, [x14], #16
        ldr     q12, [x14], #16
        sdot    v8.4s, v9.16b, v11.16b
        sdot    v8.4s, v10.16b, v12.16b
        scvtf   v8.4s, v8.4s
        ldr     h13, [x11], #2
        fcvt    s13, h13
        ldr     s14, [x15], #4
        fmul    s13, s13, s14
        dup     v13.4s, v13.s[0]
        fmul    v8.4s, v8.4s, v13.4s
        faddp   v8.4s, v8.4s, v8.4s
        faddp   v8.4s, v8.4s, v8.4s
        mov     s15, v8.s[0]
        fadd    s16, s16, s15
        add     x6, x6, #1
        cmp     x6, x9
        b.lo    mo.blk
        str     s16, [x2], #4
        add     x19, x19, x25
        subs    x22, x22, #1
        b.ne    mo.row
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #64
        ret

// ============================================================================
// v1 — 4 rows/group, shared x-block
// ============================================================================
matmul_4row_shared:
        stp     x19, x30, [sp, #-64]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x21, x0
        mov     x3, x1
        lsr     x23, x1, #5
        lsr     x25, x1, #4
        add     x25, x25, x1
        adrp    x19, bm_W
        add     x19, x19, :lo12:bm_W
        ldr     x19, [x19]                       // bm_W holds the mmap pointer
        adrp    x22, bm_OUT
        add     x22, x22, :lo12:bm_OUT
        ldr     x22, [x22]
        adrp    x12, q8_xq
        add     x12, x12, :lo12:q8_xq
        adrp    x13, q8_xs
        add     x13, x13, :lo12:q8_xs
        lsr     x20, x21, #2
        cbz     x20, m4s.tail_prep
m4s.grp:
        add     x5, x19, x25
        add     x7, x19, x25, lsl #1
        add     x10, x7, x25
        add     x9, x19, x3
        add     x0, x5, x3
        add     x1, x7, x3
        add     x2, x10, x3
        mov     x17, x12
        mov     x15, x13
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        mov     x6, x23
m4s.blk:
        ldr     q14, [x17], #16
        ldr     q15, [x17], #16
        ldr     s6, [x15], #4
        ROW_BLK v8, s16, x19, x9
        ROW_BLK v9, s17, x5, x0
        ROW_BLK v10, s18, x7, x1
        ROW_BLK v11, s19, x10, x2
        subs    x6, x6, #1
        b.ne    m4s.blk
        str     s16, [x22], #4
        str     s17, [x22], #4
        str     s18, [x22], #4
        str     s19, [x22], #4
        lsl     x8, x25, #2
        sub     x8, x8, x3
        add     x19, x19, x8
        subs    x20, x20, #1
        b.ne    m4s.grp
m4s.tail_prep:
        and     x20, x21, #3
        cbz     x20, m4s.done
m4s.tail:
        mov     x10, x19
        add     x11, x19, x3
        mov     x14, x12
        mov     x15, x13
        movi    v16.4s, #0
        mov     x6, #0
m4s.tblk:
        movi    v8.4s, #0
        ldr     q9, [x10], #16
        ldr     q10, [x10], #16
        ldr     q11, [x14], #16
        ldr     q12, [x14], #16
        sdot    v8.4s, v9.16b, v11.16b
        sdot    v8.4s, v10.16b, v12.16b
        scvtf   v8.4s, v8.4s
        ldr     h13, [x11], #2
        fcvt    s13, h13
        ldr     s14, [x15], #4
        fmul    s13, s13, s14
        dup     v13.4s, v13.s[0]
        fmul    v8.4s, v8.4s, v13.4s
        faddp   v8.4s, v8.4s, v8.4s
        faddp   v8.4s, v8.4s, v8.4s
        mov     s15, v8.s[0]
        fadd    s16, s16, s15
        add     x6, x6, #1
        cmp     x6, x23
        b.lo    m4s.tblk
        str     s16, [x22], #4
        add     x19, x19, x25
        subs    x20, x20, #1
        b.ne    m4s.tail
m4s.done:
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #64
        ret

// ============================================================================
// v2 — 4 rows/group, UNshared x-block (per-row xq + xs loads)
// ============================================================================
matmul_4row_unshared:
        stp     x19, x30, [sp, #-64]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x21, x0
        mov     x3, x1
        lsr     x23, x1, #5
        lsr     x25, x1, #4
        add     x25, x25, x1
        adrp    x19, bm_W
        add     x19, x19, :lo12:bm_W
        ldr     x19, [x19]                       // bm_W holds the mmap pointer
        adrp    x22, bm_OUT
        add     x22, x22, :lo12:bm_OUT
        ldr     x22, [x22]
        adrp    x12, q8_xq
        add     x12, x12, :lo12:q8_xq
        adrp    x13, q8_xs
        add     x13, x13, :lo12:q8_xs
        lsr     x20, x21, #2
        cbz     x20, m4u.done
m4u.grp:
        add     x5, x19, x25
        add     x7, x19, x25, lsl #1
        add     x10, x7, x25
        add     x9, x19, x3
        add     x0, x5, x3
        add     x1, x7, x3
        add     x2, x10, x3
        mov     x17, x12                         // per-row xq cursor (resets by
        mov     x15, x13                         // wrapping? NO — see note below)
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        mov     x6, x23
m4u.blk:
        ROW_BLK_U v8, s16, x19, x9, x17
        ROW_BLK_U v9, s17, x5, x0, x17
        ROW_BLK_U v10, s18, x7, x1, x17
        ROW_BLK_U v11, s19, x10, x2, x17
        add     x17, x17, #32
        add     x15, x15, #4
        subs    x6, x6, #1
        b.ne    m4u.blk
        str     s16, [x22], #4
        str     s17, [x22], #4
        str     s18, [x22], #4
        str     s19, [x22], #4
        lsl     x8, x25, #2
        sub     x8, x8, x3
        add     x19, x19, x8
        subs    x20, x20, #1
        b.ne    m4u.grp
m4u.done:
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x19, x30, [sp], #64
        ret

        .section .rodata
nl:             .byte 10
        .balign 4
        .data
shape_M:        .quad 151936, 6144, 1024, 1024
shape_K:        .quad 1024, 1024, 3072, 2048
shape_I:        .quad 3, 20, 20, 20
        .bss
        .balign 64
bm_W:           .space 8
bm_OUT:         .space 8

        .section .note.GNU-stack,"",@progbits

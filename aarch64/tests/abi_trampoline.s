// ============================================================================
// aarch64/tests/abi_trampoline.s — AAPCS64 callee-saved contract verifier.
//
// Fills x19-x28, x29, and d8-d15 (full q8-q15 loaded, low 64 bits verified)
// with distinct non-zero sentinels, records SP and x18 before the call,
// invokes ctx->fn(x0..x5, q0..q3), and reports exact clobber bitmasks.
// ============================================================================
        .arch   armv8.2-a+dotprod
        .text

        .global abi_trampoline
        .type   abi_trampoline, %function
abi_trampoline:
        stp     x29, x30, [sp, #-160]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8,  d9,  [sp, #96]
        stp     d10, d11, [sp, #112]
        stp     d12, d13, [sp, #128]
        stp     d14, d15, [sp, #144]

        // Record SP, ctx ptr, and x18 in private .bss so even SP/x19-x29
        // corruption by a buggy callee cannot break detection/recovery.
        adrp    x9, tramp_save
        add     x9, x9, :lo12:tramp_save
        mov     x10, sp
        str     x10, [x9, #0]           // saved_sp
        str     x0,  [x9, #8]           // saved_ctx
        str     x18, [x9, #16]          // saved_x18

        // Load GP sentinels into x19..x29
        adrp    x12, tramp_sent_gp
        add     x12, x12, :lo12:tramp_sent_gp
        ldp     x19, x20, [x12, #0]
        ldp     x21, x22, [x12, #16]
        ldp     x23, x24, [x12, #32]
        ldp     x25, x26, [x12, #48]
        ldp     x27, x28, [x12, #64]
        ldr     x29, [x12, #80]

        // Optional x19 override (e.g., to pass a live fd for BUG-10 test)
        ldr     x11, [x0, #56]
        cbz     x11, .Ldef_x19
        mov     x19, x11
.Ldef_x19:
        str     x19, [x9, #24]          // expected_x19

        // Load FP sentinels into q8..q15 (low 64 bits = d8..d15)
        adrp    x12, tramp_sent_fp
        add     x12, x12, :lo12:tramp_sent_fp
        ldp     q8,  q9,  [x12, #0]
        ldp     q10, q11, [x12, #32]
        ldp     q12, q13, [x12, #64]
        ldp     q14, q15, [x12, #96]

        // Load target fn and up to 6 GP args + 4 FP args
        mov     x17, x0
        ldr     x16, [x17, #0]
        ldp     q0, q1, [x17, #64]
        ldp     q2, q3, [x17, #96]
        ldp     x0, x1, [x17, #8]
        ldp     x2, x3, [x17, #24]
        ldp     x4, x5, [x17, #40]

        blr     x16

        // Capture return values before clobbering x0/x1/q0/q1
        adrp    x9, tramp_save
        add     x9, x9, :lo12:tramp_save
        ldr     x10, [x9, #8]           // ctx
        stp     x0, x1, [x10, #128]     // ret_x0, ret_x1
        stp     q0, q1, [x10, #144]     // ret_v0, ret_v1

        mov     x14, sp                 // sp_after
        ldr     x15, [x9, #0]           // sp_before
        str     x15, [x10, #184]
        str     x14, [x10, #192]

        // Verify GP callee-saved x19..x29, x18, sp
        mov     w11, #0
        adrp    x12, tramp_sent_gp
        add     x12, x12, :lo12:tramp_sent_gp

        ldr     x13, [x9, #24]          // expected_x19
        cmp     x19, x13
        cset    w0, ne
        orr     w11, w11, w0

        ldr     x13, [x12, #8]
        cmp     x20, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #1

        ldr     x13, [x12, #16]
        cmp     x21, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #2

        ldr     x13, [x12, #24]
        cmp     x22, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #3

        ldr     x13, [x12, #32]
        cmp     x23, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #4

        ldr     x13, [x12, #40]
        cmp     x24, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #5

        ldr     x13, [x12, #48]
        cmp     x25, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #6

        ldr     x13, [x12, #56]
        cmp     x26, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #7

        ldr     x13, [x12, #64]
        cmp     x27, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #8

        ldr     x13, [x12, #72]
        cmp     x28, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #9

        ldr     x13, [x12, #80]
        cmp     x29, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #10

        ldr     x13, [x9, #16]          // saved_x18
        cmp     x18, x13
        cset    w0, ne
        orr     w11, w11, w0, lsl #11

        cmp     x14, x15                // sp_after vs sp_before
        cset    w0, ne
        orr     w11, w11, w0, lsl #12

        str     w11, [x10, #176]        // gpr_clob

        // Verify FP callee-saved low 64 bits d8..d15
        mov     w11, #0
        adrp    x12, tramp_sent_fp
        add     x12, x12, :lo12:tramp_sent_fp

        fmov    x13, d8
        ldr     x14, [x12, #0]
        cmp     x13, x14
        cset    w0, ne
        orr     w11, w11, w0

        fmov    x13, d9
        ldr     x14, [x12, #16]
        cmp     x13, x14
        cset    w0, ne
        orr     w11, w11, w0, lsl #1

        fmov    x13, d10
        ldr     x14, [x12, #32]
        cmp     x13, x14
        cset    w0, ne
        orr     w11, w11, w0, lsl #2

        fmov    x13, d11
        ldr     x14, [x12, #48]
        cmp     x13, x14
        cset    w0, ne
        orr     w11, w11, w0, lsl #3

        fmov    x13, d12
        ldr     x14, [x12, #64]
        cmp     x13, x14
        cset    w0, ne
        orr     w11, w11, w0, lsl #4

        fmov    x13, d13
        ldr     x14, [x12, #80]
        cmp     x13, x14
        cset    w0, ne
        orr     w11, w11, w0, lsl #5

        fmov    x13, d14
        ldr     x14, [x12, #96]
        cmp     x13, x14
        cset    w0, ne
        orr     w11, w11, w0, lsl #6

        fmov    x13, d15
        ldr     x14, [x12, #112]
        cmp     x13, x14
        cset    w0, ne
        orr     w11, w11, w0, lsl #7

        str     w11, [x10, #180]        // fpr_clob

        // Restore SP before popping caller's frame
        mov     sp, x15
        ldp     d14, d15, [sp, #144]
        ldp     d12, d13, [sp, #128]
        ldp     d10, d11, [sp, #112]
        ldp     d8,  d9,  [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #160
        ret
        .size   abi_trampoline, . - abi_trampoline

        .section .rodata
        .balign 16
tramp_sent_gp:
        .quad   0xA1195A5A19191919      // x19
        .quad   0xA1205A5A20202020      // x20
        .quad   0xA1215A5A21212121      // x21
        .quad   0xA1225A5A22222222      // x22
        .quad   0xA1235A5A23232323      // x23
        .quad   0xA1245A5A24242424      // x24
        .quad   0xA1255A5A25252525      // x25
        .quad   0xA1265A5A26262626      // x26
        .quad   0xA1275A5A27272727      // x27
        .quad   0xA1285A5A28282828      // x28
        .quad   0xA1295A5A29292929      // x29

        .balign 16
tramp_sent_fp:
        .quad   0xF008A5A508080808, 0x5508550855085508  // q8  (low=d8)
        .quad   0xF009A5A509090909, 0x5509550955095509  // q9  (low=d9)
        .quad   0xF010A5A510101010, 0x5510551055105510  // q10 (low=d10)
        .quad   0xF011A5A511111111, 0x5511551155115511  // q11 (low=d11)
        .quad   0xF012A5A512121212, 0x5512551255125512  // q12 (low=d12)
        .quad   0xF013A5A513131313, 0x5513551355135513  // q13 (low=d13)
        .quad   0xF014A5A514141414, 0x5514551455145514  // q14 (low=d14)
        .quad   0xF015A5A515151515, 0x5515551555155515  // q15 (low=d15)

        .bss
        .balign 16
tramp_save:
        .space  32

        .section .note.GNU-stack,"",@progbits

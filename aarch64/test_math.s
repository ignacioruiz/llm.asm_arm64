// ============================================================================
// aarch64/test_math.s — Stage 1c gate: math kernel unit tests.
// Mirrors 01-qwen3-inference/test_math.asm (same stdin payload, same output
// section order MINUS the two matmul sections, which arrive in Stage 1d).
//
// stdin : [64 f32 exp] [64 f32 sincos] [128 f32 rms_x + 128 f32 rms_w]
//         [64 f32 gate + 64 f32 up] [64 f32 mm_x] [v1 w 576B] [v2 w 544B]
//         [sm 13 f32 + sm 4 f32 + sm 1 f32]  (softmax gate, Stage 1f)
// stdout: [64 exp_out] [64 sin_out] [64 cos_out] [64 rope_inv_freq f64]
//         [128 rmsnorm_out] [64 silu_out] [4 matmul outs]
//         [13 sm13_out] [4 sm4_out] [1 sm1_out]
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .extern sys_write_all
        .extern sys_exit_group
        .extern fast_expf4
        .extern fast_sincosf
        .extern init_rope_freqs
        .extern rmsnorm
        .extern silu_mul
        .extern softmax
        .extern matmul_set_fp16
        .extern quantize_x_q8_0
        .extern matmul_q8_0_range
        .extern matmul_f32_range

        .global _start

        .equ    IN_TOTAL_BYTES, 3496    // 3424 + 52 sm13 + 16 sm4 + 4 sm1

// read_all(fd=0, buf=x20, len=x21) — raw SYS_read with EINTR retry
read_all:
        stp     x20, x21, [sp, #-32]!
        stp     x22, x30, [sp, #16]
        mov     x20, x0                 // buf
        mov     x21, x1                 // remaining
read_all.lp:
        cbz     x21, read_all.done
        mov     x0, #0                  // stdin
        mov     x1, x20
        mov     x2, x21
        mov     w8, #SYS_read           // 63
        svc     #0
        cmn     x0, #4                  // EINTR
        b.eq    read_all.lp
        cmp     x0, #0
        b.le    read_all.done
        add     x20, x20, x0
        sub     x21, x21, x0
        b       read_all.lp
read_all.done:
        ldp     x22, x30, [sp, #16]
        ldp     x20, x21, [sp], #32
        ret

_start:
        stp     x19, x30, [sp, #-48]!

        // Read full payload (incl. matmul weights — used in Stage 1d)
        adrp    x19, in_exp
        add     x19, x19, :lo12:in_exp
        mov     x0, x19
        mov     x1, #IN_TOTAL_BYTES
        bl      read_all

        // 1. fast_expf4 on 64 floats (16 iterations of 4)
        mov     x20, #0
tm.exp_lp:
        cmp     x20, #256               // bytes
        b.hs    tm.do_sincos
        ldr     q0, [x19, x20]
        bl      fast_expf4
        adrp    x21, out_exp
        add     x21, x21, :lo12:out_exp
        str     q0, [x21, x20]
        add     x20, x20, #16
        b       tm.exp_lp

        // 2. fast_sincosf on 64 floats
tm.do_sincos:
        mov     x20, #0
tm.sc_lp:
        cmp     x20, #64                // count
        b.hs    tm.do_rope
        add     x0, x19, #256           // in_sc @ +256B
        ldr     s0, [x0, x20, lsl #2]
        bl      fast_sincosf            // s0=sin, s1=cos
        adrp    x21, out_sin
        add     x21, x21, :lo12:out_sin
        str     s0, [x21, x20, lsl #2]
        adrp    x21, out_cos
        add     x21, x21, :lo12:out_cos
        str     s1, [x21, x20, lsl #2]
        add     x20, x20, #1
        b       tm.sc_lp

        // 3. init_rope_freqs(out_rope, 128, 1000000.0f)
tm.do_rope:
        adrp    x0, out_rope
        add     x0, x0, :lo12:out_rope
        mov     x1, #128
        adrp    x8, f_theta
        add     x8, x8, :lo12:f_theta
        ldr     s0, [x8]
        bl      init_rope_freqs

        // 4. rmsnorm(out_rms, in_rms_x, in_rms_w, 128, 1e-6f)
        adrp    x0, out_rms
        add     x0, x0, :lo12:out_rms
        add     x1, x19, #512           // in_rms_x @ +512B
        add     x2, x19, #1024          // in_rms_w @ +1024B
        mov     x3, #128
        adrp    x8, f_eps
        add     x8, x8, :lo12:f_eps
        ldr     s0, [x8]
        bl      rmsnorm

        // 5. silu_mul(in_gate, in_up, 64) — in-place on gate @ +1536B
        add     x0, x19, #1536          // in_gate
        add     x1, x19, #1792          // in_up
        mov     x2, #64
        bl      silu_mul

        // Write outputs to stdout
        mov     x0, #1
        adrp    x1, out_exp
        add     x1, x1, :lo12:out_exp
        mov     x2, #256
        bl      sys_write_all

        mov     x0, #1
        adrp    x1, out_sin
        add     x1, x1, :lo12:out_sin
        mov     x2, #256
        bl      sys_write_all

        mov     x0, #1
        adrp    x1, out_cos
        add     x1, x1, :lo12:out_cos
        mov     x2, #256
        bl      sys_write_all

        mov     x0, #1
        adrp    x1, out_rope
        add     x1, x1, :lo12:out_rope
        mov     x2, #512
        bl      sys_write_all

        mov     x0, #1
        adrp    x1, out_rms
        add     x1, x1, :lo12:out_rms
        mov     x2, #512
        bl      sys_write_all

        mov     x0, #1
        add     x1, x19, #1536          // in_gate after silu
        mov     x2, #256
        bl      sys_write_all

        // 6. quantize_x_q8_0(in_mm_x @+2048, 64)  [in-place -> q8_xq/q8_xs]
        add     x0, x19, #2048
        mov     x1, #64
        bl      quantize_x_q8_0

        // 7. FAST_Q8=1 (SDOT) matmul: v1 fp32 scales, v2 fp16 scales
        mov     x0, #0
        bl      matmul_set_fp16
        add     x0, x19, #2304                  // in_mm_w
        add     x1, x19, #2048                  // x (unused by Q8 path)
        adrp    x2, out_mm8_v1
        add     x2, x2, :lo12:out_mm8_v1
        mov     x3, #64
        mov     x4, #0
        mov     x5, #8
        bl      matmul_q8_0_range

        mov     x0, #1
        bl      matmul_set_fp16
        add     x0, x19, #2880                  // in_mm_w16
        add     x1, x19, #2048
        adrp    x2, out_mm8_v2
        add     x2, x2, :lo12:out_mm8_v2
        mov     x3, #64
        mov     x4, #0
        mov     x5, #8
        bl      matmul_q8_0_range

        // 8. FAST_Q8=0 (FP32 activations) matmul: v1 + v2
        mov     x0, #0
        bl      matmul_set_fp16
        add     x0, x19, #2304
        add     x1, x19, #2048
        adrp    x2, out_mm32_v1
        add     x2, x2, :lo12:out_mm32_v1
        mov     x3, #64
        mov     x4, #0
        mov     x5, #8
        bl      matmul_f32_range

        mov     x0, #1
        bl      matmul_set_fp16
        add     x0, x19, #2880
        add     x1, x19, #2048
        adrp    x2, out_mm32_v2
        add     x2, x2, :lo12:out_mm32_v2
        mov     x3, #64
        mov     x4, #0
        mov     x5, #8
        bl      matmul_f32_range

        // write matmul outputs (4 x 8 f32)
        mov     x0, #1
        adrp    x1, out_mm8_v1
        add     x1, x1, :lo12:out_mm8_v1
        mov     x2, #32
        bl      sys_write_all
        mov     x0, #1
        adrp    x1, out_mm8_v2
        add     x1, x1, :lo12:out_mm8_v2
        mov     x2, #32
        bl      sys_write_all
        mov     x0, #1
        adrp    x1, out_mm32_v1
        add     x1, x1, :lo12:out_mm32_v1
        mov     x2, #32
        bl      sys_write_all
        mov     x0, #1
        adrp    x1, out_mm32_v2
        add     x1, x1, :lo12:out_mm32_v2
        mov     x2, #32
        bl      sys_write_all

        // 9. softmax gate: n=13 (4-wide path + tail), n=4 (pure 4-wide),
        //    n=1 (single-element). In SM90's pos-0 path softmax sees n=1 only;
        //    these lengths force BOTH the vector and tail paths.
        add     x0, x19, #3424                  // in_sm13
        adrp    x1, out_sm13
        add     x1, x1, :lo12:out_sm13
        mov     x2, #13
        bl      sm_copy_run

        add     x0, x19, #3476                  // in_sm4
        adrp    x1, out_sm4
        add     x1, x1, :lo12:out_sm4
        mov     x2, #4
        bl      sm_copy_run

        add     x0, x19, #3492                  // in_sm1
        adrp    x1, out_sm1
        add     x1, x1, :lo12:out_sm1
        mov     x2, #1
        bl      sm_copy_run

        mov     x0, #1
        adrp    x1, out_sm13
        add     x1, x1, :lo12:out_sm13
        mov     x2, #52
        bl      sys_write_all
        mov     x0, #1
        adrp    x1, out_sm4
        add     x1, x1, :lo12:out_sm4
        mov     x2, #16
        bl      sys_write_all
        mov     x0, #1
        adrp    x1, out_sm1
        add     x1, x1, :lo12:out_sm1
        mov     x2, #4
        bl      sys_write_all

        mov     x0, #0
        bl      sys_exit_group

// sm_copy_run(src, dst, n): copy n floats src->dst then softmax(dst, n).
sm_copy_run:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     x20, x0                         // src
        mov     x21, x1                         // dst
        mov     x22, x2                         // n
        mov     x3, #0
sm_copy_run.cp_lp:
        cmp     x3, x22
        b.hs    sm_copy_run.call
        ldr     w4, [x20, x3, lsl #2]
        str     w4, [x21, x3, lsl #2]
        add     x3, x3, #1
        b       sm_copy_run.cp_lp
sm_copy_run.call:
        mov     x0, x21
        mov     x1, x22
        bl      softmax
        ldr     x22, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
        .bss
        .balign 16
in_exp:         .space 256
in_sc:          .space 256
in_rms_x:       .space 512
in_rms_w:       .space 512
in_gate:        .space 256
in_up:          .space 256
in_mm_x:        .space 256
in_mm_w:        .space 576
in_mm_w16:      .space 544
in_sm:          .space 72
out_exp:        .space 256
out_sin:        .space 256
out_cos:        .space 256
out_rope:       .space 512
out_rms:        .space 512
out_mm8_v1:     .space 32
out_mm8_v2:     .space 32
out_mm32_v1:    .space 32
out_mm32_v2:    .space 32
out_sm13:       .space 52
out_sm4:        .space 16
out_sm1:        .space 4

// ----------------------------------------------------------------------------
        .section .rodata
f_theta:        .float 1000000.0
f_eps:          .float 1.0e-6

        .section .note.GNU-stack,"",@progbits

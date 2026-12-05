// ============================================================================
// prof.s — reusable ARM64 phase profiler (kernel: CNTVCT_EL0).
//
// Data: g_prof_ticks[ctx][slot] (raw ticks), g_prof_calls[ctx][slot],
//       g_prof_last (armed timestamp), g_prof_ctx, g_prof_freq.
//
// Output (prof_dump):
//   stdout -> flamegraph folded lines:  "<ctx>;transformer_forward;<phase> <ns>"
//             plus "<ctx> <total-ns>" roots
//   stderr -> human CSV:  "# ctx,phase,ns,calls,ns_per_call"
//
// clobbers only x0-x17 (never x18-x30): safe to call at any phase boundary
// in engine code where callee-saved regs hold live state.
// ============================================================================
        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"
        .include "prof.s.inc"

        .global prof_init
        .global prof_lap
        .global prof_setctx
        .global prof_dump
        .global prof_enabled            // const 1; lets engines assert linkage

        .extern sys_write_all
        .extern write_u64

// phase names, NUL-terminated, in slot order
        .section .rodata
pname0:  .asciz "embed"
pname1:  .asciz "rope_cs"
pname2:  .asciz "in_norm"
pname3:  .asciz "qkv"
pname4:  .asciz "qk_norm"
pname5:  .asciz "rope"
pname6:  .asciz "kv_copy"
pname7:  .asciz "attention"
pname8:  .asciz "o_proj"
pname9:  .asciz "post_norm"
pname10: .asciz "gate_up"
pname11: .asciz "silu"
pname12: .asciz "down_proj"
pname13: .asciz "final_norm"
pname14: .asciz "lm_head"
pname15: .asciz "sample"
pname16: .asciz "slot16"
pname17: .asciz "slot17"
pname18: .asciz "slot18"
pname19: .asciz "slot19"
pname_tbl: .quad pname0, pname1, pname2, pname3, pname4, pname5, pname6, pname7
           .quad pname8, pname9, pname10, pname11, pname12, pname13, pname14, pname15
           .quad pname16, pname17, pname18, pname19
ctx_names: .asciz "prefill"
ctx_name2: .asciz "decode"
csv_hdr:   .asciz "# ctx,phase,ns,calls,ns_per_call\n"
        .equ    CSV_HDR_LEN, . - csv_hdr - 1        // 32 (was hard-coded 29: every capture lost "all\n", fusing the header with the first row)
nl_b:      .byte 10

        .text

// ----------------------------------------------------------------------------
// prof_init(): zero tables, capture CNTFRQ_EL0, arm timestamp.
// ----------------------------------------------------------------------------
        .type   prof_init, %function
prof_init:
        adrp    x8, g_prof_ticks
        add     x8, x8, :lo12:g_prof_ticks
        mov     x9, #0
prof_init.z:
        str     xzr, [x8, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, #(2 * PROF_SLOTS)           // ticks, both ctx
        b.lo    prof_init.z
        adrp    x9, g_prof_calls
        add     x9, x9, :lo12:g_prof_calls
        mov     x10, #0
prof_init.z2:
        str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #(2 * PROF_SLOTS)
        b.lo    prof_init.z2
        mrs     x10, cntfrq_el0
        adrp    x8, g_prof_freq
        add     x8, x8, :lo12:g_prof_freq
        str     x10, [x8]
        mrs     x10, cntvct_el0
        adrp    x8, g_prof_last
        add     x8, x8, :lo12:g_prof_last
        str     x10, [x8]
        adrp    x8, g_prof_ctx
        add     x8, x8, :lo12:g_prof_ctx
        str     wzr, [x8]
        ret
        .size   prof_init, . - prof_init

// ----------------------------------------------------------------------------
// prof_setctx(x0 = PROF_CTX_*)
// ----------------------------------------------------------------------------
        .type   prof_setctx, %function
prof_setctx:
        adrp    x8, g_prof_ctx
        add     x8, x8, :lo12:g_prof_ctx
        str     w0, [x8]
        ret
        .size   prof_setctx, . - prof_setctx

// ----------------------------------------------------------------------------
// prof_lap(x0 = slot): ticks since last lap -> slot[ctx], calls++, re-arm.
// clobbers x1-x4, x8, x9, x16, x17 only.
// ----------------------------------------------------------------------------
        .type   prof_lap, %function
prof_lap:
        adrp    x16, g_prof_last
        add     x16, x16, :lo12:g_prof_last
        mrs     x1, cntvct_el0
        ldr     x2, [x16]
        sub     x2, x1, x2                      // delta ticks
        str     x1, [x16]                       // re-arm
        adrp    x17, g_prof_ctx
        add     x17, x17, :lo12:g_prof_ctx
        ldr     w3, [x17]                       // ctx
        // offset = ctx * PROF_SLOTS + slot
        mov     x4, #PROF_SLOTS
        madd    x3, x3, x4, x0                  // x3 = slot index
        adrp    x8, g_prof_ticks
        add     x8, x8, :lo12:g_prof_ticks
        ldr     x9, [x8, x3, lsl #3]
        add     x9, x9, x2
        str     x9, [x8, x3, lsl #3]
        adrp    x8, g_prof_calls
        add     x8, x8, :lo12:g_prof_calls
        ldr     x9, [x8, x3, lsl #3]
        add     x9, x9, #1
        str     x9, [x8, x3, lsl #3]
        ret
        .size   prof_lap, . - prof_lap

// ----------------------------------------------------------------------------
// prof_dump(): ns = (ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq
//   stderr: CSV table. stdout: folded flamegraph lines.
// ----------------------------------------------------------------------------
        .type   prof_dump, %function
prof_dump:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]

        adrp    x19, g_prof_freq
        add     x19, x19, :lo12:g_prof_freq
        ldr     x19, [x19]                       // freq
        mov     x20, #0                          // ctx
prof_dump.ctx:
        cmp     x20, #2
        b.hs    prof_dump.done
        // CSV header once
        cmp     x20, #0
        b.ne    prof_dump.ctx_lp
        mov     x0, #2
        adrp    x1, csv_hdr
        add     x1, x1, :lo12:csv_hdr
        mov     x2, #CSV_HDR_LEN
        bl      sys_write_all
prof_dump.ctx_lp:
        mov     x21, #0                          // slot
prof_dump.slot:
        cmp     x21, #PROF_SLOTS
        b.hs    prof_dump.next_ctx
        mov     x3, x20
        mov     x4, #PROF_SLOTS
        madd    x3, x3, x4, x21                  // index
        adrp    x22, g_prof_ticks
        add     x22, x22, :lo12:g_prof_ticks
        ldr     x23, [x22, x3, lsl #3]           // ticks
        cbz     x23, prof_dump.skip              // unused slot: no output
        // ns = ticks * 1_000_000_000 / freq (64-bit overflow-safe)
        cbz     x19, prof_dump.ns_zero
        movz    x24, #0xCA00                    // 1e9 = 0x3B9ACA00
        movk    x24, #0x3B9A, lsl #16
        udiv    x8, x23, x19                    // q = ticks / freq
        msub    x9, x8, x19, x23                // r = ticks % freq
        mul     x25, x8, x24                    // q * 1e9
        mul     x9, x9, x24                     // r * 1e9
        udiv    x9, x9, x19                     // (r * 1e9) / freq
        add     x25, x25, x9                    // total ns
        b       prof_dump.ns_ok
prof_dump.ns_zero:
        mov     x25, #0
prof_dump.ns_ok:
        adrp    x22, g_prof_calls
        add     x22, x22, :lo12:g_prof_calls
        ldr     x26, [x22, x3, lsl #3]           // calls
        // stderr CSV: ctxname,phase,ns,calls,ns_per_call
        mov     x0, #2
        adrp    x1, ctx_names
        add     x1, x1, :lo12:ctx_names
        cmp     x20, #1
        b.ne    prof_dump.cn1
        adrp    x1, ctx_name2
        add     x1, x1, :lo12:ctx_name2
prof_dump.cn1:
        mov     x2, x20
        // length: prefill=7, decode=6 — hardcode via table
        adrp    x2, ctx_len_tbl
        add     x2, x2, :lo12:ctx_len_tbl
        ldrb    w2, [x2, x20]
        bl      sys_write_all
        mov     x0, #2
        adrp    x1, comma_b
        add     x1, x1, :lo12:comma_b
        mov     x2, #1
        bl      sys_write_all
        // phase name
        adrp    x1, pname_tbl
        add     x1, x1, :lo12:pname_tbl
        ldr     x1, [x1, x21, lsl #3]
        mov     x0, #2
        mov     x2, x21
        adrp    x2, pname_len_tbl
        add     x2, x2, :lo12:pname_len_tbl
        ldrb    w2, [x2, x21]
        bl      sys_write_all
        mov     x0, #2
        adrp    x1, comma_b
        add     x1, x1, :lo12:comma_b
        mov     x2, #1
        bl      sys_write_all
        mov     x0, #2
        mov     x1, x25
        bl      write_u64
        mov     x0, #2
        adrp    x1, comma_b
        add     x1, x1, :lo12:comma_b
        mov     x2, #1
        bl      sys_write_all
        mov     x0, #2
        mov     x1, x26
        bl      write_u64
        mov     x0, #2
        adrp    x1, comma_b
        add     x1, x1, :lo12:comma_b
        mov     x2, #1
        bl      sys_write_all
        // ns_per_call = ns / calls (calls >= 1 when ns > 0)
        cbz     x26, prof_dump.pcp1
        udiv    x1, x25, x26
        b       prof_dump.pcw
prof_dump.pcp1:
        mov     x1, #0
prof_dump.pcw:
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        adrp    x1, nl_b
        add     x1, x1, :lo12:nl_b
        mov     x2, #1
        bl      sys_write_all
        // stdout folded: "ctx;transformer_forward;phase ns"
        mov     x0, #1
        adrp    x1, ctx_names
        add     x1, x1, :lo12:ctx_names
        cmp     x20, #1
        b.ne    prof_dump.cn2
        adrp    x1, ctx_name2
        add     x1, x1, :lo12:ctx_name2
prof_dump.cn2:
        mov     x2, x20
        adrp    x2, ctx_len_tbl
        add     x2, x2, :lo12:ctx_len_tbl
        ldrb    w2, [x2, x20]
        bl      sys_write_all
        mov     x0, #1
        adrp    x1, stack_mid
        add     x1, x1, :lo12:stack_mid
        mov     x2, #21                          // strlen(";transformer_forward;")
        bl      sys_write_all
        adrp    x1, pname_tbl
        add     x1, x1, :lo12:pname_tbl
        ldr     x1, [x1, x21, lsl #3]
        mov     x0, #1
        adrp    x2, pname_len_tbl
        add     x2, x2, :lo12:pname_len_tbl
        ldrb    w2, [x2, x21]
        bl      sys_write_all
        mov     x0, #1
        adrp    x1, space_b
        add     x1, x1, :lo12:space_b
        mov     x2, #1
        bl      sys_write_all
        mov     x0, #1
        mov     x1, x25
        bl      write_u64
        mov     x0, #1
        adrp    x1, nl_b
        add     x1, x1, :lo12:nl_b
        mov     x2, #1
        bl      sys_write_all
prof_dump.skip:
        add     x21, x21, #1
        b       prof_dump.slot
prof_dump.next_ctx:
        add     x20, x20, #1
        b       prof_dump.ctx
prof_dump.done:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size   prof_dump, . - prof_dump

prof_enabled:   .quad 1

        .section .rodata
comma_b:        .byte 44
space_b:        .byte 32
stack_mid:      .asciz ";transformer_forward;"
ctx_len_tbl:    .byte 7, 6
pname_len_tbl:  .byte 5, 7, 7, 3, 7, 4, 7, 9, 6, 9, 7, 4, 9, 10, 7, 6, 6, 6, 6, 6

        .bss
        .balign 64
g_prof_ticks:   .space (2 * PROF_SLOTS * 8)
g_prof_calls:   .space (2 * PROF_SLOTS * 8)
g_prof_last:    .space 8
g_prof_freq:    .space 8
g_prof_ctx:     .space 8

        .section .note.GNU-stack,"",@progbits

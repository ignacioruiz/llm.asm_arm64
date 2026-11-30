// ============================================================================
// aarch64/test_stage1a.s — Stage 1a gate: loader-lite + tokenizer test.
//
// Usage: test_stage1a <model.asmbin>
//   1. opens + fstats + mmaps the .asmbin (read-only)
//   2. validates header magic/version, fills g_ctx (tokenizer pointers)
//   3. diag: vocab, ht_mask, pointer rels, b2t[Exp], str_len(prompt)
//   4. RAW encode of the default prompt   -> "RAW_TOKENS:..."
//   5. CHAT prompt (raw=0, think=0)       -> "PROMPT_TOKENS:..."
//
// PASS: PROMPT_TOKENS must equal the golden line in golden/pyref_default_prompt.txt
//
// ABI note burned in here the hard way: any value live across `bl` lives in
// x19-x28 (see PORTING.md §2). Caller-saved x0-x17 die on every call.
// ============================================================================
        .arch   armv8.2-a+dotprod+fp16
        .include "constants.s.inc"

        .extern sys_openat_ro
        .extern sys_close
        .extern sys_fstat
        .extern sys_mmap_file
        .extern sys_exit_group
        .extern sys_write_all
        .extern write_cstr
        .extern write_u64
        .extern str_len
        .extern tok_encode_bpe
        .extern tok_build_chat_prompt

        .global _start

        .text

_start:
        // argv: [sp]=argc, [sp+8]=argv[0], [sp+16]=argv[1]
        ldr     x9, [sp]
        ldr     x10, [sp, #16]
        cmp     x9, #2
        b.hs    .have_path
        mov     x0, #2
        adrp    x1, msg_usage
        add     x1, x1, :lo12:msg_usage
        bl      write_cstr
        mov     x0, #1
        bl      sys_exit_group
.have_path:
        stp     x19, x20, [sp, #-96]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        str     x30, [sp, #64]

        mov     x19, x10                // model path

        // fd = sys_openat_ro(path)
        mov     x0, x19
        bl      sys_openat_ro
        tbnz    x0, #63, .err_open
        mov     x20, x0                 // fd

        // sys_fstat(fd, statbuf) -> size
        mov     x0, x20
        adrp    x1, statbuf
        add     x1, x1, :lo12:statbuf
        bl      sys_fstat
        tbnz    x0, #63, .err_stat
        adrp    x9, statbuf
        add     x9, x9, :lo12:statbuf
        ldr     x21, [x9, #STAT_ST_SIZE]
        cbz     x21, .err_stat

        // base = sys_mmap_file(size, fd); close(fd)
        mov     x0, x21
        mov     x1, x20
        bl      sys_mmap_file
        tbnz    x0, #63, .err_mmap
        mov     x22, x0                 // mmap base
        mov     x0, x20
        bl      sys_close

        // --- header validation ---
        ldr     w9, [x22, #HDR_MAGIC]
        ldr     w10, =ASMBIN_MAGIC
        cmp     w9, w10
        b.ne    .err_hdr
        ldr     w9, [x22, #HDR_VERSION]
        cmp     w9, #ASMBIN_VERSION
        b.eq    .ver_ok
        cmp     w9, #ASMBIN_VERSION_V2
        b.ne    .err_hdr
.ver_ok:
        // --- fill g_ctx (tokenizer subset) ---
        adrp    x23, g_ctx
        add     x23, x23, :lo12:g_ctx
        str     x22, [x23, #CTX_MMAP_BASE]
        str     x21, [x23, #CTX_MMAP_SIZE]

        ldr     w9, [x22, #HDR_VOCAB_SIZE]
        str     x9, [x23, #CTX_VOCAB_SIZE]
        ldr     w9, [x22, #HDR_HT_MASK]
        str     x9, [x23, #CTX_HT_MASK]

        ldr     x9, [x22, #HDR_OFF_TOKENIZER]
        add     x9, x9, x22             // tok_base
        ldr     x10, [x9, #TOKH_OFF_B2T]
        add     x10, x10, x9
        str     x10, [x23, #CTX_B2T_PTR]
        ldr     x10, [x9, #TOKH_OFF_OFFSETS]
        add     x10, x10, x9
        str     x10, [x23, #CTX_TOK_OFFS_PTR]
        ldr     x10, [x9, #TOKH_OFF_BYTES]
        add     x10, x10, x9
        str     x10, [x23, #CTX_TOK_BYTES_PTR]
        ldr     x10, [x9, #TOKH_OFF_HT]
        add     x10, x10, x9
        str     x10, [x23, #CTX_HT_PTR]

        // --- diag line 1: vocab, ht_mask, pointer rels ---
        mov     x0, #2
        adrp    x1, msg_dbg1
        add     x1, x1, :lo12:msg_dbg1
        bl      write_cstr
        ldr     x1, [x23, #CTX_VOCAB_SIZE]
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_dbg2
        add     x1, x1, :lo12:msg_dbg2
        bl      write_cstr
        ldr     x1, [x23, #CTX_HT_MASK]
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_dbg3
        add     x1, x1, :lo12:msg_dbg3
        bl      write_cstr
        ldr     x9, [x23, #CTX_B2T_PTR]
        sub     x1, x9, x22
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_dbg4
        add     x1, x1, :lo12:msg_dbg4
        bl      write_cstr
        ldr     x9, [x23, #CTX_HT_PTR]
        sub     x1, x9, x22
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_nl
        add     x1, x1, :lo12:msg_nl
        bl      write_cstr

        // --- diag line 2: b2t[Exp] ---
        ldr     x25, [x23, #CTX_B2T_PTR]
        adrp    x26, msg_prompt
        add     x26, x26, :lo12:msg_prompt
        mov     x0, #2
        adrp    x1, msg_dbg5
        add     x1, x1, :lo12:msg_dbg5
        bl      write_cstr
        mov     x27, #0
.diag_b2t_lp:
        cmp     x27, #3
        b.hs    .diag_b2t_done
        ldrb    w11, [x26, x27]
        ldr     w1, [x25, x11, lsl #2]
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_comma
        add     x1, x1, :lo12:msg_comma
        bl      write_cstr
        add     x27, x27, #1
        b       .diag_b2t_lp
.diag_b2t_done:
        mov     x0, #2
        adrp    x1, msg_nl
        add     x1, x1, :lo12:msg_nl
        bl      write_cstr

        // --- DBG: str_len(msg_prompt) ---
        mov     x0, x26
        bl      str_len
        mov     x20, x0                 // len (callee-saved)
        mov     x0, #2
        adrp    x1, msg_dbg6
        add     x1, x1, :lo12:msg_dbg6
        bl      write_cstr
        mov     x1, x20
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_nl
        add     x1, x1, :lo12:msg_nl
        bl      write_cstr

        // --- RAW encode bisect: RAW_TOKENS:<ids> ---
        mov     x0, x26                 // prompt
        mov     x1, x20                 // len
        adrp    x2, out_toks
        add     x2, x2, :lo12:out_toks
        mov     x3, #MAX_PROMPT_TOKENS
        bl      tok_encode_bpe
        mov     x20, x0                 // n_raw -> print_ids arg register
        adrp    x19, out_toks
        add     x19, x19, :lo12:out_toks
        adrp    x21, msg_raw
        add     x21, x21, :lo12:msg_raw
        bl      print_ids

        // --- CHAT prompt (raw=0, think=0): PROMPT_TOKENS:<ids> ---
        mov     x0, x26
        adrp    x1, out_toks2
        add     x1, x1, :lo12:out_toks2
        mov     x2, #MAX_PROMPT_TOKENS
        mov     w3, #0                  // raw_mode
        mov     w4, #0                  // think_mode
        bl      tok_build_chat_prompt
        mov     x20, x0                 // n_chat -> print_ids arg register
        cbz     x20, .err_encode
        adrp    x19, out_toks2
        add     x19, x19, :lo12:out_toks2
        adrp    x21, msg_pt
        add     x21, x21, :lo12:msg_pt
        bl      print_ids

        // success
        mov     x0, #0
        bl      sys_exit_group

// ----------------------------------------------------------------------------
// print_ids(x19=base, x20=n, x21=prefix string) — prints "prefix:id,id,\n" to fd 2
// ----------------------------------------------------------------------------
print_ids:
        stp     x19, x30, [sp, #-64]!
        stp     x25, x26, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x22, x20                // n
        mov     x26, x19                // base
        mov     x0, #2
        mov     x1, x21
        bl      write_cstr
        mov     x25, #0
print_ids.lp:
        cmp     x25, x22
        b.hs    print_ids.done
        ldr     w1, [x26, x25, lsl #2]
        mov     x0, #2
        bl      write_u64
        add     x11, x25, #1
        cmp     x11, x22
        b.hs    print_ids.noc
        mov     x0, #2
        adrp    x1, msg_comma
        add     x1, x1, :lo12:msg_comma
        bl      write_cstr
print_ids.noc:
        mov     x25, x11
        b       print_ids.lp
print_ids.done:
        mov     x0, #2
        adrp    x1, msg_nl
        add     x1, x1, :lo12:msg_nl
        bl      write_cstr
        ldp     x21, x22, [sp, #32]
        ldp     x25, x26, [sp, #16]
        ldp     x19, x30, [sp], #64
        ret

.err_open:
        mov     x0, #2
        adrp    x1, msg_err_open
        add     x1, x1, :lo12:msg_err_open
        bl      write_cstr
        mov     x0, #1
        bl      sys_exit_group
.err_stat:
        mov     x0, #2
        adrp    x1, msg_err_stat
        add     x1, x1, :lo12:msg_err_stat
        bl      write_cstr
        mov     x0, #1
        bl      sys_exit_group
.err_mmap:
        mov     x0, #2
        adrp    x1, msg_err_mmap
        add     x1, x1, :lo12:msg_err_mmap
        bl      write_cstr
        mov     x0, #1
        bl      sys_exit_group
.err_hdr:
        mov     x0, #2
        adrp    x1, msg_err_hdr
        add     x1, x1, :lo12:msg_err_hdr
        bl      write_cstr
        mov     x0, #1
        bl      sys_exit_group
.err_encode:
        mov     x0, #2
        adrp    x1, msg_err_encode
        add     x1, x1, :lo12:msg_err_encode
        bl      write_cstr
        mov     x0, #1
        bl      sys_exit_group

// ----------------------------------------------------------------------------
        .section .rodata
msg_usage:      .asciz "usage: test_stage1a <model.asmbin>\n"
msg_dbg1:       .asciz "DBG vocab="
msg_dbg2:       .asciz " ht_mask="
msg_dbg3:       .asciz " b2t_rel="
msg_dbg4:       .asciz " ht_rel="
msg_dbg5:       .asciz "DBG b2t[Exp]="
msg_dbg6:       .asciz "DBG slen="
msg_raw:        .asciz "RAW_TOKENS:"
msg_pt:         .asciz "PROMPT_TOKENS:"
msg_comma:      .asciz ","
msg_nl:         .asciz "\n"
msg_prompt:     .asciz "Explain how a CPU cache works in 3 concise sentences."
msg_err_open:   .asciz "FAIL: open model\n"
msg_err_stat:   .asciz "FAIL: fstat model\n"
msg_err_mmap:   .asciz "FAIL: mmap model\n"
msg_err_hdr:    .asciz "FAIL: bad header\n"
msg_err_encode: .asciz "FAIL: empty encode\n"

// ----------------------------------------------------------------------------
        .bss
        .balign 8
        .global g_ctx
g_ctx:          .space CTX_SIZE         // 384 — defined here; tokenizer.s externs it
statbuf:        .space 128              // arm64 struct stat
out_toks:       .space MAX_PROMPT_TOKENS * 4
out_toks2:      .space MAX_PROMPT_TOKENS * 4

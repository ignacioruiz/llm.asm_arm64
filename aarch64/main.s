// ============================================================================
// aarch64/main.s — Linux ELF entrypoint (_start), CLI & generation loop.
// Port of 01-qwen3-inference/main.asm. Hardening (M3): opt_max_tok is clamped
// to MAX_GEN_TOKENS; opt_ctx_len to MAX_PROMPT_TOKENS*2 (defense vs absurd CLI).
// ============================================================================
        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"
        .include "prof.s.inc"

        .extern g_ctx
        .extern g_page_size
        .extern g_hwcap
        .extern g_hwcap2
        .extern read_stdin_line
        .extern sys_openat_wr
        .extern sys_close
        .extern sys_write_all
        .extern sys_clock_ns
        .extern sys_exit_group
        .extern sys_usable_cpus
        .extern sys_numa_interleave
        .extern str_len
        .extern str_eq
        .extern parse_u64
        .extern parse_f32
        .extern write_cstr
        .extern write_u64
        .extern write_f64_2dp
        .extern argmax_f32
        .extern sample_top_p
        .extern tp_init
        .extern matmul_set_fast
        .extern matmul_set_i8mm
        .extern tp_shutdown
        .extern tok_build_chat_prompt
        .extern tok_write_stdout
        .extern model_init
        .extern model_prepare_fast
        .extern model_free
        .extern transformer_forward
        .extern transformer_prefill

        .text

        .macro ldr_const reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        ldr     \reg, [\reg]
        .endm

        // adr_reg = address-of (for mutable .bss variables — ldr_const would
        // load their CONTENT and a store through it would fault at address 0!)
        .macro adr_reg reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        .endm

        .global _start
        .type   _start, %function

_start:
        ldr     x20, [sp]                       // argc
        add     x21, sp, #8                     // argv
        stp     x29, x30, [sp, #-16]!

        // Walk envp -> auxv: capture AT_PAGESZ, AT_HWCAP, AT_HWCAP2
        add     x8, x20, #1
        add     x8, x21, x8, lsl #3             // envp = argv + (argc + 1) * 8
main.env_lp:
        ldr     x9, [x8], #8
        cbnz    x9, main.env_lp
main.auxv_lp:
        ldp     x9, x10, [x8], #16
        cbz     x9, main.auxv_done              // AT_NULL (0)
        cmp     x9, #AT_PAGESZ
        b.ne    main.auxv_chk_hwcap
        cbz     x10, main.auxv_lp
        adr_reg x11, g_page_size
        str     x10, [x11]
        b       main.auxv_lp
main.auxv_chk_hwcap:
        cmp     x9, #AT_HWCAP
        b.ne    main.auxv_chk_hwcap2
        adr_reg x11, g_hwcap
        str     x10, [x11]
        b       main.auxv_lp
main.auxv_chk_hwcap2:
        cmp     x9, #AT_HWCAP2
        b.ne    main.auxv_lp
        adr_reg x11, g_hwcap2
        str     x10, [x11]
        b       main.auxv_lp
main.auxv_done:
        adr_reg x11, g_hwcap
        ldr     x10, [x11]
        tbz     x10, #20, main.err_cpu          // HWCAP_ASIMDDP (0x100000)
.ifndef A64_PORTABLE
        tbz     x10, #8, main.err_cpu           // HWCAP_ATOMICS (0x100)
.endif

        // defaults
        adrp    x8, opt_model
        add     x8, x8, :lo12:opt_model
        str     xzr, [x8]
        adrp    x9, def_prompt
        add     x9, x9, :lo12:def_prompt
        adrp    x8, opt_prompt
        add     x8, x8, :lo12:opt_prompt
        str     x9, [x8]
        adr_reg  x10, opt_max_tok
        mov     x11, #128
        str     x11, [x10]
        bl      sys_usable_cpus
        cmp     x0, #1
        b.hs    main.def_thr_max
        mov     x0, #1
main.def_thr_max:
        cmp     x0, #32
        b.ls    main.def_thr_store
        mov     x0, #32
main.def_thr_store:
        adr_reg  x10, opt_threads
        str     x0, [x10]
        adr_reg  x10, opt_ctx_len
        mov     x11, #2048
        str     x11, [x10]
        adr_reg  x10, opt_think
        str     wzr, [x10]
        adr_reg  x10, opt_raw
        str     wzr, [x10]
        adr_reg  x10, opt_fast
        str     wzr, [x10]
        adr_reg  x10, opt_no_i8mm
        str     wzr, [x10]
        adr_reg  x10, opt_chat
        str     wzr, [x10]
        adr_reg  x10, opt_has_prompt
        str     wzr, [x10]
        adr_reg  x10, opt_print_toks
        str     wzr, [x10]
        adr_reg  x10, g_chat_pos
        str     xzr, [x10]
        adr_reg  x10, opt_tokens_csv
        str     xzr, [x10]
        adr_reg  x10, opt_dump_logits
        str     xzr, [x10]
        adr_reg  x10, opt_temp
        str     wzr, [x10]                      // 0.0f = greedy
        adr_reg  x10, opt_topp
        mov     w11, #0x3333                    // 0.95f = 0x3F733333
        movk    w11, #0x3F73, lsl #16
        str     w11, [x10]
        adr_reg  x10, opt_rng
        mov     x11, #42
        str     x11, [x10]

        mov     x19, #1                         // i = 1
main.arg_lp:
        cmp     x19, x20
        b.hs    main.args_done
        ldr     x22, [x21, x19, lsl #3]         // arg = argv[i]
        cbz     x22, main.arg_next

        // -m <path>
        mov     x0, x22
        adrp    x1, flg_m
        add     x1, x1, :lo12:flg_m
        bl      str_eq
        cbz     x0, main.chk_p
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x9, [x21, x19, lsl #3]
        adrp    x8, opt_model
        add     x8, x8, :lo12:opt_model
        str     x9, [x8]
        b       main.arg_next

main.chk_p:
        mov     x0, x22
        adrp    x1, flg_p
        add     x1, x1, :lo12:flg_p
        bl      str_eq
        cbz     x0, main.chk_n
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x9, [x21, x19, lsl #3]
        adrp    x8, opt_prompt
        add     x8, x8, :lo12:opt_prompt
        str     x9, [x8]
        adrp    x8, opt_has_prompt
        add     x8, x8, :lo12:opt_has_prompt
        mov     w10, #1
        str     w10, [x8]
        b       main.arg_next

main.chk_n:
        mov     x0, x22
        adrp    x1, flg_n
        add     x1, x1, :lo12:flg_n
        bl      str_eq
        cbz     x0, main.chk_t
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x0, [x21, x19, lsl #3]
        bl      parse_u64
        // hardening M3: clamp max_tok to MAX_GEN_TOKENS
        adr_reg  x8, opt_max_tok
        ldr     x9, =MAX_GEN_TOKENS
        cmp     x0, x9
        b.ls    main.chk_n_store
        mov     x0, x9
main.chk_n_store:
        str     x0, [x8]
        b       main.arg_next

main.chk_t:
        mov     x0, x22
        adrp    x1, flg_t
        add     x1, x1, :lo12:flg_t
        bl      str_eq
        cbz     x0, main.chk_c
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x0, [x21, x19, lsl #3]
        bl      parse_u64
        adr_reg  x8, opt_threads
        str     x0, [x8]
        b       main.arg_next

main.chk_c:
        mov     x0, x22
        adrp    x1, flg_c
        add     x1, x1, :lo12:flg_c
        bl      str_eq
        cbz     x0, main.chk_think
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x0, [x21, x19, lsl #3]
        bl      parse_u64
        cbnz    x0, main.chk_c_max
        mov     x0, #1
main.chk_c_max:
        mov     x9, #(MAX_PROMPT_TOKENS * 2)
        cmp     x0, x9
        b.ls    main.chk_c_store
        mov     x0, x9
main.chk_c_store:
        adr_reg  x8, opt_ctx_len
        str     x0, [x8]
        b       main.arg_next

main.chk_think:
        mov     x0, x22
        adrp    x1, flg_think
        add     x1, x1, :lo12:flg_think
        bl      str_eq
        cbz     x0, main.chk_raw
        adr_reg  x8, opt_think
        mov     w9, #1
        str     w9, [x8]
        b       main.arg_next

main.chk_raw:
        mov     x0, x22
        adrp    x1, flg_raw
        add     x1, x1, :lo12:flg_raw
        bl      str_eq
        cbz     x0, main.chk_fast
        adr_reg  x8, opt_raw
        mov     w9, #1
        str     w9, [x8]
        b       main.arg_next

main.chk_fast:
        mov     x0, x22
        adrp    x1, flg_fast
        add     x1, x1, :lo12:flg_fast
        bl      str_eq
        cbz     x0, main.chk_no_i8mm
        adr_reg  x8, opt_fast
        mov     w9, #1
        str     w9, [x8]
        b       main.arg_next

main.chk_no_i8mm:
        mov     x0, x22
        adrp    x1, flg_no_i8mm
        add     x1, x1, :lo12:flg_no_i8mm
        bl      str_eq
        cbz     x0, main.chk_tokens
        adr_reg  x8, opt_no_i8mm
        mov     w9, #1
        str     w9, [x8]
        b       main.arg_next

main.chk_tokens:
        mov     x0, x22
        adrp    x1, flg_tokens
        add     x1, x1, :lo12:flg_tokens
        bl      str_eq
        cbz     x0, main.chk_temp
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x9, [x21, x19, lsl #3]
        adrp    x8, opt_tokens_csv
        add     x8, x8, :lo12:opt_tokens_csv
        str     x9, [x8]
        b       main.arg_next

main.chk_temp:
        mov     x0, x22
        adrp    x1, flg_temp
        add     x1, x1, :lo12:flg_temp
        bl      str_eq
        cbz     x0, main.chk_topp
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x0, [x21, x19, lsl #3]
        bl      parse_f32
        adr_reg  x8, opt_temp
        str     s0, [x8]
        b       main.arg_next

main.chk_topp:
        mov     x0, x22
        adrp    x1, flg_topp
        add     x1, x1, :lo12:flg_topp
        bl      str_eq
        cbz     x0, main.chk_seed
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x0, [x21, x19, lsl #3]
        bl      parse_f32
        adr_reg  x8, opt_topp
        str     s0, [x8]
        b       main.arg_next

main.chk_seed:
        mov     x0, x22
        adrp    x1, flg_seed
        add     x1, x1, :lo12:flg_seed
        bl      str_eq
        cbz     x0, main.chk_dump
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x0, [x21, x19, lsl #3]
        bl      parse_u64
        cbnz    x0, main.store_seed
        mov     x0, #1                          // xorshift64* state non-zero
main.store_seed:
        adr_reg  x8, opt_rng
        str     x0, [x8]
        b       main.arg_next

main.chk_dump:
        mov     x0, x22
        adrp    x1, flg_dump
        add     x1, x1, :lo12:flg_dump
        bl      str_eq
        cbz     x0, main.chk_ptoks
        add     x19, x19, #1
        cmp     x19, x20
        b.hs    main.usage
        ldr     x9, [x21, x19, lsl #3]
        adrp    x8, opt_dump_logits
        add     x8, x8, :lo12:opt_dump_logits
        str     x9, [x8]
        b       main.arg_next

main.chk_ptoks:
        mov     x0, x22
        adrp    x1, flg_ptoks
        add     x1, x1, :lo12:flg_ptoks
        bl      str_eq
        cbz     x0, main.chk_chat
        adr_reg  x8, opt_print_toks
        mov     w9, #1
        str     w9, [x8]
        b       main.arg_next

main.chk_chat:
        mov     x0, x22
        adrp    x1, flg_chat
        add     x1, x1, :lo12:flg_chat
        bl      str_eq
        cbz     x0, main.chk_help
        adr_reg  x8, opt_chat
        mov     w9, #1
        str     w9, [x8]
        b       main.arg_next

main.chk_help:
        mov     x0, x22
        adrp    x1, flg_h
        add     x1, x1, :lo12:flg_h
        bl      str_eq
        cbnz    x0, main.usage
        mov     x0, x22
        adrp    x1, flg_help
        add     x1, x1, :lo12:flg_help
        bl      str_eq
        cbnz    x0, main.usage

main.arg_next:
        add     x19, x19, #1
        b       main.arg_lp

main.args_done:
        adrp    x8, opt_model
        add     x8, x8, :lo12:opt_model
        ldr     x0, [x8]
        cbz     x0, main.usage

        adr_reg  x8, opt_threads
        ldr     x8, [x8]
        cmp     x8, #3
        b.lo    main.skip_numa
        bl      sys_numa_interleave
main.skip_numa:
        adr_reg  x8, opt_model
        ldr     x0, [x8]
        adr_reg  x8, opt_ctx_len
        ldr     x1, [x8]
        bl      model_init
        adr_reg  x9, g_model_err
        str     x0, [x9]                        // stash failure code
        tbnz    x0, #63, main.err_model

        adr_reg  x8, opt_threads
        ldr     x0, [x8]
        bl      tp_init
        adr_reg  x8, opt_threads
        str     x0, [x8]
        adr_reg  x8, opt_fast
        ldr     w0, [x8]
        bl      matmul_set_fast               // 0 = bit-exact (default), 1 = llama-style acc
        adr_reg  x8, g_hwcap2
        ldr     x9, [x8]
        tst     x9, #HWCAP2_I8MM                // bit 13 (0x2000)
        cset    x0, ne
        adr_reg  x8, opt_no_i8mm
        ldr     w9, [x8]
        cbz     w9, main.set_i8mm
        mov     x0, #0
main.set_i8mm:
        bl      matmul_set_i8mm
        adr_reg  x8, opt_fast
        ldr     w9, [x8]
        cbz     w9, main.after_prepare_fast
        bl      model_prepare_fast
        tbz     x0, #63, main.after_prepare_fast
        adr_reg  x9, g_model_err
        str     x0, [x9]
        bl      tp_shutdown
        bl      model_free
        b       main.err_model
main.after_prepare_fast:
        PROF_INIT

        // single-shot vs chat
        adr_reg  x8, opt_chat
        ldr     w9, [x8]
        cbnz    w9, main.enter_chat

        adr_reg  x8, opt_tokens_csv
        ldr     x9, [x8]
        cbnz    x9, main.parse_csv

        adr_reg  x8, opt_prompt
        ldr     x0, [x8]
        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx
        ldr     x1, [x25, #CTX_BUF_PROMPT]
        mov     x2, #MAX_PROMPT_TOKENS
        adr_reg  x8, opt_raw
        ldr     w3, [x8]
        adr_reg  x8, opt_think
        ldr     w4, [x8]
        bl      tok_build_chat_prompt
        tbnz    x0, #63, main.err_tok_too_long
        mov     x20, x0                         // n_prompt
        b       main.have_prompt

main.parse_csv:
        mov     x22, x9                         // csv ptr
        adrp    x23, g_ctx
        add     x23, x23, :lo12:g_ctx
        ldr     x23, [x23, #CTX_BUF_PROMPT]
        mov     x20, #0                         // count
main.csv_lp:
        ldrb    w8, [x22]
        cbz     w8, main.have_prompt
        cmp     x20, #MAX_PROMPT_TOKENS
        b.hs    main.have_prompt
        mov     x9, #0
main.csv_num:
        ldrb    w10, [x22]
        sub     w10, w10, #48
        cmp     w10, #9
        b.hi    main.csv_sep
        mov     x11, #10
        mul     x9, x9, x11
        add     x9, x9, x10
        add     x22, x22, #1
        b       main.csv_num
main.csv_sep:
        str     w9, [x23, x20, lsl #2]
        add     x20, x20, #1
        ldrb    w8, [x22]
        cmp     w8, #44                         // ','
        b.ne    main.csv_chk_end
        add     x22, x22, #1
        b       main.csv_lp
main.csv_chk_end:
        ldrb    w8, [x22]
        cbz     w8, main.have_prompt
        add     x22, x22, #1
        b       main.csv_lp

main.have_prompt:
        cbz     x20, main.err_prompt
        mov     x0, x20
        bl      run_tokens
        b       main.shutdown

// ======================= chat mode (KV-cache multi-turn) ==================
main.enter_chat:
        mov     x0, #2
        adrp    x1, msg_chat_help
        add     x1, x1, :lo12:msg_chat_help
        bl      write_cstr
        adr_reg  x8, opt_has_prompt
        ldr     w9, [x8]
        cbz     w9, main.chat_loop
        adr_reg  x8, opt_prompt
        ldr     x0, [x8]
        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx
        ldr     x1, [x25, #CTX_BUF_PROMPT]
        mov     x2, #MAX_PROMPT_TOKENS
        adr_reg  x8, opt_raw
        ldr     w3, [x8]
        adr_reg  x8, opt_think
        ldr     w4, [x8]
        bl      tok_build_chat_prompt
        tbnz    x0, #63, main.chat_tok_too_long
        cbz     x0, main.chat_loop
        bl      run_tokens

main.chat_loop:
        mov     x0, #2
        adrp    x1, msg_chat_prompt
        add     x1, x1, :lo12:msg_chat_prompt
        bl      write_cstr
        adrp    x0, g_line_buf
        add     x0, x0, :lo12:g_line_buf
        mov     x1, #4096
        bl      read_stdin_line
        tbnz    x0, #63, main.shutdown          // EOF
        adrp    x22, g_line_buf
        add     x22, x22, :lo12:g_line_buf
        // trim leading spaces/tabs
main.trim_lead:
        ldrb    w8, [x22]
        cmp     w8, #32
        b.eq    main.adv_lead
        cmp     w8, #9
        b.eq    main.adv_lead
        b       main.trim_tail
main.adv_lead:
        add     x22, x22, #1
        b       main.trim_lead
main.trim_tail:
        mov     x0, x22
        bl      str_len
        cbz     x0, main.chat_loop              // empty line
        add     x9, x22, x0
        sub     x9, x9, #1
main.tt_lp:
        cmp     x9, x22
        b.lo    main.chk_cmd_quit
        ldrb    w8, [x9]
        cmp     w8, #32
        b.eq    main.tt_chop
        cmp     w8, #9
        b.eq    main.tt_chop
        b       main.chk_cmd_quit
main.tt_chop:
        strb    wzr, [x9]
        sub     x9, x9, #1
        b       main.tt_lp

main.chk_cmd_quit:
        mov     x0, x22
        adrp    x1, cmd_quit
        add     x1, x1, :lo12:cmd_quit
        bl      str_eq
        cbnz    x0, main.shutdown
        mov     x0, x22
        adrp    x1, cmd_exit_slash
        add     x1, x1, :lo12:cmd_exit_slash
        bl      str_eq
        cbnz    x0, main.shutdown
        mov     x0, x22
        adrp    x1, cmd_exit
        add     x1, x1, :lo12:cmd_exit
        bl      str_eq
        cbnz    x0, main.shutdown
        mov     x0, x22
        adrp    x1, cmd_clear
        add     x1, x1, :lo12:cmd_clear
        bl      str_eq
        cbnz    x0, main.do_clear
        mov     x0, x22
        adrp    x1, cmd_new
        add     x1, x1, :lo12:cmd_new
        bl      str_eq
        cbnz    x0, main.do_clear
        mov     x0, x22
        adrp    x1, cmd_reset
        add     x1, x1, :lo12:cmd_reset
        bl      str_eq
        cbnz    x0, main.do_clear
        mov     x0, x22
        adrp    x1, cmd_think
        add     x1, x1, :lo12:cmd_think
        bl      str_eq
        cbz     x0, main.chk_cmd_nothink
        adr_reg  x8, opt_think
        mov     w9, #1
        str     w9, [x8]
        mov     x0, #2
        adrp    x1, msg_think_on
        add     x1, x1, :lo12:msg_think_on
        bl      write_cstr
        b       main.chat_loop
main.chk_cmd_nothink:
        mov     x0, x22
        adrp    x1, cmd_nothink
        add     x1, x1, :lo12:cmd_nothink
        bl      str_eq
        cbz     x0, main.chat_infer
        adr_reg  x8, opt_think
        str     wzr, [x8]
        mov     x0, #2
        adrp    x1, msg_think_off
        add     x1, x1, :lo12:msg_think_off
        bl      write_cstr
        b       main.chat_loop
main.do_clear:
        adr_reg  x8, g_chat_pos
        str     xzr, [x8]
        mov     x0, #2
        adrp    x1, msg_chat_cleared
        add     x1, x1, :lo12:msg_chat_cleared
        bl      write_cstr
        mov     x0, #2
        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx
        ldr     x1, [x25, #CTX_MAX_SEQ]
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_close_nl
        add     x1, x1, :lo12:msg_close_nl
        bl      write_cstr
        b       main.chat_loop

main.chat_infer:
        mov     x0, x22
        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx
        ldr     x1, [x25, #CTX_BUF_PROMPT]
        mov     x2, #MAX_PROMPT_TOKENS
        adr_reg  x8, opt_raw
        ldr     w3, [x8]
        adr_reg  x8, opt_think
        ldr     w4, [x8]
        bl      tok_build_chat_prompt
        tbnz    x0, #63, main.chat_tok_too_long
        cbz     x0, main.chat_loop
        bl      run_tokens
        b       main.chat_loop

main.shutdown:
        PROF_DUMP
        bl      tp_shutdown
        bl      model_free
        mov     x0, #0
        bl      sys_exit_group

main.usage:
        mov     x0, #2
        adrp    x1, msg_usage
        add     x1, x1, :lo12:msg_usage
        bl      write_cstr
        mov     x0, #1
        bl      sys_exit_group

main.err_model:
        mov     x0, #2
        adrp    x1, msg_err_model
        add     x1, x1, :lo12:msg_err_model
        bl      write_cstr
        adr_reg  x8, g_model_err
        ldr     x9, [x8]
        cmn     x9, #1
        b.eq    main.err_m1
        cmn     x9, #2
        b.eq    main.err_m2
        cmn     x9, #3
        b.eq    main.err_m3
        cmn     x9, #4
        b.eq    main.err_m4
        adrp    x1, msg_err_m_unk
        add     x1, x1, :lo12:msg_err_m_unk
        b       main.err_m_print
main.err_m1:
        adrp    x1, msg_err_m1
        add     x1, x1, :lo12:msg_err_m1
        b       main.err_m_print
main.err_m2:
        adrp    x1, msg_err_m2
        add     x1, x1, :lo12:msg_err_m2
        b       main.err_m_print
main.err_m3:
        adrp    x1, msg_err_m3
        add     x1, x1, :lo12:msg_err_m3
        b       main.err_m_print
main.err_m4:
        adrp    x1, msg_err_m4
        add     x1, x1, :lo12:msg_err_m4
main.err_m_print:
        mov     x0, #2
        bl      write_cstr
        mov     x0, #2
        bl      sys_exit_group

main.err_prompt:
        mov     x0, #2
        adrp    x1, msg_err_prompt
        add     x1, x1, :lo12:msg_err_prompt
        bl      write_cstr
        mov     x0, #3
        bl      sys_exit_group

main.err_cpu:
        mov     x0, #2
        adrp    x1, msg_err_cpu
        add     x1, x1, :lo12:msg_err_cpu
        bl      write_cstr
        mov     x0, #4
        bl      sys_exit_group

main.err_tok_too_long:
        mov     x0, #2
        adrp    x1, msg_err_tok_too_long
        add     x1, x1, :lo12:msg_err_tok_too_long
        bl      write_cstr
        mov     x0, #3
        bl      sys_exit_group

main.chat_tok_too_long:
        mov     x0, #2
        adrp    x1, msg_err_tok_too_long
        add     x1, x1, :lo12:msg_err_tok_too_long
        bl      write_cstr
        b       main.chat_loop
        .size   _start, . - _start

// ============================================================================
// void run_tokens(uint64 n_prompt)   x0
// ============================================================================
        .type   run_tokens, %function
run_tokens:
        stp     x29, x30, [sp, #-80]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]

        mov     x20, x0                         // n_prompt
        adrp    x25, g_ctx
        add     x25, x25, :lo12:g_ctx
        mov     x26, #0                         // last_tok_unfed

        // chat-mode KV bounds check
        adr_reg  x8, opt_chat
        ldr     w9, [x8]
        cbz     w9, run_tokens.ctx_ok
        adr_reg  x8, g_chat_pos
        ldr     x9, [x8]
        cbz     x9, run_tokens.ctx_ok
        add     x10, x9, x20
        add     x10, x10, #64
        ldr     x11, [x25, #CTX_MAX_SEQ]
        cmp     x10, x11
        b.hs    run_tokens.ctx_reset
        b       run_tokens.ctx_ok
run_tokens.ctx_reset:
        str     xzr, [x8]
        mov     x0, #2
        adrp    x1, msg_ctx_full
        add     x1, x1, :lo12:msg_ctx_full
        bl      write_cstr
run_tokens.ctx_ok:
        ldr     x9, [x25, #CTX_MAX_SEQ]
        cmp     x20, x9
        b.ls    run_tokens.plen_ok
        mov     x20, x9
run_tokens.plen_ok:
        adr_reg  x8, opt_fast                     // --fast banner: unconditional, before any opt branch
        ldr     w9, [x8]
        cbz     w9, run_tokens.ptoks
        mov     x0, #2
        adrp    x1, msg_fast_banner
        add     x1, x1, :lo12:msg_fast_banner
        bl      write_cstr
run_tokens.ptoks:
        adr_reg  x8, opt_print_toks
        ldr     w9, [x8]
        cbz     w9, run_tokens.prefill
        mov     x0, #2
        adrp    x1, msg_ptoks
        add     x1, x1, :lo12:msg_ptoks
        bl      write_cstr
        ldr     x0, [x25, #CTX_BUF_PROMPT]
        mov     x1, x20
        bl      write_tok_csv_stderr

run_tokens.prefill:
        PROF_SETCTX PROF_CTX_PREFILL
        PROF_LAP P_EMBED                 // absorb pre-loop setup into embed
        bl      sys_clock_ns
        adr_reg  x8, tm_prefill_start
        str     x0, [x8]
        adr_reg  x8, g_chat_pos
        ldr     x21, [x8]                       // pos (persists through decode)
        ldr     x0, [x25, #CTX_BUF_PROMPT]      // tokens
        mov     x1, x21                         // pos0
        mov     x2, x20                         // n_prompt
        mov     x3, #1                          // compute_last_logits = 1
        bl      transformer_prefill
        add     x21, x21, x20                   // advance pos by n_prompt
run_tokens.prefill_done:
        PROF_LAP P_SAMPLE                // close prefill (prompt-loop gap)
        PROF_SETCTX PROF_CTX_DECODE
        PROF_LAP P_SAMPLE                // re-arm in decode ctx
        bl      sys_clock_ns
        adr_reg  x8, tm_prefill_end
        str     x0, [x8]

        // optional logits dump
        adr_reg  x8, opt_dump_logits
        ldr     x0, [x8]
        cbz     x0, run_tokens.sample_first
        bl      sys_openat_wr
        tbnz    x0, #63, run_tokens.sample_first
        mov     x24, x0                         // dump fd
        mov     x0, x24
        ldr     x1, [x25, #CTX_BUF_LOGITS]
        ldr     x2, [x25, #CTX_VOCAB_SIZE]
        lsl     x2, x2, #2
        bl      sys_write_all
        mov     x0, x24
        bl      sys_close

run_tokens.sample_first:
        bl      pick_next_token
        mov     x24, x0                         // next_tok — SAVE BEFORE LAP
        PROF_LAP P_SAMPLE                // (lap clobbers x0!)

run_tokens.decode:
        bl      sys_clock_ns
        adr_reg  x8, tm_decode_start
        str     x0, [x8]
        mov     x22, #0                         // n_gen
        adr_reg  x8, opt_max_tok
        ldr     x23, [x8]                       // max_tok
run_tokens.decode_lp:
        cmp     x22, x23
        b.hs    run_tokens.decode_done
        ldr     x8, [x25, #CTX_EOS_1]
        cmp     x24, x8
        b.eq    run_tokens.decode_done
        ldr     x8, [x25, #CTX_EOS_2]
        cmp     x24, x8
        b.eq    run_tokens.decode_done
        ldr     x9, [x25, #CTX_BUF_GEN]
        str     w24, [x9, x22, lsl #2]
        add     x22, x22, #1
        mov     x0, x24
        bl      tok_write_stdout
        cmp     x22, x23
        b.hs    run_tokens.decode_done_unfed
        ldr     x8, [x25, #CTX_MAX_SEQ]
        cmp     x21, x8
        b.hs    run_tokens.decode_done
        mov     x0, x24                         // token
        mov     x1, x21                         // pos
        mov     x2, #1                          // compute_logits
        bl      transformer_forward
        add     x21, x21, #1
        bl      pick_next_token
        mov     x24, x0                         // SAVE BEFORE LAP (clobbers x0)
        PROF_LAP P_SAMPLE
        b       run_tokens.decode_lp
run_tokens.decode_done_unfed:
        mov     w9, #1
        mov     x26, #1                         // last_tok_unfed = 1
run_tokens.decode_done:
        bl      sys_clock_ns
        adr_reg  x8, tm_decode_end
        str     x0, [x8]
        mov     x0, #1
        adrp    x1, msg_nl
        add     x1, x1, :lo12:msg_nl
        mov     x2, #1
        bl      sys_write_all

        // chat-mode KV close
        adr_reg  x8, opt_chat
        ldr     w9, [x8]
        cbz     w9, run_tokens.after_kv_close
        cbz     x26, run_tokens.close_eot
        ldr     x8, [x25, #CTX_MAX_SEQ]
        cmp     x21, x8
        b.hs    run_tokens.save_chat_pos
        mov     x0, x24                         // next_tok
        mov     x1, x21                         // pos
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
run_tokens.close_eot:
        adr_reg  x8, opt_raw
        ldr     w9, [x8]
        cbnz    w9, run_tokens.save_chat_pos
        add     x8, x21, #2
        ldr     x9, [x25, #CTX_MAX_SEQ]
        cmp     x8, x9
        b.hs    run_tokens.save_chat_pos
        ldr     w0, [x25, #CTX_TOK_IM_END]
        cbnz    w0, run_tokens.have_eot
        mov     w0, #0x505D                     // TOK_IM_END = 151645
        movk    w0, #0x2, lsl #16
run_tokens.have_eot:
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
        ldr     w0, [x25, #CTX_TOK_NL]
        cbnz    w0, run_tokens.have_nl
        mov     w0, #TOK_NL                     // 198
run_tokens.have_nl:
        mov     x1, x21
        mov     x2, #0
        bl      transformer_forward
        add     x21, x21, #1
run_tokens.save_chat_pos:
        adr_reg  x8, g_chat_pos
        str     x21, [x8]
run_tokens.after_kv_close:
        adr_reg  x8, opt_print_toks
        ldr     w9, [x8]
        cbz     w9, run_tokens.print_stats
        mov     x0, #2
        adrp    x1, msg_gtoks
        add     x1, x1, :lo12:msg_gtoks
        bl      write_cstr
        ldr     x0, [x25, #CTX_BUF_GEN]
        mov     x1, x22
        bl      write_tok_csv_stderr

run_tokens.print_stats:
        mov     x0, #2
        adrp    x1, msg_prefill
        add     x1, x1, :lo12:msg_prefill
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_in
        add     x1, x1, :lo12:msg_in
        bl      write_cstr
        adr_reg  x8, tm_prefill_end
        ldr     x9, [x8]
        adr_reg  x8, tm_prefill_start
        ldr     x10, [x8]
        sub     x9, x9, x10
        cbnz    x9, run_tokens.pf_nz
        mov     x9, #1
run_tokens.pf_nz:
        scvtf    d0, x9
        adrp    x8, d_1e6
        add     x8, x8, :lo12:d_1e6
        ldr     d1, [x8]
        fdiv    d1, d0, d1                      // ms
        adrp    x8, tm_tmp
        add     x8, x8, :lo12:tm_tmp
        str     d0, [x8]
        fmov    d0, d1                          // pass ms to the formatter
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        adrp    x1, msg_ms_open
        add     x1, x1, :lo12:msg_ms_open
        bl      write_cstr
        scvtf    d0, x20
        adrp    x8, d_1e9
        add     x8, x8, :lo12:d_1e9
        ldr     d2, [x8]
        fmul    d0, d0, d2
        adrp    x8, tm_tmp
        add     x8, x8, :lo12:tm_tmp
        ldr     d2, [x8]
        fdiv    d0, d0, d2
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        adrp    x1, msg_tps_end
        add     x1, x1, :lo12:msg_tps_end
        bl      write_cstr
        mov     x0, #2
        adrp    x1, msg_decode
        add     x1, x1, :lo12:msg_decode
        bl      write_cstr
        mov     x0, #2
        mov     x1, x22
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_in
        add     x1, x1, :lo12:msg_in
        bl      write_cstr
        adr_reg  x8, tm_decode_end
        ldr     x9, [x8]
        adr_reg  x8, tm_decode_start
        ldr     x10, [x8]
        sub     x9, x9, x10
        cbnz    x9, run_tokens.dec_nz
        mov     x9, #1
run_tokens.dec_nz:
        scvtf    d0, x9
        adrp    x8, tm_tmp
        add     x8, x8, :lo12:tm_tmp
        str     d0, [x8]
        adrp    x8, d_1e6
        add     x8, x8, :lo12:d_1e6
        ldr     d2, [x8]
        fdiv    d0, d0, d2
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        adrp    x1, msg_ms_open
        add     x1, x1, :lo12:msg_ms_open
        bl      write_cstr
        cmp     x22, #1
        b.ls    run_tokens.dec_cnt_ok
        sub     x22, x22, #1                    // decode passes = n_gen - 1
run_tokens.dec_cnt_ok:
        scvtf    d0, x22
        adrp    x8, d_1e9
        add     x8, x8, :lo12:d_1e9
        ldr     d2, [x8]
        fmul    d0, d0, d2
        adrp    x8, tm_tmp
        add     x8, x8, :lo12:tm_tmp
        ldr     d2, [x8]
        fdiv    d0, d0, d2
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        adrp    x1, msg_tps_thr
        add     x1, x1, :lo12:msg_tps_thr
        bl      write_cstr
        mov     x0, #2
        adr_reg  x8, opt_threads
        ldr     x1, [x8]
        bl      write_u64
        adr_reg  x8, opt_chat
        ldr     w9, [x8]
        cbz     w9, run_tokens.stats_close_single
        mov     x0, #2
        adrp    x1, msg_ctx_lbl
        add     x1, x1, :lo12:msg_ctx_lbl
        bl      write_cstr
        mov     x0, #2
        mov     x1, x21
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_slash
        add     x1, x1, :lo12:msg_slash
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x25, #CTX_MAX_SEQ]
        bl      write_u64
        mov     x0, #2
        adrp    x1, msg_nl
        add     x1, x1, :lo12:msg_nl
        mov     x2, #1
        bl      sys_write_all
        b       run_tokens.rt_done
run_tokens.stats_close_single:
        mov     x0, #2
        adrp    x1, msg_close_nl
        add     x1, x1, :lo12:msg_close_nl
        bl      write_cstr
run_tokens.rt_done:
        ldp     x26, x27, [sp, #64]
        ldp     x24, x25, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size   run_tokens, . - run_tokens

// ----------------------------------------------------------------------------
// uint64 pick_next_token(void) -> x0
// ----------------------------------------------------------------------------
        .type   pick_next_token, %function
pick_next_token:
        adrp    x8, g_ctx
        add     x8, x8, :lo12:g_ctx
        adr_reg  x9, opt_temp
        ldr     s0, [x9]
        fcmp    s0, #0.0
        b.le    pick_next_token.greedy
        // sampling
        ldr     x0, [x8, #CTX_BUF_LOGITS]
        ldr     x1, [x8, #CTX_BUF_PROBS]
        ldr     x2, [x8, #CTX_VOCAB_SIZE]
        adr_reg  x9, opt_topp
        ldr     s1, [x9]
        adr_reg  x3, opt_rng
        b       sample_top_p
pick_next_token.greedy:
        ldr     x0, [x8, #CTX_BUF_LOGITS]
        ldr     x1, [x8, #CTX_VOCAB_SIZE]
        b       argmax_f32
        .size   pick_next_token, . - pick_next_token

// ----------------------------------------------------------------------------
// void write_tok_csv_stderr(const uint32 *toks, uint64 count)   x0, x1
// ----------------------------------------------------------------------------
        .type   write_tok_csv_stderr, %function
write_tok_csv_stderr:
        stp     x29, x30, [sp, #-48]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x20, x0                         // toks
        mov     x21, x1                         // count
        mov     x22, #0                         // i
write_tok_csv_stderr.lp:
        cmp     x22, x21
        b.hs    write_tok_csv_stderr.done
        cbz     x22, write_tok_csv_stderr.num
        mov     x0, #2
        adrp    x1, msg_comma
        add     x1, x1, :lo12:msg_comma
        mov     x2, #1
        bl      sys_write_all
write_tok_csv_stderr.num:
        mov     x0, #2
        ldr     w1, [x20, x22, lsl #2]
        bl      write_u64
        add     x22, x22, #1
        b       write_tok_csv_stderr.lp
write_tok_csv_stderr.done:
        mov     x0, #2
        adrp    x1, msg_nl
        add     x1, x1, :lo12:msg_nl
        mov     x2, #1
        bl      sys_write_all
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size   write_tok_csv_stderr, . - write_tok_csv_stderr

// ----------------------------------------------------------------------------
        .section .rodata
        .balign 8
d_1e6:          .quad   0x412E848000000000      // 1000000.0
d_1e9:          .quad   0x41CDCD6500000000      // 1000000000.0

flg_m:          .asciz "-m"
flg_p:          .asciz "-p"
flg_n:          .asciz "-n"
flg_t:          .asciz "-t"
flg_c:          .asciz "-c"
flg_think:      .asciz "--think"
flg_raw:        .asciz "--raw"
flg_fast:       .asciz "--fast"
flg_no_i8mm:    .asciz "--no-i8mm"
msg_fast_banner: .asciz "[asm-llm] --fast: q8il interleaved weights + 4x4 prefill (NOT bit-exact with x86)\n"
flg_tokens:     .asciz "--tokens"
flg_temp:       .asciz "--temp"
flg_topp:       .asciz "--topp"
flg_seed:       .asciz "--seed"
flg_dump:       .asciz "--dump-logits"
flg_ptoks:      .asciz "--print-tokens"
flg_chat:       .asciz "--chat"
flg_h:          .asciz "-h"
flg_help:       .asciz "--help"

cmd_quit:       .asciz "/quit"
cmd_exit_slash: .asciz "/exit"
cmd_exit:       .asciz "exit"
cmd_clear:      .asciz "/clear"
cmd_new:        .asciz "/new"
cmd_reset:      .asciz "/reset"
cmd_think:      .asciz "/think"
cmd_nothink:    .asciz "/nothink"

def_prompt:     .asciz "Hello!"
msg_nl:         .asciz "\n"
msg_comma:      .asciz ","
msg_slash:      .asciz "/"
msg_ptoks:      .asciz "PROMPT_TOKENS:"
msg_gtoks:      .asciz "GEN_TOKENS:"
msg_prefill:    .asciz "[asm-llm] prefill: "
msg_decode:     .asciz "[asm-llm] decode : "
msg_in:         .asciz " tok in "
msg_ms_open:    .asciz " ms ("
msg_tps_end:    .asciz " tok/s)\n"
msg_tps_thr:    .asciz " tok/s, threads="
msg_ctx_lbl:    .asciz ") ctx="
msg_close_nl:   .asciz ")\n"
msg_chat_help:  .asciz "Interactive Multi-Turn Chat (/clear, /think, /nothink, /quit)\n"
msg_chat_prompt: .asciz "\nasm-llm> "
msg_chat_cleared: .asciz "[chat] history cleared (ctx=0/"
msg_ctx_full:   .asciz "[chat] context full, resetting KV-cache\n"
msg_think_on:   .asciz "[mode] think=1\n"
msg_think_off:  .asciz "[mode] think=0\n"
msg_err_model:  .asciz "error: failed to load .asmbin model: "
msg_err_m1:     .asciz "cannot open/stat file\n"
msg_err_m2:     .asciz "mmap failed\n"
msg_err_m3:     .asciz "invalid or corrupted header\n"
msg_err_m4:     .asciz "arena allocation failed\n"
msg_err_m_unk:  .asciz "unknown error\n"
msg_err_prompt: .asciz "error: empty prompt\n"
msg_err_cpu:    .asciz "error: CPU lacks required ARMv8.2-A features (asimddp/atomics)\n"
msg_err_tok_too_long: .asciz "error: prompt too long for token buffer\n"
msg_usage:
        .asciz "asm-llm (AArch64 NEON+SDOT/I8MM Qwen3-0.6B Q8_0, zero libc)\nUsage: asm-llm -m <model.asmbin> [-p prompt] [-n toks] [-t threads] [-c ctx] [--chat] [--think] [--raw] [--fast] [--no-i8mm] [--tokens csv] [--temp f] [--topp f] [--seed u] [--dump-logits path] [--print-tokens]\n\n--fast     q8il interleaved weights + 4x4 tiled prefill (I8MM SMMLA if supported,\n           else SDOT); NOT bit-exact with x86. Default = bit-exact.\n--no-i8mm  disable FEAT_I8MM (SMMLA) dispatch even when HWCAP2_I8MM is present\n"

// ----------------------------------------------------------------------------
        .bss
        .balign 8
opt_model:      .space 8
opt_prompt:     .space 8
opt_max_tok:    .space 8
opt_threads:    .space 8
opt_ctx_len:    .space 8
opt_tokens_csv: .space 8
opt_dump_logits:.space 8
opt_rng:        .space 8
g_chat_pos:     .space 8
opt_temp:       .space 4
opt_topp:       .space 4
opt_think:      .space 4
opt_raw:        .space 4
opt_fast:       .space 4
opt_no_i8mm:    .space 4
opt_chat:       .space 4
opt_has_prompt: .space 4
opt_print_toks: .space 4
        .balign 8
tm_prefill_start: .space 8
tm_prefill_end: .space 8
tm_decode_start: .space 8
tm_decode_end:  .space 8
tm_tmp:         .space 8
g_line_buf:     .space 4096
g_model_err:    .space 8

        .section .note.GNU-stack,"",@progbits

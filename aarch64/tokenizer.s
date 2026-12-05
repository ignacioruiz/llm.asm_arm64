// ============================================================================
// aarch64/tokenizer.s — BPE Encoder, Chat Template Builder (port of
// shared/tokenizer.asm). Uses the pre-built Fibonacci-hashed open-addressing
// merge table directly from the mmap'd .asmbin (zero heap, zero libc).
//
// Port notes:
//   * x86 callee-saved rbx/r12-r15 -> x19-x26 here (saved in 16-aligned frames)
//   * `lea [rel g_ctx]`  -> adrp/add :lo12
//   * `imul` (wrapping)  -> `mul`; `shl rdx,45` -> `lsr` after mul
//   * probe loop uses w-regs for u32 rank/merged; key compare is 64-bit
//   * GAS has no NASM-style local labels: all labels are function-prefixed
//   * large chat-template immediates need explicit movz/movk (GAS `mov`
//     does not auto-expand 17+ bit constants)
// ============================================================================

        .arch   armv8.2-a+dotprod+fp16
        .include "constants.s.inc"

        .extern g_ctx
        .extern sys_write_all
        .extern str_len

        .text

        .global tok_encode_bpe
        .global tok_build_chat_prompt
        .global tok_write_stdout

// ----------------------------------------------------------------------------
// uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
// x0=text, x1=len, x2=out_toks, x3=max_toks -> x0 = n_tokens
//
// Reg map: x19=g_ctx, x20=b2t, x21=ht, x22=ht_mask, x23=out, x24=n
//          x16=FIB mult, x25=best_rank(w), x26=best_merged(w)
// Scratch: x8,x9(best_idx),x10,x11(limit),x12(i),x13(slot),x14(addr),x15(rank),x17
// ----------------------------------------------------------------------------
tok_encode_bpe:
        stp     x19, x20, [sp, #-64]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]

        cmp     x1, x3
        b.ls    tok_encode_bpe.len_ok
        mov     x1, x3
tok_encode_bpe.len_ok:
        cbz     x1, tok_encode_bpe.ret_zero

        adrp    x19, g_ctx
        add     x19, x19, :lo12:g_ctx
        ldr     x20, [x19, #CTX_B2T_PTR]        // uint32 byte_to_tok[256]
        ldr     x21, [x19, #CTX_HT_PTR]         // MergeEntry[524288]
        ldr     x22, [x19, #CTX_HT_MASK]        // 524287
        mov     x23, x2                         // out_toks
        mov     x24, x1                         // n = len

        // Step 1: map each raw UTF-8 byte -> single-byte base token ID
        mov     x12, #0
tok_encode_bpe.map_lp:
        cmp     x12, x24
        b.hs    tok_encode_bpe.bpe_loop
        ldrb    w10, [x0, x12]
        ldr     w11, [x20, x10, lsl #2]
        str     w11, [x23, x12, lsl #2]
        add     x12, x12, #1
        b       tok_encode_bpe.map_lp

        // Step 2: Greedy lowest-rank BPE merge loop
tok_encode_bpe.bpe_loop:
        cmp     x24, #2
        b.lo    tok_encode_bpe.done

        mov     w25, #-1                        // best_rank = HT_EMPTY_RANK
        mov     x9, #-1                         // best_idx = -1
        mov     w26, #0                         // best_merged = 0
        sub     x11, x24, #1                    // limit = n - 1
        mov     x12, #0                         // i = 0
        mov     x16, #0x7C15                    // FIB_MULT_64 (0x9E3779B97F4A7C15)
        movk    x16, #0x7F4A, lsl #16
        movk    x16, #0x79B9, lsl #32
        movk    x16, #0x9E37, lsl #48
tok_encode_bpe.scan_lp:
        cmp     x12, x11
        b.hs    tok_encode_bpe.scan_done

        // key = ((uint64)toks[i] << 32) | toks[i+1]
        // NOTE: x11 is the scan LIMIT — do not clobber it here (x86 used edx
        // for this load; naive w11 remap collided with the limit register).
        add     x17, x23, x12, lsl #2
        ldr     w10, [x17]                      // zero-extends
        lsl     x10, x10, #32
        ldr     w17, [x17, #4]                  // zero-extends, into scratch
        orr     x10, x10, x17                   // key

        // slot = ((key * FIB_MULT_64) >> 45) & ht_mask
        mul     x13, x10, x16                   // wraps like imul
        lsr     x13, x13, #HT_SHIFT
        and     x13, x13, x22                   // guard initial probe against ht_mask

tok_encode_bpe.probe_lp:
        add     x14, x21, x13, lsl #4           // &entry[slot] (16B entries)
        ldr     w15, [x14, #12]                 // rank
        cmp     w15, #-1                        // HT_EMPTY_RANK (0xFFFFFFFF)
        b.eq    tok_encode_bpe.scan_next        // empty -> pair not mergeable
        ldr     x8, [x14]                       // entry key
        cmp     x8, x10
        b.eq    tok_encode_bpe.found_pair
        add     x13, x13, #1
        and     x13, x13, x22                   // (slot+1) & ht_mask
        b       tok_encode_bpe.probe_lp

tok_encode_bpe.found_pair:
        cmp     w15, w25                        // rank < best_rank?
        b.hs    tok_encode_bpe.scan_next
        mov     w25, w15
        mov     x9, x12                         // best_idx = i
        ldr     w26, [x14, #8]                  // best_merged

tok_encode_bpe.scan_next:
        add     x12, x12, #1
        b       tok_encode_bpe.scan_lp

tok_encode_bpe.scan_done:
        cmp     x9, #0
        b.lt    tok_encode_bpe.done             // no mergeable pair found!

        // Apply best merge: toks[best_idx] = best_merged, shift tail left by 1
        str     w26, [x23, x9, lsl #2]
        add     x12, x9, #1
        sub     x11, x24, #1
tok_encode_bpe.shift_lp:
        cmp     x12, x11
        b.hs    tok_encode_bpe.shift_done
        add     x13, x23, x12, lsl #2
        ldr     w10, [x13, #4]
        str     w10, [x13]
        add     x12, x12, #1
        b       tok_encode_bpe.shift_lp
tok_encode_bpe.shift_done:
        sub     x24, x24, #1
        b       tok_encode_bpe.bpe_loop

tok_encode_bpe.ret_zero:
        mov     x24, #0
        // fallthrough
tok_encode_bpe.done:
        mov     x0, x24
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #64
        ret

// ----------------------------------------------------------------------------
// uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
//                              uint64 max_toks, int raw_mode, int think_mode)
// x0=prompt, x1=out_toks, x2=max_toks, x3(w)=raw_mode, x4(w)=think_mode
// -> x0 = total tokens written
// ----------------------------------------------------------------------------
tok_build_chat_prompt:
        stp     x19, x20, [sp, #-64]!
        stp     x21, x22, [sp, #16]
        stp     x23, x30, [sp, #32]
        str     x25, [sp, #48]

        mov     x19, x0                         // prompt
        mov     x20, x1                         // out_toks
        mov     x21, x2                         // max_toks
        mov     w22, w3                         // raw_mode
        mov     w23, w4                         // think_mode

        mov     x0, x19
        bl      str_len                         // x0 = prompt byte length
        mov     x25, x0

        cbz     w22, tok_build_chat_prompt.chat_mode

        // Raw mode: encode prompt directly without chat tags
        mov     x0, x19
        mov     x1, x25
        mov     x2, x20
        mov     x3, x21
        bl      tok_encode_bpe
        b       tok_build_chat_prompt.done

tok_build_chat_prompt.chat_mode:
        // Guard max_toks < 16 (3 prefix + 5 suffix + 4 think + margin) before sub #16
        cmp     x21, #16
        b.lo    tok_build_chat_prompt.ret_zero
        // Prefix: <|im_start|> user \n  (3 tokens)
        mov     w9,  #0x505C                    // TOK_IM_START 151644 (0x2505C)
        movk    w9,  #0x2, lsl #16
        mov     w10, #TOK_USER                  // 872
        mov     w11, #TOK_NL                    // 198
        str     w9,  [x20]
        str     w10, [x20, #4]
        str     w11, [x20, #8]

        // Encode user message into out_toks + 3
        mov     x0, x19
        mov     x1, x25
        add     x2, x20, #12
        sub     x3, x21, #16
        bl      tok_encode_bpe
        add     x9, x0, #3                      // current count

        // Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
        add     x10, x20, x9, lsl #2
        mov     w11, #0x505D                    // TOK_IM_END 151645 (0x2505D)
        movk    w11, #0x2, lsl #16
        mov     w12, #TOK_NL
        mov     w13, #0x505C                    // TOK_IM_START 151644
        movk    w13, #0x2, lsl #16
        mov     w14, #0x2D23                    // TOK_ASSISTANT 77091 (0x12D23)
        movk    w14, #0x1, lsl #16
        str     w11, [x10]
        str     w12, [x10, #4]
        str     w13, [x10, #8]
        str     w14, [x10, #12]
        str     w12, [x10, #16]
        add     x9, x9, #5

        // If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
        cbnz    w23, tok_build_chat_prompt.ret_cnt
        add     x10, x20, x9, lsl #2
        mov     w11, #0x5073                    // TOK_THINK_START 151667 (0x25073)
        movk    w11, #0x2, lsl #16
        mov     w12, #TOK_NL2                   // 271
        mov     w13, #0x5074                    // TOK_THINK_END 151668 (0x25074)
        movk    w13, #0x2, lsl #16
        str     w11, [x10]
        str     w12, [x10, #4]
        str     w13, [x10, #8]
        str     w12, [x10, #12]
        add     x9, x9, #4

tok_build_chat_prompt.ret_cnt:
        mov     x0, x9
        b       tok_build_chat_prompt.done
tok_build_chat_prompt.ret_zero:
        mov     x0, #0
tok_build_chat_prompt.done:
        ldr     x25, [sp, #48]
        ldp     x23, x30, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #64
        ret

// ----------------------------------------------------------------------------
// void tok_write_stdout(uint32 token_id)  w0 = token id
// Writes raw UTF-8 token bytes to stdout (fd 1); tail-calls sys_write_all.
// ----------------------------------------------------------------------------
tok_write_stdout:
        adrp    x8, g_ctx
        add     x8, x8, :lo12:g_ctx
        ldr     w9, [x8, #CTX_VOCAB_SIZE]
        cmp     w0, w9
        b.hs    tok_write_stdout.ret
        ldr     x10, [x8, #CTX_TOK_OFFS_PTR]
        add     x13, x10, w0, uxtw #2           // &offs[id]  (w0 is u32 id)
        ldr     w11, [x13]                      // start offset
        ldr     w12, [x13, #4]                  // end offset
        cmp     w12, w11
        b.ls    tok_write_stdout.ret
        sub     w12, w12, w11                   // byte length
        ldr     x1, [x8, #CTX_TOK_BYTES_PTR]
        add     x1, x1, x11                     // w11 zero-extends on ldr
        mov     x0, #1                          // stdout
        mov     x2, x12
        b       sys_write_all                   // tail call!
tok_write_stdout.ret:
        ret

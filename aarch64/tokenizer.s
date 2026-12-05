// ============================================================================
// aarch64/tokenizer.s — Qwen3 Pre-tokenized BPE Encoder & Chat Template Builder
//
// Uses the pre-built Fibonacci-hashed open-addressing merge table directly
// from the mmap'd .asmbin (zero heap, zero libc, zero syscalls).
//
// Phase 2B upgrades:
//   * Calls pretok_next() to split input into Qwen2/Qwen3 regex pieces so BPE
//     merges never cross word/number/punctuation/whitespace boundaries.
//   * Uses g_bpe_scratch[BPE_SCRATCH_TOKS] per piece + explicit TOK_TOO_LONG (-1)
//     reporting (no silent truncation).
//   * Adds -1 unmapped-byte compaction pass in tok_bpe_piece.
//   * Computes Fibonacci hash shift dynamically via CLZ on CTX_HT_MASK.
//   * Reads special token IDs from g_ctx (with constants.s.inc fallback if 0).
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .extern g_ctx
        .extern sys_write_all
        .extern str_len
        .extern pretok_next

// Helper macro: load uint32 special token from g_ctx; fallback to def_val if 0
        .macro  LOAD_CTX_TOK dst_w, ctx_x, off, def_val
        ldr     \dst_w, [\ctx_x, #\off]
        cbnz    \dst_w, 1f
        movz    \dst_w, #(\def_val & 0xFFFF)
        movk    \dst_w, #((\def_val >> 16) & 0xFFFF), lsl #16
1:
        .endm

        .bss
        .balign 64
g_bpe_scratch:
        .space  BPE_SCRATCH_TOKS * 4            // 16384 * 4 = 65536 bytes

        .text

        .global tok_encode_bpe
        .global tok_build_chat_prompt
        .global tok_write_stdout

        .type   tok_bpe_piece, %function
        .type   tok_encode_bpe, %function
        .type   tok_build_chat_prompt, %function
        .type   tok_write_stdout, %function

// ----------------------------------------------------------------------------
// uint64 tok_bpe_piece(const uint8 *piece, uint64 piece_len)
//   x0=piece, x1=piece_len (must be <= BPE_SCRATCH_TOKS) -> x0 = n_merged
//
// Frameless leaf function: uses ONLY caller-saved x0..x17, touches zero x19..x28
// and zero d8..d15, maintains SP alignment, zero stack frame.
//
// Steps:
//   1. Map piece[0..piece_len-1] via byte_to_tok into g_bpe_scratch.
//   2. Compact out 0xFFFFFFFF (-1) unmapped-byte entries -> n_valid.
//   3. Compute dynamic hash shift from CTX_HT_MASK (clz; 0 if ht_mask == 0).
//   4. Run greedy lowest-rank BPE merge loop in g_bpe_scratch.
// ----------------------------------------------------------------------------
tok_bpe_piece:
        cbz     x1, tok_bpe_piece.ret_zero

        adrp    x2, g_ctx
        add     x2, x2, :lo12:g_ctx
        ldr     x3, [x2, #CTX_B2T_PTR]          // uint32 byte_to_tok[256]
        ldr     x4, [x2, #CTX_HT_PTR]           // MergeEntry[]
        ldr     x5, [x2, #CTX_HT_MASK]          // ht_mask (e.g. 524287)
        adrp    x6, g_bpe_scratch
        add     x6, x6, :lo12:g_bpe_scratch

        // Step 1: map raw UTF-8 bytes -> byte_to_tok[b] into g_bpe_scratch
        mov     x7, #0                          // i = 0
tok_bpe_piece.map_lp:
        cmp     x7, x1
        b.hs    tok_bpe_piece.compact
        ldrb    w8, [x0, x7]
        ldr     w9, [x3, x8, lsl #2]
        str     w9, [x6, x7, lsl #2]
        add     x7, x7, #1
        b       tok_bpe_piece.map_lp

        // Step 2: -1 (0xFFFFFFFF) unmapped-byte compaction pass
tok_bpe_piece.compact:
        mov     x7, #0                          // read idx
        mov     x8, #0                          // write idx (n_valid)
tok_bpe_piece.cmp_lp:
        cmp     x7, x1
        b.hs    tok_bpe_piece.cmp_done
        ldr     w9, [x6, x7, lsl #2]
        cmp     w9, #-1
        b.eq    tok_bpe_piece.cmp_skip
        str     w9, [x6, x8, lsl #2]
        add     x8, x8, #1
tok_bpe_piece.cmp_skip:
        add     x7, x7, #1
        b       tok_bpe_piece.cmp_lp

tok_bpe_piece.cmp_done:
        mov     x7, x8                          // x7 = n
        cmp     x7, #2
        b.lo    tok_bpe_piece.done
        cbz     x4, tok_bpe_piece.done          // null HT guard

        // Step 3: dynamic hash shift from ht_mask (for 0x7FFFF -> clz = 45 == HT_SHIFT)
        mov     x0, #0
        cbz     x5, tok_bpe_piece.have_shift
        clz     x0, x5
tok_bpe_piece.have_shift:

        mov     x1, #0x7C15                     // FIB_MULT_64 (0x9E3779B97F4A7C15)
        movk    x1, #0x7F4A, lsl #16
        movk    x1, #0x79B9, lsl #32
        movk    x1, #0x9E37, lsl #48

        // Step 4: Greedy lowest-rank BPE merge loop
        // Live invariants: x4=ht, x5=ht_mask, x6=scratch, x7=n, x0=shift, x1=FIB_MULT
tok_bpe_piece.bpe_loop:
        cmp     x7, #2
        b.lo    tok_bpe_piece.done

        mov     w2, #-1                         // best_rank = HT_EMPTY_RANK
        mov     x3, #-1                         // best_idx = -1
        mov     w8, #0                          // best_merged = 0
        sub     x9, x7, #1                      // limit = n - 1
        mov     x10, #0                         // i = 0
tok_bpe_piece.scan_lp:
        cmp     x10, x9
        b.hs    tok_bpe_piece.scan_done

        // key = ((uint64)toks[i] << 32) | toks[i+1]
        add     x11, x6, x10, lsl #2
        ldr     w12, [x11]
        ldr     w17, [x11, #4]
        orr     x12, x17, x12, lsl #32

        // slot = ((key * FIB_MULT_64) >> shift) & ht_mask
        mul     x13, x12, x1
        lsr     x13, x13, x0
        and     x13, x13, x5
        add     x17, x5, #1                     // probe bound = ht_mask + 1

tok_bpe_piece.probe_lp:
        add     x14, x4, x13, lsl #4           // &ht[slot] (16B entries)
        ldr     w15, [x14, #HT_RANK]
        cmp     w15, #-1                        // HT_EMPTY_RANK
        b.eq    tok_bpe_piece.scan_next
        ldr     x16, [x14, #HT_KEY]
        cmp     x16, x12
        b.eq    tok_bpe_piece.found_pair
        subs    x17, x17, #1
        b.eq    tok_bpe_piece.scan_next         // table-full safety exit
        add     x13, x13, #1
        and     x13, x13, x5
        b       tok_bpe_piece.probe_lp

tok_bpe_piece.found_pair:
        cmp     w15, w2                         // rank < best_rank?
        b.hs    tok_bpe_piece.scan_next
        mov     w2, w15
        mov     x3, x10                         // best_idx = i
        ldr     w8, [x14, #HT_MERGED]           // best_merged

tok_bpe_piece.scan_next:
        add     x10, x10, #1
        b       tok_bpe_piece.scan_lp

tok_bpe_piece.scan_done:
        cmp     x3, #0
        b.lt    tok_bpe_piece.done

        // Apply best merge: scratch[best_idx] = best_merged, shift tail left by 1
        str     w8, [x6, x3, lsl #2]
        add     x10, x3, #1
tok_bpe_piece.shift_lp:
        cmp     x10, x9                         // x9 == n - 1
        b.hs    tok_bpe_piece.shift_done
        add     x11, x6, x10, lsl #2
        ldr     w12, [x11, #4]
        str     w12, [x11]
        add     x10, x10, #1
        b       tok_bpe_piece.shift_lp
tok_bpe_piece.shift_done:
        sub     x7, x7, #1
        b       tok_bpe_piece.bpe_loop

tok_bpe_piece.ret_zero:
        mov     x0, #0
        ret
tok_bpe_piece.done:
        mov     x0, x7
        ret
        .size   tok_bpe_piece, . - tok_bpe_piece

// ----------------------------------------------------------------------------
// uint64 tok_encode_bpe(const uint8 *text, uint64 len, uint32 *out_toks, uint64 max_toks)
//   x0=text, x1=len, x2=out_toks, x3=max_toks
//   -> x0 = total tokens written, or TOK_TOO_LONG (-1) if piece > scratch or output overflows
//
// Frame (80B, 16-aligned): x29,x30, x19..x26
//   x19=text, x20=len, x21=out_toks, x22=max_toks
//   x23=pos, x24=total, x25=end, x26=&g_bpe_scratch
// ----------------------------------------------------------------------------
tok_encode_bpe:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]

        mov     x19, x0                         // text
        mov     x20, x1                         // len
        mov     x21, x2                         // out_toks
        mov     x22, x3                         // max_toks
        mov     x23, #0                         // pos = 0
        mov     x24, #0                         // total = 0
        adrp    x26, g_bpe_scratch
        add     x26, x26, :lo12:g_bpe_scratch

tok_encode_bpe.piece_lp:
        cmp     x23, x20
        b.hs    tok_encode_bpe.ret_total

        mov     x0, x19
        mov     x1, x23
        mov     x2, x20
        bl      pretok_next                     // x0 = end
        mov     x25, x0
        cmp     x25, x23
        b.ls    tok_encode_bpe.ret_too_long     // defensive progress guard
        sub     x9, x25, x23                    // piece_len = end - pos
        mov     x10, #BPE_SCRATCH_TOKS
        cmp     x9, x10
        b.hi    tok_encode_bpe.ret_too_long

        add     x0, x19, x23
        mov     x1, x9
        bl      tok_bpe_piece                   // x0 = n_piece

        // Overflow-safe capacity check: n_piece > max_toks - total (invariant: total <= max_toks)
        sub     x10, x22, x24
        cmp     x0, x10
        b.hi    tok_encode_bpe.ret_too_long

        // Copy n_piece uint32s from g_bpe_scratch to out_toks[total..]
        add     x11, x21, x24, lsl #2
        mov     x12, #0
tok_encode_bpe.copy_lp:
        cmp     x12, x0
        b.hs    tok_encode_bpe.copy_done
        ldr     w13, [x26, x12, lsl #2]
        str     w13, [x11, x12, lsl #2]
        add     x12, x12, #1
        b       tok_encode_bpe.copy_lp
tok_encode_bpe.copy_done:
        add     x24, x24, x0
        mov     x23, x25
        b       tok_encode_bpe.piece_lp

tok_encode_bpe.ret_too_long:
        mov     x0, #TOK_TOO_LONG
        b       tok_encode_bpe.done

tok_encode_bpe.ret_total:
        mov     x0, x24

tok_encode_bpe.done:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size   tok_encode_bpe, . - tok_encode_bpe

// ----------------------------------------------------------------------------
// uint64 tok_build_chat_prompt(const char *prompt, uint32 *out_toks,
//                              uint64 max_toks, int raw_mode, int think_mode)
//   x0=prompt, x1=out_toks, x2=max_toks, x3(w)=raw_mode, x4(w)=think_mode
//   -> x0 = total tokens written, or TOK_TOO_LONG (-1) on overflow
//
// Frame (80B, 16-aligned): x29,x30, x19..x26
// ----------------------------------------------------------------------------
tok_build_chat_prompt:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]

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
        // Exact overhead = (think_mode == 0) ? 12 : 8 (3 prefix + 5 suffix [+ 4 think])
        mov     x24, #8
        cbnz    w23, tok_build_chat_prompt.have_ovh
        mov     x24, #12
tok_build_chat_prompt.have_ovh:
        cmp     x21, x24
        b.lo    tok_build_chat_prompt.ret_too_long

        // Encode user message into out_toks + 12 (out_toks[3..]) with avail = max_toks - overhead
        mov     x0, x19
        mov     x1, x25
        add     x2, x20, #12
        sub     x3, x21, x24
        bl      tok_encode_bpe
        tbnz    x0, #63, tok_build_chat_prompt.ret_too_long
        mov     x26, x0                         // n_user

        // Load special token IDs from g_ctx with fallback to constants.s.inc defaults if 0
        adrp    x8, g_ctx
        add     x8, x8, :lo12:g_ctx
        LOAD_CTX_TOK w9,  x8, CTX_TOK_IM_START,    TOK_IM_START
        LOAD_CTX_TOK w10, x8, CTX_TOK_USER,        TOK_USER
        LOAD_CTX_TOK w11, x8, CTX_TOK_NL,          TOK_NL
        LOAD_CTX_TOK w12, x8, CTX_TOK_IM_END,      TOK_IM_END
        LOAD_CTX_TOK w13, x8, CTX_TOK_ASSISTANT,   TOK_ASSISTANT

        // Prefix: <|im_start|> user \n  (3 tokens)
        str     w9,  [x20]
        str     w10, [x20, #4]
        str     w11, [x20, #8]

        // Suffix: <|im_end|> \n <|im_start|> assistant \n (5 tokens)
        add     x14, x26, #3
        add     x14, x20, x14, lsl #2
        str     w12, [x14]
        str     w11, [x14, #4]
        str     w9,  [x14, #8]
        str     w13, [x14, #12]
        str     w11, [x14, #16]

        // If think_mode == 0, append empty think block: <think>\n\n</think>\n\n (4 tokens)
        cbnz    w23, tok_build_chat_prompt.ret_cnt
        LOAD_CTX_TOK w15, x8, CTX_TOK_THINK_START, TOK_THINK_START
        LOAD_CTX_TOK w16, x8, CTX_TOK_NL2,         TOK_NL2
        LOAD_CTX_TOK w17, x8, CTX_TOK_THINK_END,   TOK_THINK_END
        str     w15, [x14, #20]
        str     w16, [x14, #24]
        str     w17, [x14, #28]
        str     w16, [x14, #32]

tok_build_chat_prompt.ret_cnt:
        add     x0, x26, x24
        b       tok_build_chat_prompt.done

tok_build_chat_prompt.ret_too_long:
        mov     x0, #TOK_TOO_LONG

tok_build_chat_prompt.done:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size   tok_build_chat_prompt, . - tok_build_chat_prompt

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
        .size   tok_write_stdout, . - tok_write_stdout

        .section .note.GNU-stack,"",@progbits

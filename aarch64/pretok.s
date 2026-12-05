// ============================================================================
// aarch64/pretok.s — Qwen2/Qwen3 Regex Pre-Tokenizer (UTF-8 State Machine)
//
// Exports:
//   uint64 pretok_next(const uint8 *src, uint64 pos, uint64 len)
//     x0=src, x1=pos, x2=len -> x0=end_pos (pos < end_pos <= len when pos < len)
//
// Implements the 7-branch Qwen2/Qwen3 pre-tokenizer regex in exact priority:
//   1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
//   2. [^\r\n\p{L}\p{N}]?\p{L}+
//   3. \p{N}
//   4.  ?[^\s\p{L}\p{N}]+[\r\n]*
//   5. \s*[\r\n]+
//   6. \s+(?!\S)
//   7. \s+
//
// Bare-metal safe: zero svc instructions, zero x18, strict AAPCS64.
// ============================================================================

        .arch   armv8.2-a+dotprod

        .equ    CAT_NL,         0
        .equ    CAT_WS,         1
        .equ    CAT_NUM,        2
        .equ    CAT_LET,        3
        .equ    CAT_OTHER,      4

        .text

        .global pretok_next
        .type   pretok_next, %function
        .type   pretok_decode_utf8, %function
        .type   pretok_classify_cp, %function

// ----------------------------------------------------------------------------
// (uint32 cp, uint64 nbytes) pretok_decode_utf8(const uint8 *src, uint64 p, uint64 len)
//   x0=src, x1=p, x2=len -> w0=cp, x1=nbytes
// Frameless leaf: uses only x0..x5, x9..x13. Never reads past len.
// Invalid/truncated UTF-8 sequences return (0xFFFD, 1) (or (0xFFFD, 0) at EOF).
// ----------------------------------------------------------------------------
pretok_decode_utf8:
        cmp     x1, x2
        b.hs    pretok_decode_utf8.eof
        sub     x9, x2, x1                      // rem = len - p (>= 1)
        ldrb    w10, [x0, x1]                   // b0

        // ASCII fast path: 0x00..0x7F
        cmp     w10, #0x80
        b.lo    pretok_decode_utf8.ascii

        // Lead byte dispatch
        cmp     w10, #0xC2
        b.lo    pretok_decode_utf8.invalid      // 0x80..0xC1 invalid/overlong
        cmp     w10, #0xE0
        b.lo    pretok_decode_utf8.len2         // 0xC2..0xDF
        cmp     w10, #0xF0
        b.lo    pretok_decode_utf8.len3         // 0xE0..0xEF
        cmp     w10, #0xF5
        b.lo    pretok_decode_utf8.len4         // 0xF0..0xF4
        b       pretok_decode_utf8.invalid      // >= 0xF5 invalid

pretok_decode_utf8.ascii:
        mov     w0, w10
        mov     x1, #1
        ret

pretok_decode_utf8.len2:
        cmp     x9, #2
        b.lo    pretok_decode_utf8.invalid
        add     x11, x0, x1
        ldrb    w12, [x11, #1]
        and     w13, w12, #0xC0
        cmp     w13, #0x80
        b.ne    pretok_decode_utf8.invalid
        and     w10, w10, #0x1F
        and     w12, w12, #0x3F
        orr     w0, w12, w10, lsl #6
        mov     x1, #2
        ret

pretok_decode_utf8.len3:
        cmp     x9, #3
        b.lo    pretok_decode_utf8.invalid
        add     x11, x0, x1
        ldrb    w12, [x11, #1]
        ldrb    w13, [x11, #2]
        and     w3, w12, #0xC0
        cmp     w3, #0x80
        b.ne    pretok_decode_utf8.invalid
        and     w3, w13, #0xC0
        cmp     w3, #0x80
        b.ne    pretok_decode_utf8.invalid
        and     w10, w10, #0x0F
        and     w12, w12, #0x3F
        and     w13, w13, #0x3F
        lsl     w10, w10, #12
        orr     w10, w10, w12, lsl #6
        orr     w3, w10, w13                    // cp
        cmp     w3, #0x800
        b.lo    pretok_decode_utf8.invalid      // reject overlong
        lsr     w4, w3, #11
        cmp     w4, #0x1B                       // 0xD800..0xDFFF surrogates
        b.eq    pretok_decode_utf8.invalid
        mov     w0, w3
        mov     x1, #3
        ret

pretok_decode_utf8.len4:
        cmp     x9, #4
        b.lo    pretok_decode_utf8.invalid
        add     x11, x0, x1
        ldrb    w12, [x11, #1]
        ldrb    w13, [x11, #2]
        ldrb    w3,  [x11, #3]
        and     w4, w12, #0xC0
        cmp     w4, #0x80
        b.ne    pretok_decode_utf8.invalid
        and     w4, w13, #0xC0
        cmp     w4, #0x80
        b.ne    pretok_decode_utf8.invalid
        and     w4, w3, #0xC0
        cmp     w4, #0x80
        b.ne    pretok_decode_utf8.invalid
        and     w10, w10, #0x07
        and     w12, w12, #0x3F
        and     w13, w13, #0x3F
        and     w3, w3, #0x3F
        lsl     w10, w10, #18
        orr     w10, w10, w12, lsl #12
        orr     w10, w10, w13, lsl #6
        orr     w4, w10, w3                     // cp
        cmp     w4, #0x10, lsl #12              // 0x10000
        b.lo    pretok_decode_utf8.invalid      // reject overlong
        mov     w5, #0xFFFF
        movk    w5, #0x10, lsl #16              // 0x10FFFF
        cmp     w4, w5
        b.hi    pretok_decode_utf8.invalid
        mov     w0, w4
        mov     x1, #4
        ret

pretok_decode_utf8.invalid:
        mov     w0, #0xFFFD
        mov     x1, #1
        ret

pretok_decode_utf8.eof:
        mov     w0, #0xFFFD
        mov     x1, #0
        ret
        .size   pretok_decode_utf8, . - pretok_decode_utf8

// ----------------------------------------------------------------------------
// uint32 pretok_classify_cp(uint32 cp) -> w0 = CAT_{NL,WS,NUM,LET,OTHER}
// Frameless leaf: uses only w0, w9, w10.
// Order: ASCII fast path -> non-ASCII WS -> NUM -> LET -> OTHER.
// ----------------------------------------------------------------------------
pretok_classify_cp:
        cmp     w0, #0x80
        b.hs    pretok_classify_cp.non_ascii

        // ASCII fast path
        cmp     w0, #0x20                       // ' '
        b.eq    pretok_classify_cp.ws
        cmp     w0, #0x0A                       // '\n'
        b.eq    pretok_classify_cp.nl
        cmp     w0, #0x0D                       // '\r'
        b.eq    pretok_classify_cp.nl
        cmp     w0, #0x09                       // '\t'
        b.eq    pretok_classify_cp.ws
        cmp     w0, #0x0B                       // '\v'
        b.eq    pretok_classify_cp.ws
        cmp     w0, #0x0C                       // '\f'
        b.eq    pretok_classify_cp.ws
        sub     w9, w0, #0x30                   // '0'..'9'
        cmp     w9, #9
        b.ls    pretok_classify_cp.num
        sub     w9, w0, #0x41                   // 'A'..'Z'
        cmp     w9, #25
        b.ls    pretok_classify_cp.let
        sub     w9, w0, #0x61                   // 'a'..'z'
        cmp     w9, #25
        b.ls    pretok_classify_cp.let
        b       pretok_classify_cp.other

pretok_classify_cp.non_ascii:
        // --- CAT_WS (checked before CAT_LET so 0x1680 is WS) ---
        cmp     w0, #0x85
        b.eq    pretok_classify_cp.ws
        cmp     w0, #0xA0
        b.eq    pretok_classify_cp.ws
        mov     w10, #0x1680
        cmp     w0, w10
        b.eq    pretok_classify_cp.ws
        cmp     w0, #2, lsl #12                 // 0x2000
        b.lo    pretok_classify_cp.chk_num
        sub     w9, w0, #2, lsl #12             // cp - 0x2000
        cmp     w9, #0x0A                       // 0x2000..0x200A
        b.ls    pretok_classify_cp.ws
        mov     w10, #0x2028
        cmp     w0, w10
        b.eq    pretok_classify_cp.ws
        mov     w10, #0x2029
        cmp     w0, w10
        b.eq    pretok_classify_cp.ws
        mov     w10, #0x202F
        cmp     w0, w10
        b.eq    pretok_classify_cp.ws
        mov     w10, #0x205F
        cmp     w0, w10
        b.eq    pretok_classify_cp.ws
        mov     w10, #0x3000
        cmp     w0, w10
        b.eq    pretok_classify_cp.ws

pretok_classify_cp.chk_num:
        // --- CAT_NUM (\p{N}, checked before 0x0370..0x1FFF CAT_LET) ---
        cmp     w0, #0xB2
        b.eq    pretok_classify_cp.num
        cmp     w0, #0xB3
        b.eq    pretok_classify_cp.num
        cmp     w0, #0xB9
        b.eq    pretok_classify_cp.num
        sub     w9, w0, #0xBC                   // 0xBC..0xBE
        cmp     w9, #2
        b.ls    pretok_classify_cp.num
        sub     w9, w0, #0x660                  // Arabic-Indic 0x0660..0x0669
        cmp     w9, #9
        b.ls    pretok_classify_cp.num
        sub     w9, w0, #0x6F0                  // Ext Arabic-Indic 0x06F0..0x06F9
        cmp     w9, #9
        b.ls    pretok_classify_cp.num
        sub     w9, w0, #0x966                  // Devanagari 0x0966..0x096F
        cmp     w9, #9
        b.ls    pretok_classify_cp.num
        mov     w10, #0xFF10                    // Fullwidth 0xFF10..0xFF19
        sub     w9, w0, w10
        cmp     w9, #9
        b.ls    pretok_classify_cp.num

        // --- CAT_LET (\p{L}) ---
        cmp     w0, #0xAA
        b.eq    pretok_classify_cp.let
        cmp     w0, #0xB5
        b.eq    pretok_classify_cp.let
        cmp     w0, #0xBA
        b.eq    pretok_classify_cp.let
        cmp     w0, #0xC0
        b.lo    pretok_classify_cp.other
        cmp     w0, #0x300                      // 0xC0..0x2FF excluding 0xD7, 0xF7
        b.hs    pretok_classify_cp.chk_let_mid
        cmp     w0, #0xD7
        b.eq    pretok_classify_cp.other
        cmp     w0, #0xF7
        b.eq    pretok_classify_cp.other
        b       pretok_classify_cp.let

pretok_classify_cp.chk_let_mid:
        cmp     w0, #0x370
        b.lo    pretok_classify_cp.other        // 0x300..0x36F combining marks
        cmp     w0, #2, lsl #12                 // 0x0370..0x1FFF (WS/NUM already filtered)
        b.lo    pretok_classify_cp.let

        // CJK / Hiragana / Katakana / Hangul / Fullwidth / Ext B-G
        mov     w10, #0x3041                    // Hiragana 0x3041..0x3096
        sub     w9, w0, w10
        cmp     w9, #(0x3096 - 0x3041)
        b.ls    pretok_classify_cp.let
        mov     w10, #0x30A1                    // Katakana 0x30A1..0x30FA
        sub     w9, w0, w10
        cmp     w9, #(0x30FA - 0x30A1)
        b.ls    pretok_classify_cp.let
        mov     w10, #0x30FC                    // Prolonged sound mark
        cmp     w0, w10
        b.eq    pretok_classify_cp.let
        mov     w10, #0x3400                    // CJK Ext A 0x3400..0x4DBF
        sub     w9, w0, w10
        mov     w10, #(0x4DBF - 0x3400)
        cmp     w9, w10
        b.ls    pretok_classify_cp.let
        mov     w10, #0x4E00                    // CJK Unified 0x4E00..0x9FFF
        sub     w9, w0, w10
        mov     w10, #(0x9FFF - 0x4E00)
        cmp     w9, w10
        b.ls    pretok_classify_cp.let
        mov     w10, #0xAC00                    // Hangul 0xAC00..0xD7AF
        sub     w9, w0, w10
        mov     w10, #(0xD7AF - 0xAC00)
        cmp     w9, w10
        b.ls    pretok_classify_cp.let
        mov     w10, #0xF900                    // CJK Compat 0xF900..0xFAFF
        sub     w9, w0, w10
        cmp     w9, #(0xFAFF - 0xF900)
        b.ls    pretok_classify_cp.let
        mov     w10, #0xFF21                    // Fullwidth A-Z 0xFF21..0xFF3A
        sub     w9, w0, w10
        cmp     w9, #25
        b.ls    pretok_classify_cp.let
        mov     w10, #0xFF41                    // Fullwidth a-z 0xFF41..0xFF5A
        sub     w9, w0, w10
        cmp     w9, #25
        b.ls    pretok_classify_cp.let
        mov     w10, #0xFF66                    // Halfwidth Katakana/Hangul 0xFF66..0xFFDC
        sub     w9, w0, w10
        cmp     w9, #(0xFFDC - 0xFF66)
        b.ls    pretok_classify_cp.let
        lsr     w9, w0, #16                     // 0x20000..0x2FFFF
        cmp     w9, #2
        b.eq    pretok_classify_cp.let

pretok_classify_cp.other:
        mov     w0, #CAT_OTHER
        ret
pretok_classify_cp.nl:
        mov     w0, #CAT_NL
        ret
pretok_classify_cp.ws:
        mov     w0, #CAT_WS
        ret
pretok_classify_cp.num:
        mov     w0, #CAT_NUM
        ret
pretok_classify_cp.let:
        mov     w0, #CAT_LET
        ret
        .size   pretok_classify_cp, . - pretok_classify_cp

// ----------------------------------------------------------------------------
// uint64 pretok_next(const uint8 *src, uint64 pos, uint64 len)
//   x0=src, x1=pos, x2=len -> x0=end_pos
// Frame (80B, 16-aligned): x29,x30, x19..x26
//   x19=src, x20=pos, x21=len
//   x22=cp0 (later ws cursor p), x23=p0_next (later last_nl_end),
//   x24=cat0 (later prev_ws_end), x25=cursor p / ws_count, x26=next_p
// ----------------------------------------------------------------------------
pretok_next:
        cmp     x1, x2
        b.lo    pretok_next.nonempty
        mov     x0, x2
        ret

pretok_next.nonempty:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]

        mov     x19, x0                         // src
        mov     x20, x1                         // pos
        mov     x21, x2                         // len

        // --- Branch 1: Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d) ---
        ldrb    w9, [x19, x20]
        cmp     w9, #0x27                       // '\''
        b.ne    pretok_next.not_contr
        sub     x10, x21, x20                   // rem = len - pos
        cmp     x10, #2
        b.lo    pretok_next.not_contr
        add     x11, x19, x20
        ldrb    w12, [x11, #1]
        orr     w12, w12, #0x20                 // ASCII case-insensitive
        cmp     w12, #0x73                      // 's'
        b.eq    pretok_next.ret_plus2
        cmp     w12, #0x74                      // 't'
        b.eq    pretok_next.ret_plus2
        cmp     w12, #0x6D                      // 'm'
        b.eq    pretok_next.ret_plus2
        cmp     w12, #0x64                      // 'd'
        b.eq    pretok_next.ret_plus2
        cmp     x10, #3
        b.lo    pretok_next.not_contr
        ldrb    w13, [x11, #2]
        orr     w13, w13, #0x20
        cmp     w12, #0x72                      // 'r'
        b.ne    pretok_next.chk_ve
        cmp     w13, #0x65                      // 'e'
        b.eq    pretok_next.ret_plus3
        b       pretok_next.not_contr
pretok_next.chk_ve:
        cmp     w12, #0x76                      // 'v'
        b.ne    pretok_next.chk_ll
        cmp     w13, #0x65                      // 'e'
        b.eq    pretok_next.ret_plus3
        b       pretok_next.not_contr
pretok_next.chk_ll:
        cmp     w12, #0x6C                      // 'l'
        b.ne    pretok_next.not_contr
        cmp     w13, #0x6C                      // 'l'
        b.eq    pretok_next.ret_plus3

pretok_next.not_contr:
        // Decode first codepoint (cp0, n0) and classify cat0
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      pretok_decode_utf8              // w0=cp0, x1=n0
        mov     w22, w0                         // cp0
        add     x23, x20, x1                    // p0_next = pos + n0
        bl      pretok_classify_cp              // w0=cat0
        mov     w24, w0                         // cat0

        // --- Branch 2 (Case 2a): cat0 == CAT_LET -> \p{L}+ ---
        cmp     w24, #CAT_LET
        b.ne    pretok_next.chk_num
        mov     x25, x23
        b       pretok_next.scan_let

pretok_next.chk_num:
        // --- Branch 3: cat0 == CAT_NUM -> single \p{N} ---
        cmp     w24, #CAT_NUM
        b.ne    pretok_next.chk_nl_start
        mov     x0, x23
        b       pretok_next.done

pretok_next.chk_nl_start:
        // If cat0 == CAT_NL, Branches 2..4 cannot match -> Branch 5
        cmp     w24, #CAT_NL
        b.eq    pretok_next.ws_branch

        // Here cat0 is CAT_WS or CAT_OTHER. Check next char at p0_next if < len.
        cmp     x23, x21
        b.hs    pretok_next.at_eof_after_first

        mov     x0, x19
        mov     x1, x23
        mov     x2, x21
        bl      pretok_decode_utf8              // w0=cp1, x1=n1
        add     x25, x23, x1                    // p1_next = p0_next + n1
        bl      pretok_classify_cp              // w0=cat1

        // --- Branch 2 (Case 2b): [^\r\n\p{L}\p{N}]\p{L}+ ---
        cmp     w0, #CAT_LET
        b.eq    pretok_next.scan_let

        // --- Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]* ---
        cmp     w24, #CAT_OTHER
        b.eq    pretok_next.branch4_from_p0next
        cmp     w22, #0x20                      // literal ' '
        b.ne    pretok_next.ws_branch
        cmp     w0, #CAT_OTHER
        b.ne    pretok_next.ws_branch
        // Matched ' ' + cp1 (CAT_OTHER); scan rest of CAT_OTHER+ [\r\n]* from p1_next
        b       pretok_next.scan_other

pretok_next.at_eof_after_first:
        cmp     w24, #CAT_OTHER
        b.ne    pretok_next.ws_branch
        mov     x0, x23
        b       pretok_next.done

pretok_next.branch4_from_p0next:
        mov     x25, x23                        // scan CAT_OTHER* [\r\n]* from p0_next

pretok_next.scan_other:
        cmp     x25, x21
        b.hs    pretok_next.ret_x25
        mov     x0, x19
        mov     x1, x25
        mov     x2, x21
        bl      pretok_decode_utf8
        add     x26, x25, x1                    // next_p
        bl      pretok_classify_cp
        cmp     w0, #CAT_OTHER
        b.ne    pretok_next.scan_other_chk_nl
        mov     x25, x26
        b       pretok_next.scan_other
pretok_next.scan_other_chk_nl:
        cmp     w0, #CAT_NL
        b.ne    pretok_next.ret_x25
        mov     x25, x26                        // consume first NL, then loop [\r\n]*
pretok_next.scan_nl_tail:
        cmp     x25, x21
        b.hs    pretok_next.ret_x25
        mov     x0, x19
        mov     x1, x25
        mov     x2, x21
        bl      pretok_decode_utf8
        add     x26, x25, x1
        bl      pretok_classify_cp
        cmp     w0, #CAT_NL
        b.ne    pretok_next.ret_x25
        mov     x25, x26
        b       pretok_next.scan_nl_tail

pretok_next.scan_let:
        cmp     x25, x21
        b.hs    pretok_next.ret_x25
        mov     x0, x19
        mov     x1, x25
        mov     x2, x21
        bl      pretok_decode_utf8
        add     x26, x25, x1
        bl      pretok_classify_cp
        cmp     w0, #CAT_LET
        b.ne    pretok_next.ret_x25
        mov     x25, x26
        b       pretok_next.scan_let

        // --- Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ ---
pretok_next.ws_branch:
        mov     x22, x20                        // p = pos
        mov     x23, x20                        // last_nl_end = pos
        mov     x24, x20                        // prev_ws_end = pos
        mov     x25, #0                         // ws_count = 0
pretok_next.ws_lp:
        cmp     x22, x21
        b.hs    pretok_next.ws_done
        mov     x0, x19
        mov     x1, x22
        mov     x2, x21
        bl      pretok_decode_utf8
        add     x26, x22, x1                    // next_p
        bl      pretok_classify_cp
        cmp     w0, #CAT_NL
        b.eq    pretok_next.ws_nl
        cmp     w0, #CAT_WS
        b.ne    pretok_next.ws_done
        mov     x24, x22                        // prev_ws_end = p
        add     x25, x25, #1                    // ws_count++
        mov     x22, x26
        b       pretok_next.ws_lp
pretok_next.ws_nl:
        mov     x23, x26                        // last_nl_end = next_p
        mov     x22, x26
        b       pretok_next.ws_lp

pretok_next.ws_done:
        // Branch 5: if any NL seen, return last_nl_end
        cmp     x23, x20
        b.hi    pretok_next.ret_x23
        // Branch 6: \s+(?!\S) -> if followed by \S (ws_end < len) and ws_count >= 2, leave 1 ws
        cmp     x22, x21
        b.hs    pretok_next.ret_x22
        cmp     x25, #2
        b.lo    pretok_next.ret_x22
        mov     x0, x24
        b       pretok_next.done

pretok_next.ret_plus2:
        add     x0, x20, #2
        b       pretok_next.done
pretok_next.ret_plus3:
        add     x0, x20, #3
        b       pretok_next.done
pretok_next.ret_x22:
        mov     x0, x22
        b       pretok_next.done
pretok_next.ret_x23:
        mov     x0, x23
        b       pretok_next.done
pretok_next.ret_x25:
        mov     x0, x25

pretok_next.done:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size   pretok_next, . - pretok_next

        .section .note.GNU-stack,"",@progbits

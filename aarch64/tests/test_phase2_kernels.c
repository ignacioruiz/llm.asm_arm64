/*
 * aarch64/tests/test_phase2_kernels.c — Phase 2 kernel & tokenizer QA suite.
 *
 * Covers:
 *   1. pretok_next differential suite (contractions, digits, punct, whitespace,
 *      newlines, multibyte UTF-8, invalid/truncated UTF-8)
 *   2. tok_encode_bpe boundary non-crossing, -1 unmapped-byte compaction,
 *      dynamic CLZ hash shift, TOK_TOO_LONG (-1), g_ctx special token IDs
 *   3. Exact-mode bit-exactness:
 *      - matmul_q8_0_range w == -128 vpsignb wrapping-negation parity (v1 & v2)
 *      - fast_expf4 single-rounding ping-pong fmla + vmaxps/vminps NaN/bounds parity
 *      - 8x4 = 32-lane AVX2 reduction tree bit-exactness in rmsnorm, dot_f32,
 *        and matmul_f32_range
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "abi_trampoline.h"

extern void pretok_next(void);
extern void tok_encode_bpe(void);
extern void tok_build_chat_prompt(void);
extern void fast_expf4(void);
extern void rmsnorm(void);
extern void dot_f32(void);
extern void matmul_set_fp16(void);
extern void matmul_set_fast(void);
extern void matmul_q8_0_range(void);
extern void matmul_f32_range(void);

extern uint8_t g_ctx[];
extern int8_t  q8_xq[];
extern float   q8_xs[];

static int g_pass = 0;
static int g_fail = 0;

static void report(const char *name, int ok, const char *detail) {
    if (ok) {
        printf("[PASS] %-46s %s\n", name, detail ? detail : "");
        g_pass++;
    } else {
        printf("[FAIL] %-46s %s\n", name, detail ? detail : "");
        g_fail++;
    }
    fflush(stdout);
}

static uint32_t f32_bits(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

static float bits_f32(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x = f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        if (mant == 0) return bits_f32(sign);
        float v = ldexpf((float)mant, -24);
        return sign ? -v : v;
    }
    if (exp == 31) return bits_f32(sign | 0x7F800000u | (mant << 13));
    return bits_f32(sign | ((exp + 127u - 15u) << 23) | (mant << 13));
}

static uint64_t call6(void *fn, uint64_t a0, uint64_t a1, uint64_t a2,
                      uint64_t a3, uint64_t a4, uint64_t a5) {
    abi_call_t c;
    memset(&c, 0, sizeof(c));
    c.fn = fn;
    c.x[0] = a0; c.x[1] = a1; c.x[2] = a2;
    c.x[3] = a3; c.x[4] = a4; c.x[5] = a5;
    abi_trampoline(&c);
    if (c.gpr_clob || c.fpr_clob) {
        fprintf(stderr, "ABI CLOBBER detected in test_phase2_kernels: gpr=0x%x fpr=0x%x\n",
                c.gpr_clob, c.fpr_clob);
        g_fail++;
    }
    return c.ret_x0;
}

/* ==================== 1. pretok_next differential suite ==================== */
static void check_pretok_case(const char *label, const uint8_t *src, size_t len,
                              const char *const *expected, size_t n_exp) {
    size_t pos = 0, idx = 0;
    int ok = 1;
    char detail[256] = "exact pieces match";

    while (pos < len) {
        uint64_t end = call6((void *)pretok_next, (uint64_t)src, pos, len, 0, 0, 0);
        if (end <= pos || end > len) {
            ok = 0;
            snprintf(detail, sizeof(detail), "bad progress pos=%zu end=%llu len=%zu",
                     pos, (unsigned long long)end, len);
            break;
        }
        size_t plen = (size_t)(end - pos);
        if (idx >= n_exp) {
            ok = 0;
            snprintf(detail, sizeof(detail), "too many pieces (got > %zu at pos=%zu)", n_exp, pos);
            break;
        }
        size_t elen = strlen(expected[idx]);
        if (plen != elen || memcmp(src + pos, expected[idx], plen) != 0) {
            ok = 0;
            snprintf(detail, sizeof(detail), "piece[%zu] mismatch: got len=%zu expect len=%zu (\"%s\")",
                     idx, plen, elen, expected[idx]);
            break;
        }
        pos = (size_t)end;
        idx++;
    }
    if (ok && idx != n_exp) {
        ok = 0;
        snprintf(detail, sizeof(detail), "piece count %zu != expect %zu", idx, n_exp);
    }
    report(label, ok, detail);
}

static void test_pretok_suite(void) {
    /* Contractions (lower & upper case) */
    {
        const char *s = "don't I'm we're they've I'll I'd it's SHE'S WE'LL";
        const char *exp[] = {
            "don", "'t", " I", "'m", " we", "'re", " they", "'ve",
            " I", "'ll", " I", "'d", " it", "'s", " SHE", "'S", " WE", "'LL"
        };
        check_pretok_case("pretok: contractions (case-insensitive)",
                          (const uint8_t *)s, strlen(s), exp, sizeof(exp)/sizeof(exp[0]));
    }
    /* Digits split individually (\p{N}) + letters + punct */
    {
        const char *s = "abc123def!?\r\n";
        const char *exp[] = {"abc", "1", "2", "3", "def", "!?\r\n"};
        check_pretok_case("pretok: digits + letters + punct+CRLF",
                          (const uint8_t *)s, strlen(s), exp, sizeof(exp)/sizeof(exp[0]));
    }
    /* Whitespace lookahead \s+(?!\S), newlines \s*[\r\n]+, trailing spaces */
    {
        const char *s = "   hello   \n  world   ";
        const char *exp[] = {"  ", " hello", "   \n", " ", " world", "   "};
        check_pretok_case("pretok: ws lookahead, nl, trailing ws",
                          (const uint8_t *)s, strlen(s), exp, sizeof(exp)/sizeof(exp[0]));
    }
    /* Tab + punct vs space + punct vs tab + letter */
    {
        const char *s = "\t!\tfoo !bar";
        const char *exp[] = {"\t", "!", "\tfoo", " !", "bar"};
        check_pretok_case("pretok: tab vs space before punct/letter",
                          (const uint8_t *)s, strlen(s), exp, sizeof(exp)/sizeof(exp[0]));
    }
    /* Multibyte UTF-8: Latin-ext, Cyrillic, CJK, Fullwidth digits, Emoji */
    {
        const char *s = "caf\xC3\xA9 \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 "
                        "\xE4\xBD\xA0\xE5\xA5\xBD\xEF\xBC\x91\xEF\xBC\x92\xF0\x9F\x98\x80!";
        const char *exp[] = {
            "caf\xC3\xA9",
            " \xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82",
            " \xE4\xBD\xA0\xE5\xA5\xBD",
            "\xEF\xBC\x91",
            "\xEF\xBC\x92",
            "\xF0\x9F\x98\x80!",
        };
        check_pretok_case("pretok: multibyte UTF-8 (Latin/Cyr/CJK/Emoji)",
                          (const uint8_t *)s, strlen(s), exp, sizeof(exp)/sizeof(exp[0]));
    }
    /* Malformed UTF-8: lone continuation, overlong, surrogate, >U+10FFFF, truncated at EOF */
    {
        /* Every invalid byte decodes as U+FFFD (CAT_OTHER, 1 byte) -> stays bounded and progresses */
        const uint8_t bad[] = {
            'a', 0xFF, 0x80, 0xC0, 0xAF, 0xED, 0xA0, 0x80, 0xF4, 0x90, 0x80, 0x80, 'b', 0xE2, 0x82
        };
        /* 'a' (LET), then 0xFF..0x80 (11 invalid bytes = OTHER) + 'b'? Wait:
         * Piece 0: "a" (LET)
         * Piece 1: 0xFF..0x80 (all OTHER, 11 bytes), stopped before 'b' (LET)
         * Piece 2: "b" (LET)
         * Piece 3: 0xE2, 0x82 (truncated 3-byte at EOF -> 2 invalid OTHER bytes) */
        size_t pos = 0;
        size_t ends[8];
        size_t cnt = 0;
        int ok = 1;
        while (pos < sizeof(bad) && cnt < 8) {
            uint64_t end = call6((void *)pretok_next, (uint64_t)bad, pos, sizeof(bad), 0, 0, 0);
            if (end <= pos || end > sizeof(bad)) { ok = 0; break; }
            ends[cnt++] = (size_t)end;
            pos = (size_t)end;
        }
        int match = ok && pos == sizeof(bad) && cnt == 4 &&
                    ends[0] == 1 && ends[1] == 12 && ends[2] == 13 && ends[3] == 15;
        char msg[128];
        snprintf(msg, sizeof(msg), "pieces=%zu ends=[%zu,%zu,%zu,%zu]",
                 cnt, cnt>0?ends[0]:0, cnt>1?ends[1]:0, cnt>2?ends[2]:0, cnt>3?ends[3]:0);
        report("pretok: malformed/truncated UTF-8 safe", match, msg);
    }
}

/* ==================== 2. Tokenizer Phase 2B suite ==================== */
typedef struct { uint64_t key; uint32_t merged; uint32_t rank; } ht_entry_t;

static void ht_insert(ht_entry_t *ht, uint64_t mask, uint32_t a, uint32_t b,
                      uint32_t merged, uint32_t rank) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint64_t shift = (mask == 0) ? 0 : (uint64_t)__builtin_clzll(mask);
    uint64_t slot = ((key * 0x9E3779B97F4A7C15ULL) >> shift) & mask;
    while (ht[slot].rank != 0xFFFFFFFFu) {
        slot = (slot + 1) & mask;
    }
    ht[slot].key = key;
    ht[slot].merged = merged;
    ht[slot].rank = rank;
}

static void test_tokenizer_p2b(void) {
    /* Use a small non-524288 HT (mask = 1023 -> clz = 54) to ALSO test dynamic CLZ shift! */
    static uint32_t b2t[256];
    static ht_entry_t ht[1024];
    for (uint32_t i = 0; i < 256; i++) b2t[i] = i;
    b2t[0x80] = 0xFFFFFFFFu; /* unmapped byte for compaction test */
    memset(ht, 0xFF, sizeof(ht));

    /* Merges: ('h','i')->300 (r0), (' ','o')->303 (r1), (303,'k')->304 (r2),
     * ('a','1')->302 (r3, cross-boundary!), ('o','k')->301 (r4, lower prio than ' o') */
    ht_insert(ht, 1023, 'h', 'i', 300, 0);
    ht_insert(ht, 1023, ' ', 'o', 303, 1);
    ht_insert(ht, 1023, 303, 'k', 304, 2);
    ht_insert(ht, 1023, 'a', '1', 302, 3);
    ht_insert(ht, 1023, 'o', 'k', 301, 4);

    uint64_t p_b2t = (uint64_t)b2t;
    uint64_t p_ht  = (uint64_t)ht;
    uint64_t mask  = 1023;
    memset(g_ctx, 0, 512);
    memcpy(g_ctx + 32,  &p_b2t, 8); /* CTX_B2T_PTR */
    memcpy(g_ctx + 56,  &p_ht,  8); /* CTX_HT_PTR */
    memcpy(g_ctx + 176, &mask,  8); /* CTX_HT_MASK */

    /* 2a. Boundary non-crossing + dynamic CLZ hash shift (mask=1023) */
    {
        uint32_t out[16] = {0};
        /* "a1" MUST split into ["a", "1"] -> MUST NOT merge to 302! */
        uint64_t n = call6((void *)tok_encode_bpe, (uint64_t)"a1", 2, (uint64_t)out, 16, 0, 0);
        int ok1 = (n == 2 && out[0] == 'a' && out[1] == '1');
        char msg[128];
        snprintf(msg, sizeof(msg), "n=%llu toks=[%u,%u] (expect ['a','1'], NOT 302)",
                 (unsigned long long)n, out[0], out[1]);
        report("tok_encode_bpe: no cross-boundary merge", ok1, msg);

        /* "hi ok" splits into ["hi", " ok"] -> [300, 304] via dynamic CLZ shift */
        n = call6((void *)tok_encode_bpe, (uint64_t)"hi ok", 5, (uint64_t)out, 16, 0, 0);
        int ok2 = (n == 2 && out[0] == 300 && out[1] == 304);
        snprintf(msg, sizeof(msg), "n=%llu toks=[%u,%u] (expect [300,304])",
                 (unsigned long long)n, out[0], out[1]);
        report("tok_encode_bpe: dynamic CLZ shift (mask=1023)", ok2, msg);
    }

    /* 2b. -1 unmapped byte compaction */
    {
        uint32_t out[16] = {0};
        /* "\x80hi" is one piece (OTHER + LET+), \x80 compacts out -> "hi" -> [300] */
        const uint8_t s1[3] = {0x80, 'h', 'i'};
        uint64_t n1 = call6((void *)tok_encode_bpe, (uint64_t)s1, 3, (uint64_t)out, 16, 0, 0);
        int ok1 = (n1 == 1 && out[0] == 300);
        /* Lone unmapped byte compacts to 0 tokens */
        const uint8_t s2[2] = {0x80, 0x80};
        uint64_t n2 = call6((void *)tok_encode_bpe, (uint64_t)s2, 2, (uint64_t)out, 16, 0, 0);
        int ok2 = (n2 == 0);
        char msg[128];
        snprintf(msg, sizeof(msg), "s1: n=%llu tok0=%u; s2: n=%llu",
                 (unsigned long long)n1, out[0], (unsigned long long)n2);
        report("tok_encode_bpe: -1 unmapped byte compaction", ok1 && ok2, msg);
    }

    /* 2c. Explicit TOK_TOO_LONG (-1) on output overflow & >16384-byte piece */
    {
        uint32_t out[32];
        for (int i = 0; i < 32; i++) out[i] = 0xCAFEBABEu;
        /* "a1b2" needs 4 tokens, give max_toks=3 */
        uint64_t r1 = call6((void *)tok_encode_bpe, (uint64_t)"a1b2", 4, (uint64_t)out, 3, 0, 0);
        int canaries_ok = 1;
        for (int i = 3; i < 32; i++) if (out[i] != 0xCAFEBABEu) canaries_ok = 0;

        /* Single piece > BPE_SCRATCH_TOKS (16384): 16385 'a's */
        char *huge = malloc(16386);
        memset(huge, 'a', 16385);
        huge[16385] = '\0';
        uint64_t r2 = call6((void *)tok_encode_bpe, (uint64_t)huge, 16385, (uint64_t)out, 32, 0, 0);
        free(huge);

        /* Chat prompt boundary: think=0 overhead=12, "hi"->1 tok -> needs 13 */
        uint64_t r3 = call6((void *)tok_build_chat_prompt, (uint64_t)"hi", (uint64_t)out, 12, 0, 0, 0);
        uint64_t r4 = call6((void *)tok_build_chat_prompt, (uint64_t)"hi", (uint64_t)out, 13, 0, 0, 0);
        int ok = (r1 == (uint64_t)-1) && canaries_ok && (r2 == (uint64_t)-1) &&
                 (r3 == (uint64_t)-1) && (r4 == 13);
        char msg[128];
        snprintf(msg, sizeof(msg), "ovf=%lld huge=%lld chat12=%lld chat13=%llu canaries=%d",
                 (long long)(int64_t)r1, (long long)(int64_t)r2,
                 (long long)(int64_t)r3, (unsigned long long)r4, canaries_ok);
        report("tok: explicit TOK_TOO_LONG (-1) boundaries", ok, msg);
    }

    /* 2d. g_ctx special token IDs override hardcoded defaults */
    {
        uint32_t im_s = 1001, im_e = 1002, th_s = 1003, th_e = 1004;
        uint32_t usr = 1005, asst = 1006, nl = 1007, nl2 = 1008;
        memcpy(g_ctx + 380, &im_s, 4); /* CTX_TOK_IM_START */
        memcpy(g_ctx + 384, &im_e, 4); /* CTX_TOK_IM_END */
        memcpy(g_ctx + 388, &th_s, 4); /* CTX_TOK_THINK_START */
        memcpy(g_ctx + 392, &th_e, 4); /* CTX_TOK_THINK_END */
        memcpy(g_ctx + 396, &usr,  4); /* CTX_TOK_USER */
        memcpy(g_ctx + 400, &asst, 4); /* CTX_TOK_ASSISTANT */
        memcpy(g_ctx + 404, &nl,   4); /* CTX_TOK_NL */
        memcpy(g_ctx + 408, &nl2,  4); /* CTX_TOK_NL2 */

        uint32_t out[32] = {0};
        uint64_t n = call6((void *)tok_build_chat_prompt, (uint64_t)"hi", (uint64_t)out, 32, 0, 0, 0);
        const uint32_t exp[13] = {
            1001, 1005, 1007, 300, 1002, 1007, 1001, 1006, 1007, 1003, 1008, 1004, 1008
        };
        int ok = (n == 13 && memcmp(out, exp, sizeof(exp)) == 0);
        report("tok_build_chat_prompt: reads g_ctx special IDs", ok,
               ok ? "all 12 template slots match g_ctx" : "template mismatch");
    }
}

/* ==================== 3. Exact-mode bit-exactness suite ==================== */
static int8_t ref_vpsignb(int8_t w, int8_t x) {
    if (x == 0) return 0;
    if (x < 0) return (int8_t)(-(uint8_t)w); /* wrapping 8-bit negation: -(-128) == -128 */
    return w;
}

static void test_q8_neg128_bitexact(void) {
    call6((void *)matmul_set_fast, 0, 0, 0, 0, 0, 0);

    for (int is_fp16 = 0; is_fp16 <= 1; is_fp16++) {
        call6((void *)matmul_set_fp16, (uint64_t)is_fp16, 0, 0, 0, 0, 0);
        const uint64_t sbytes = is_fp16 ? 2 : 4;

        /* 3a. Unit edge cases (K=32, M=4): w=-128 with x=-5, x=+5; w=-127 with x=-5 */
        {
            const uint64_t K = 32, M = 4, stride = K + sbytes;
            uint8_t W[4 * 36];
            memset(W, 0, sizeof(W));
            memset(q8_xq, 0, 32);
            q8_xs[0] = 1.0f;

            /* Set distinct activations at lanes 0, 1, 2, 3 */
            q8_xq[0] = -5;
            q8_xq[1] = +5;
            q8_xq[2] = 0;

            /* Row 0: w[0]=-128, x[0]=-5 -> vpsignb(-128,-5)*5 = -128*5 = -640 */
            ((int8_t *)(W + 0 * stride))[0] = -128;
            /* Row 1: w[1]=-128, x[1]=+5 -> vpsignb(-128,+5)*5 = -128*5 = -640 */
            ((int8_t *)(W + 1 * stride))[1] = -128;
            /* Row 2: w[0]=-127, x[0]=-5 -> vpsignb(-127,-5)*5 = +127*5 = +635 */
            ((int8_t *)(W + 2 * stride))[0] = -127;
            /* Row 3: w[2]=-128, x[2]=0 + w[0]=+127, x[0]=-5 -> -635 */
            ((int8_t *)(W + 3 * stride))[2] = -128;
            ((int8_t *)(W + 3 * stride))[0] = +127;

            for (uint64_t r = 0; r < M; r++) {
                float sc = 1.0f;
                if (is_fp16) {
                    uint16_t h = f32_to_f16(sc);
                    memcpy(W + r * stride + K, &h, 2);
                } else {
                    memcpy(W + r * stride + K, &sc, 4);
                }
            }

            float out[4] = {0};
            call6((void *)matmul_q8_0_range, (uint64_t)W, 0, (uint64_t)out, K, 0, M);
            const float exp[4] = {-640.0f, -640.0f, +635.0f, -635.0f};
            int ok = 1;
            for (int r = 0; r < 4; r++) {
                if (f32_bits(out[r]) != f32_bits(exp[r])) ok = 0;
            }
            char name[64], msg[128];
            snprintf(name, sizeof(name), "matmul_q8_0 exact w=-128 vpsignb (v%d, K=32)", is_fp16 ? 2 : 1);
            snprintf(msg, sizeof(msg), "got=[%.1f,%.1f,%.1f,%.1f] expect=[-640,-640,635,-635]",
                     out[0], out[1], out[2], out[3]);
            report(name, ok, msg);
        }

        /* 3b. Dense odd-nb (K=96, nb=3, M=4) bit-exact check with heavy w=-128 */
        {
            const uint64_t K = 96, nb = 3, M = 4, stride = K + nb * sbytes;
            uint8_t W[4 * (96 + 12)];
            float ws_eff[4][3];
            for (uint64_t i = 0; i < K; i++) {
                int v = (int)((i * 29 + 7) % 255) - 127; /* [-127, 127] */
                q8_xq[i] = (int8_t)v;
            }
            for (uint64_t b = 0; b < nb; b++) {
                q8_xs[b] = 0.013f * (float)(b + 1);
            }
            for (uint64_t r = 0; r < M; r++) {
                int8_t *row = (int8_t *)(W + r * stride);
                for (uint64_t i = 0; i < K; i++) {
                    if ((i + r) % 3 == 0) row[i] = -128;
                    else row[i] = (int8_t)(((r * 41 + i * 17) % 256) - 128);
                }
                for (uint64_t b = 0; b < nb; b++) {
                    float sc = ((b & 1) ? -1.0f : 1.0f) * (0.017f * (float)(r + 1) + 0.005f * (float)(b + 1));
                    if (is_fp16) {
                        uint16_t h = f32_to_f16(sc);
                        memcpy(W + r * stride + K + b * 2, &h, 2);
                        ws_eff[r][b] = f16_to_f32(h);
                    } else {
                        memcpy(W + r * stride + K + b * 4, &sc, 4);
                        ws_eff[r][b] = sc;
                    }
                }
            }
            float out[4] = {0}, ref[4] = {0};
            call6((void *)matmul_q8_0_range, (uint64_t)W, 0, (uint64_t)out, K, 0, M);
            int bit_eq = 1;
            for (uint64_t r = 0; r < M; r++) {
                const int8_t *wq = (const int8_t *)(W + r * stride);
                float acc = 0.0f;
                for (uint64_t b = 0; b < nb; b++) {
                    int32_t dot = 0;
                    for (uint64_t i = 0; i < 32; i++) {
                        int8_t x = q8_xq[b * 32 + i];
                        int8_t w = wq[b * 32 + i];
                        int32_t ax = x < 0 ? -((int32_t)x) : (int32_t)x;
                        dot += ax * (int32_t)ref_vpsignb(w, x);
                    }
                    float s = ws_eff[r][b] * q8_xs[b];
                    acc += (float)dot * s;
                }
                ref[r] = acc;
                if (f32_bits(out[r]) != f32_bits(ref[r])) bit_eq = 0;
            }
            char name[64], msg[128];
            snprintf(name, sizeof(name), "matmul_q8_0 dense w=-128 0-ULP (v%d, K=96)", is_fp16 ? 2 : 1);
            snprintf(msg, sizeof(msg), "row0 got=0x%08x ref=0x%08x", f32_bits(out[0]), f32_bits(ref[0]));
            report(name, bit_eq, msg);
        }
    }
}

static float ref_fast_expf_scalar(float x) {
    const float exp_lo = bits_f32(0xC2AEAC50u);
    const float exp_hi = bits_f32(0x42B0C0A5u);
    const float log2e  = bits_f32(0x3FB8AA3Bu);
    const float ln2_hi = bits_f32(0x3F318000u);
    const float ln2_lo = bits_f32(0xB95E8083u);
    const float c6     = bits_f32(0x3AB60B61u);
    const float c5     = bits_f32(0x3C088889u);
    const float c4     = bits_f32(0x3D2AAAABu);
    const float c3     = bits_f32(0x3E2AAAABu);
    const float c2     = bits_f32(0x3F000000u);

    int keep = (x >= exp_lo);
    float xc = (x > exp_lo) ? x : exp_lo;
    xc = (xc < exp_hi) ? xc : exp_hi;
    float kf = nearbyintf(xc * log2e);
    int32_t ki = (int32_t)kf;
    float r = fmaf(-kf, ln2_hi, xc);
    r = fmaf(-kf, ln2_lo, r);
    float p = fmaf(c6, r, c5);
    p = fmaf(p, r, c4);
    p = fmaf(p, r, c3);
    p = fmaf(p, r, c2);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    float pow2k = bits_f32(((uint32_t)(ki + 127)) << 23);
    float out = p * pow2k;
    return keep ? out : 0.0f;
}

static void test_fast_expf4_bitexact(void) {
    /* 1. Special bounds + NaN */
    {
        float in[4] = {0.0f, -100.0f, 100.0f, NAN};
        abi_call_t c;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)fast_expf4;
        abi_set_f4(&c, 0, in[0], in[1], in[2], in[3]);
        abi_trampoline(&c);
        float got[4];
        memcpy(got, c.ret_v0, 16);
        int ok = (c.gpr_clob == 0 && c.fpr_clob == 0);
        for (int i = 0; i < 4; i++) {
            float ref = ref_fast_expf_scalar(in[i]);
            if (f32_bits(got[i]) != f32_bits(ref)) ok = 0;
        }
        /* NaN lane MUST flush to +0.0f (0x00000000) */
        if (f32_bits(got[3]) != 0x00000000u) ok = 0;
        char msg[160];
        snprintf(msg, sizeof(msg), "got=[0x%08x,0x%08x,0x%08x,0x%08x]",
                 f32_bits(got[0]), f32_bits(got[1]), f32_bits(got[2]), f32_bits(got[3]));
        report("fast_expf4: vmaxps/vminps NaN/bounds 0-ULP", ok, msg);
    }
    /* 2. Sweep 100 values across [-90, +90] verifying single-rounding Horner 0-ULP */
    {
        int mismatches = 0;
        for (int i = 0; i < 100; i += 4) {
            float in[4];
            for (int k = 0; k < 4; k++) {
                in[k] = -90.0f + 1.81f * (float)(i + k);
            }
            abi_call_t c;
            memset(&c, 0, sizeof(c));
            c.fn = (void *)fast_expf4;
            abi_set_f4(&c, 0, in[0], in[1], in[2], in[3]);
            abi_trampoline(&c);
            float got[4];
            memcpy(got, c.ret_v0, 16);
            for (int k = 0; k < 4; k++) {
                float ref = ref_fast_expf_scalar(in[k]);
                if (f32_bits(got[k]) != f32_bits(ref)) mismatches++;
            }
        }
        char msg[64];
        snprintf(msg, sizeof(msg), "mismatches=%d/100 (exact fma Horner)", mismatches);
        report("fast_expf4: single-rounding Horner 0-ULP sweep", mismatches == 0, msg);
    }
}

static float reduce_8x4_avx2_tree(float acc[8][4]) {
    for (int l = 0; l < 4; l++) {
        acc[0][l] += acc[4][l];
        acc[1][l] += acc[5][l];
        acc[2][l] += acc[6][l];
        acc[3][l] += acc[7][l];
    }
    for (int l = 0; l < 4; l++) {
        acc[0][l] += acc[2][l];
        acc[1][l] += acc[3][l];
    }
    for (int l = 0; l < 4; l++) {
        acc[0][l] += acc[1][l];
    }
    float p0 = acc[0][0] + acc[0][1];
    float p1 = acc[0][2] + acc[0][3];
    return p0 + p1;
}

static void test_avx2_32lane_trees(void) {
    /* Non-associative mixed-magnitude data where 4-wide/sequential differs from 8x4 */
    const uint64_t N = 128;
    float a[128], b[128], w[128], out[128];
    for (uint64_t i = 0; i < N; i++) {
        float mag = ((i % 7) == 0) ? 1024.0f : (((i % 5) == 0) ? -512.0f : 0.0137f * (float)(i + 1));
        a[i] = mag + 0.000123f * (float)((int)(i % 13) - 6);
        b[i] = ((i & 1) ? -1.0f : 1.0f) * (0.37f + 0.019f * (float)(i % 17));
        w[i] = 1.0f + 0.005f * (float)i;
    }

    /* 1. dot_f32 bit-exact vs 8x4 AVX2 tree */
    {
        float acc[8][4];
        memset(acc, 0, sizeof(acc));
        for (uint64_t base = 0; base < N; base += 32) {
            for (int r = 0; r < 8; r++)
                for (int l = 0; l < 4; l++)
                    acc[r][l] = fmaf(a[base + r * 4 + l], b[base + r * 4 + l], acc[r][l]);
        }
        float ref = reduce_8x4_avx2_tree(acc);
        abi_call_t c;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)dot_f32;
        c.x[0] = (uint64_t)a;
        c.x[1] = (uint64_t)b;
        c.x[2] = N;
        abi_trampoline(&c);
        float got;
        memcpy(&got, c.ret_v0, 4);
        int ok = (f32_bits(got) == f32_bits(ref)) && !c.gpr_clob && !c.fpr_clob;
        char msg[128];
        snprintf(msg, sizeof(msg), "got=0x%08x (%.6f) ref=0x%08x (%.6f)",
                 f32_bits(got), got, f32_bits(ref), ref);
        report("dot_f32: 8x4=32-lane AVX2 tree 0-ULP", ok, msg);
    }

    /* 2. rmsnorm bit-exact vs 8x4 AVX2 tree */
    {
        float eps = 1e-6f;
        float acc[8][4];
        memset(acc, 0, sizeof(acc));
        for (uint64_t base = 0; base < N; base += 32) {
            for (int r = 0; r < 8; r++)
                for (int l = 0; l < 4; l++) {
                    float v = a[base + r * 4 + l];
                    acc[r][l] = fmaf(v, v, acc[r][l]);
                }
        }
        float ss = reduce_8x4_avx2_tree(acc);
        float inv_rms = 1.0f / sqrtf(ss / (float)N + eps);

        abi_call_t c;
        memset(&c, 0, sizeof(c));
        c.fn = (void *)rmsnorm;
        c.x[0] = (uint64_t)out;
        c.x[1] = (uint64_t)a;
        c.x[2] = (uint64_t)w;
        c.x[3] = N;
        abi_set_s(&c, 0, eps);
        abi_trampoline(&c);

        int mismatches = 0;
        for (uint64_t i = 0; i < N; i++) {
            float ref_y = (a[i] * inv_rms) * w[i];
            if (f32_bits(out[i]) != f32_bits(ref_y)) mismatches++;
        }
        char msg[64];
        snprintf(msg, sizeof(msg), "mismatches=%d/%llu", mismatches, (unsigned long long)N);
        report("rmsnorm: 8x4=32-lane AVX2 tree 0-ULP", mismatches == 0, msg);
    }

    /* 3. matmul_f32_range bit-exact vs 8x4 AVX2 tree (v2 FP16 scales) */
    {
        const uint64_t M = 2, K = 128, nb = 4, stride = K + nb * 2;
        uint8_t W[2 * (128 + 8)];
        float ws_eff[2][4];
        for (uint64_t r = 0; r < M; r++) {
            int8_t *row = (int8_t *)(W + r * stride);
            for (uint64_t i = 0; i < K; i++)
                row[i] = (int8_t)(((r * 31 + i * 19) % 251) - 125);
            for (uint64_t bi = 0; bi < nb; bi++) {
                float sc = ((bi & 1) ? -1.0f : 1.0f) * (0.021f * (float)(r + 1) + 0.007f * (float)(bi + 1));
                uint16_t h = f32_to_f16(sc);
                memcpy(W + r * stride + K + bi * 2, &h, 2);
                ws_eff[r][bi] = f16_to_f32(h);
            }
        }
        call6((void *)matmul_set_fp16, 1, 0, 0, 0, 0, 0);
        float y[2] = {0}, ref[2] = {0};
        call6((void *)matmul_f32_range, (uint64_t)W, (uint64_t)a, (uint64_t)y, K, 0, M);

        int ok = 1;
        for (uint64_t r = 0; r < M; r++) {
            const int8_t *wq = (const int8_t *)(W + r * stride);
            float acc[8][4];
            memset(acc, 0, sizeof(acc));
            for (uint64_t bi = 0; bi < nb; bi++) {
                for (int rg = 0; rg < 8; rg++) {
                    for (int l = 0; l < 4; l++) {
                        uint64_t idx = bi * 32 + (uint64_t)rg * 4 + (uint64_t)l;
                        float wf = (float)wq[idx] * ws_eff[r][bi];
                        acc[rg][l] = fmaf(wf, a[idx], acc[rg][l]);
                    }
                }
            }
            ref[r] = reduce_8x4_avx2_tree(acc);
            if (f32_bits(y[r]) != f32_bits(ref[r])) ok = 0;
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "row0 got=0x%08x ref=0x%08x; row1 got=0x%08x ref=0x%08x",
                 f32_bits(y[0]), f32_bits(ref[0]), f32_bits(y[1]), f32_bits(ref[1]));
        report("matmul_f32_range: 8x4=32-lane AVX2 tree 0-ULP", ok, msg);
    }
}

int main(void) {
    printf("=== Phase 2 Kernel, Pre-Tokenizer & Bit-Exactness Suite ===\n");
    test_pretok_suite();
    test_tokenizer_p2b();
    test_q8_neg128_bitexact();
    test_fast_expf4_bitexact();
    test_avx2_32lane_trees();
    printf("\n=== Phase 2 Kernels Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

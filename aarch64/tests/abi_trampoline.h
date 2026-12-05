#ifndef ABI_TRAMPOLINE_H
#define ABI_TRAMPOLINE_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>

typedef struct __attribute__((aligned(16))) {
    void     *fn;        /*   0 */
    uint64_t  x[6];      /*   8..55 */
    uint64_t  x19_init;  /*  56: if != 0, override x19 sentinel */
    uint64_t  v[4][2];   /*  64..127 (q0..q3) */
    uint64_t  ret_x0;    /* 128 */
    uint64_t  ret_x1;    /* 136 */
    uint64_t  ret_v0[2]; /* 144..159 (q0) */
    uint64_t  ret_v1[2]; /* 160..175 (q1) */
    uint32_t  gpr_clob;  /* 176: bits 0..9=x19..x28, 10=x29, 11=x18, 12=sp */
    uint32_t  fpr_clob;  /* 180: bits 0..7=d8..d15 */
    uint64_t  sp_before; /* 184 */
    uint64_t  sp_after;  /* 192 */
    uint64_t  _pad;      /* 200 (total 208) */
} abi_call_t;

_Static_assert(offsetof(abi_call_t, fn)        ==   0, "fn offset");
_Static_assert(offsetof(abi_call_t, x)         ==   8, "x offset");
_Static_assert(offsetof(abi_call_t, x19_init)  ==  56, "x19_init offset");
_Static_assert(offsetof(abi_call_t, v)         ==  64, "v offset");
_Static_assert(offsetof(abi_call_t, ret_x0)    == 128, "ret_x0 offset");
_Static_assert(offsetof(abi_call_t, ret_x1)    == 136, "ret_x1 offset");
_Static_assert(offsetof(abi_call_t, ret_v0)    == 144, "ret_v0 offset");
_Static_assert(offsetof(abi_call_t, ret_v1)    == 160, "ret_v1 offset");
_Static_assert(offsetof(abi_call_t, gpr_clob)  == 176, "gpr_clob offset");
_Static_assert(offsetof(abi_call_t, fpr_clob)  == 180, "fpr_clob offset");
_Static_assert(offsetof(abi_call_t, sp_before) == 184, "sp_before offset");
_Static_assert(offsetof(abi_call_t, sp_after)  == 192, "sp_after offset");

extern void abi_trampoline(abi_call_t *call);

static inline void abi_set_s(abi_call_t *c, int idx, float val) {
    uint32_t bits = 0;
    memcpy(&bits, &val, 4);
    c->v[idx][0] = (uint64_t)bits;
    c->v[idx][1] = 0;
}

static inline void abi_set_d(abi_call_t *c, int idx, double val) {
    uint64_t bits = 0;
    memcpy(&bits, &val, 8);
    c->v[idx][0] = bits;
    c->v[idx][1] = 0;
}

static inline void abi_set_f4(abi_call_t *c, int idx, float a, float b, float d, float e) {
    float arr[4] = {a, b, d, e};
    memcpy(&c->v[idx][0], arr, 16);
}

static inline void abi_format_clobbers(uint32_t gpr_mask, uint32_t fpr_mask,
                                       char *buf, size_t cap) {
    static const char *const gpr_names[13] = {
        "x19", "x20", "x21", "x22", "x23",
        "x24", "x25", "x26", "x27", "x28",
        "x29", "x18", "sp"
    };
    size_t pos = 0;
    buf[0] = '\0';
    for (int i = 0; i < 13; i++) {
        if (gpr_mask & (1u << i)) {
            int n = snprintf(buf + pos, cap - pos, "%s%s", pos ? "," : "", gpr_names[i]);
            if (n > 0 && (size_t)n < cap - pos) pos += (size_t)n;
        }
    }
    for (int i = 0; i < 8; i++) {
        if (fpr_mask & (1u << i)) {
            int n = snprintf(buf + pos, cap - pos, "%sd%d", pos ? "," : "", 8 + i);
            if (n > 0 && (size_t)n < cap - pos) pos += (size_t)n;
        }
    }
}

#endif /* ABI_TRAMPOLINE_H */

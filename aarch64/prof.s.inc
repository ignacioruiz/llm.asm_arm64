// ============================================================================
// prof.s.inc — reusable ARM64 instrumentation macros (pure kernel timers).
//
// Primitive: CNTVCT_EL0 (generic virtual timer). No syscalls, ~2-3 ns per
// read, monotonic, frequency via CNTFRQ_EL0. Works on any Linux AArch64,
// incl. VMs and bare metal (Cobalt-100 etc.).
//
// Model: phases are strictly sequential. prof_lap(slot) attributes the time
// since the previous lap to that slot's bucket and re-arms the timestamp.
// Two contexts (prefill / decode) keep separate tables; prof_setctx switches.
//
// Usage in instrumented code:
//     .include "prof.s.inc"          (after constants.s.inc)
//     PROF_LAP P_QKV                 -> bl prof_lap (slot in x0)
//     PROF_SETCTX PROF_CTX_DECODE
// Guarded by --defsym PROF_ENABLED=1: without it the macros expand to
// nothing, so the production binary is bit-identical and overhead-free.
// ============================================================================

        .equ    PROF_CTX_PREFILL, 0
        .equ    PROF_CTX_DECODE,  1

// slot ids (per context)
        .equ    P_EMBED,      0
        .equ    P_ROPECS,     1
        .equ    P_INNORM,     2
        .equ    P_QKV,        3
        .equ    P_QKNORM,     4
        .equ    P_ROPE,       5
        .equ    P_KVCOPY,     6
        .equ    P_ATTN,       7
        .equ    P_OPROJ,      8
        .equ    P_POSTNORM,   9
        .equ    P_GATEUP,    10
        .equ    P_SILU,      11
        .equ    P_DOWN,      12
        .equ    P_FINALNORM, 13
        .equ    P_LMHEAD,    14
        .equ    P_SAMPLE,    15
        .equ    PROF_SLOTS,  20        // slack for project-specific additions

// externs provided by prof.s
        .ifndef PROF_INC_GUARD
        .equ    PROF_INC_GUARD, 1
        .extern prof_init
        .extern prof_lap
        .extern prof_setctx
        .extern prof_dump
        .endif

        .ifdef PROF_ENABLED
        .macro PROF_LAP slot
        mov     x0, #\slot
        bl      prof_lap
        .endm

        .macro PROF_SETCTX ctx
        mov     x0, #\ctx
        bl      prof_setctx
        .endm

        .macro PROF_INIT
        bl      prof_init
        .endm

        .macro PROF_DUMP
        bl      prof_dump
        .endm
        .else
        .macro PROF_LAP slot
        .endm
        .macro PROF_SETCTX ctx
        .endm
        .macro PROF_INIT
        .endm
        .macro PROF_DUMP
        .endm
        .endif

// ============================================================================
// aarch64/threads.s — Scalable Lock-Free Thread Pool (CLAIM_WORD + Dekker 1/2).
//
// ARMv8 RCsc Memory Model & Synchronization Proofs:
//   P1  Dispatch publish:
//       main writes payload (tp_W..tp_chunk), tp_claim_done=0, tp_join_wait=0
//       -> stlr init_claim, [tp_claim_word] (Release)
//       -> stlr new_gen, [tp_gen]           (Release)
//   P1' Worker consume:
//       ldar w8, [tp_gen] (Acquire) -> latch w21=w8 -> ldar [tp_stop]
//       -> tp_run_claims -> ldar/casal [tp_claim_word] (Acquire)
//       -> plain loads of payload (tp_W..tp_K, tp_chunk).
//   P2  Dekker 1 (worker sleep / main wake on tp_gen & tp_waiters):
//       worker: ATOM_ADD32(tp_waiters, +1) -> dmb ish -> ldar [tp_gen]
//       main:   stlr new_gen, [tp_gen]     -> dmb ish -> ldr [tp_waiters]
//       dmb ish on BOTH sides forbids worker missing new_gen while main
//       misses tp_waiters > 0.
//   P3  Dynamic chunk claiming (64-bit self-describing tp_claim_word):
//       [63:49] tag (new_gen & 0x7FFF) | [48] attn | [47:24] M | [23:0] next
//       Late/straggler workers observe tag != expected_tag or start >= M
//       and exit tp_run_claims without touching next-generation state.
//   P4  Completion & Dekker 2 (main join wait on tp_claim_done & tp_join_wait):
//       completer: writes disjoint output slice -> ATOM_ADD32(tp_claim_done, +count)
//                  (Release/Acquire RMW chain across chunks).
//                  If new_done == M: dmb ish -> ldr [tp_join_wait] -> tp_hal_wake.
//       main:      ATOM_SWP32(tp_join_wait, 1) -> dmb ish -> ldar [tp_claim_done]
//                  -> tp_hal_sleep if != M -> stlr 0, [tp_join_wait] -> re-check.
//       dmb ish on BOTH sides forbids completer missing tp_join_wait == 1 while
//       main misses tp_claim_done == M.
//   P5  Exit barrier: dmb ish on .all_done before returning to caller.
//
// PLATFORM SEAM: ZERO svc instructions and ZERO sys_* symbols; all OS/HW
// primitives live in tp_hal_* (tp_hal_linux.s / bare-metal HAL).
// LSE atomics (ldaddal, casal, swpal) by default; LL/SC fallback under
// --defsym A64_PORTABLE=1. Spin hint uses `isb` (never `yield`).
// ============================================================================

.ifdef A64_PORTABLE
        .arch   armv8-a
.else
        .arch   armv8.2-a+dotprod
.endif
        .include "constants.s.inc"

// ----------------------------------------------------------------------------
// Atomic RMW macros (LSE default; LL/SC fallback under A64_PORTABLE=1).
// NOTE: Under A64_PORTABLE=1, x16 and x17 (ip0/ip1) are used as scratch and
// NZCV may be modified; callers must not pass x16/x17 or alias rd with rval.
// ----------------------------------------------------------------------------
.macro ATOM_ADD32 rd, rval, raddr
.ifdef A64_PORTABLE
4:
        ldaxr   \rd, [\raddr]
        add     w16, \rd, \rval
        stlxr   w17, w16, [\raddr]
        cbnz    w17, 4b
.else
        ldaddal \rval, \rd, [\raddr]
.endif
.endm

.macro ATOM_CAS64 rcmp, rnew, raddr
.ifdef A64_PORTABLE
1:
        ldaxr   x16, [\raddr]
        cmp     x16, \rcmp
        b.ne    2f
        stlxr   w17, \rnew, [\raddr]
        cbnz    w17, 1b
        b       3f
2:
        clrex
        mov     \rcmp, x16
3:
.else
        casal   \rcmp, \rnew, [\raddr]
.endif
.endm

.macro ATOM_SWP32 rd, rval, raddr
.ifdef A64_PORTABLE
5:
        ldaxr   \rd, [\raddr]
        stlxr   w17, \rval, [\raddr]
        cbnz    w17, 5b
.else
        swpal   \rval, \rd, [\raddr]
.endif
.endm

        .text

        .global tp_init
        .global tp_shutdown
        .global tp_matmul_q8_0
        .global tp_matmul_q8il
        .global tp_matmul_q8b
        .global tp_gqa_attn
        .global tp_worker_entry             // entered by the HAL's worker start

        .extern tp_hal_spawn
        .extern tp_hal_sleep
        .extern tp_hal_wake
        .extern tp_hal_join
        .extern tp_hal_exit_worker
        .extern tp_hal_alloc_stack
        .extern tp_hal_free_stack
        .extern tp_hal_usable_cpus
        .extern matmul_q8_0_range
        .extern matmul_q8il_range
        .extern matmul_q8b_range
        .extern gqa_attn_range
        .extern quantize_x_q8_0
        .extern quantize_x_q8b

// ----------------------------------------------------------------------------
// Internal helper: void tp_calc_spin_ticks(uint64 n, uint64 usable)
// Computes cntvct spin budget:
//   * SPIN_LIMIT defined -> SPIN_LIMIT verbatim (for deterministic QA stress)
//   * n <= usable        -> 500 us = cntfrq_el0 / 2000  (clamped >= 1)
//   * n > usable         ->  50 us = cntfrq_el0 / 20000 (clamped >= 1)
// Frameless leaf (clobbers x8-x10).
// ----------------------------------------------------------------------------
        .type   tp_calc_spin_ticks, %function
tp_calc_spin_ticks:
.ifdef SPIN_LIMIT
        movz    x8, #(SPIN_LIMIT & 0xFFFF)
        movk    x8, #((SPIN_LIMIT >> 16) & 0xFFFF), lsl #16
.else
        mrs     x8, cntfrq_el0
        mov     x9, #2000                       // 500 us = freq / 2000
        mov     x10, #20000                     //  50 us = freq / 20000
        cmp     x0, x1                          // n <= usable ?
        csel    x9, x9, x10, ls
        udiv    x8, x8, x9
        cmp     x8, #1
        csinc   x8, x8, xzr, hs                 // clamp >= 1
.endif
        adrp    x9, tp_spin_ticks
        add     x9, x9, :lo12:tp_spin_ticks
        stlr    x8, [x9]
        ret
        .size   tp_calc_spin_ticks, . - tp_calc_spin_ticks

// ----------------------------------------------------------------------------
// uint64 tp_init(uint64 n_threads)   x0 = requested count (clamped [1, MAX])
// Returns actual initialized thread count (1..MAX_THREADS) in x0.
// ----------------------------------------------------------------------------
        .type   tp_init, %function
tp_init:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]

        cmp     x0, #1
        b.hs    tp_init.chk_max
        mov     x0, #1
tp_init.chk_max:
        cmp     x0, #MAX_THREADS
        b.ls    tp_init.n_ok
        mov     x0, #MAX_THREADS
tp_init.n_ok:
        mov     x20, x0                         // x20 = target total threads

        // If a pool is already active, tear it down cleanly before re-init.
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]
        cmp     x9, #1
        b.ls    tp_init.no_prev
        bl      tp_shutdown
tp_init.no_prev:
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        mov     x9, #1
        str     x9, [x8]
        adrp    x9, tp_gen
        add     x9, x9, :lo12:tp_gen
        str     wzr, [x9]
        adrp    x9, tp_stop
        add     x9, x9, :lo12:tp_stop
        str     wzr, [x9]
        adrp    x9, tp_waiters
        add     x9, x9, :lo12:tp_waiters
        str     wzr, [x9]
        adrp    x9, tp_claim_word
        add     x9, x9, :lo12:tp_claim_word
        str     xzr, [x9]
        adrp    x9, tp_claim_done
        add     x9, x9, :lo12:tp_claim_done
        str     wzr, [x9]
        adrp    x9, tp_join_wait
        add     x9, x9, :lo12:tp_join_wait
        str     wzr, [x9]
        adrp    x9, tp_job_kind
        add     x9, x9, :lo12:tp_job_kind
        str     wzr, [x9]

        // Clear per-worker 128B-strided ctid slots and stack pointers
        adrp    x12, tp_ctids
        add     x12, x12, :lo12:tp_ctids
        adrp    x13, tp_stacks
        add     x13, x13, :lo12:tp_stacks
        mov     x10, #0
tp_init.clr_lp:
        cmp     x10, #MAX_THREADS
        b.hs    tp_init.clr_done
        lsl     x11, x10, #7                    // tid * 128
        str     wzr, [x12, x11]
        str     xzr, [x13, x10, lsl #3]
        add     x10, x10, #1
        b       tp_init.clr_lp
tp_init.clr_done:

        bl      tp_hal_usable_cpus              // x0 = usable CPUs (>= 1)
        cmp     x0, #1
        csinc   x23, x0, xzr, hs                // x23 = max(usable, 1)

        // Compute spin budget before spawning workers so early workers observe it
        mov     x0, x20
        mov     x1, x23
        bl      tp_calc_spin_ticks

        mov     x19, #1                         // worker tid = 1..n-1
        cmp     x20, #1
        b.ls    tp_init.done                    // single thread: no workers

tp_init.spawn_lp:
        cmp     x19, x20
        b.hs    tp_init.done

        mov     x0, #WORKER_STACK_SIZE
        bl      tp_hal_alloc_stack
        tbnz    x0, #63, tp_init.done           // alloc failed -> keep spawned workers

        mov     x21, x0                         // x21 = stack_base
        adrp    x8, tp_stacks
        add     x8, x8, :lo12:tp_stacks
        str     x21, [x8, x19, lsl #3]          // tp_stacks[tid] = stack_base

        // Mark worker slot alive before clone so tp_shutdown always observes ctid=1
        adrp    x8, tp_ctids
        add     x8, x8, :lo12:tp_ctids
        lsl     x9, x19, #7                     // tid * 128
        add     x22, x8, x9                     // x22 = &tp_ctids[tid]
        mov     w10, #1
        stlr    w10, [x22]

        // tid stored at stack top - 16 (SP stays 16-aligned)
        mov     x1, #WORKER_STACK_SIZE
        add     x1, x21, x1
        sub     x1, x1, #16
        str     x19, [x1]

        mov     x0, x19                         // tid (x1 = stack_top)
        mov     x2, x22                         // ctid = &tp_ctids[tid]
        bl      tp_hal_spawn                    // CHILD never returns; parent: 0 / -1
        tbnz    x0, #63, tp_init.spawn_fail     // parent: failure -> free stack & stop
        add     x19, x19, #1
        b       tp_init.spawn_lp

tp_init.spawn_fail:
        str     wzr, [x22]                      // clear tp_ctids[tid]
        adrp    x8, tp_stacks
        add     x8, x8, :lo12:tp_stacks
        str     xzr, [x8, x19, lsl #3]          // clear tp_stacks[tid]
        mov     x0, x21
        mov     x1, #WORKER_STACK_SIZE
        bl      tp_hal_free_stack
tp_init.done:
        // Recompute spin budget if actual_n != target_n (partial spawn failure)
        cmp     x19, x20
        b.eq    tp_init.ticks_ok
        mov     x0, x19
        mov     x1, x23
        bl      tp_calc_spin_ticks
tp_init.ticks_ok:
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        str     x19, [x8]                       // actual active thread count
        mov     x0, x19                         // return actual tp_n_threads
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size   tp_init, . - tp_init

// ----------------------------------------------------------------------------
// Worker entry — runs on its private stack; tid popped from stack top.
// ----------------------------------------------------------------------------
        .type   tp_worker_entry, %function
tp_worker_entry:
        mov     x29, #0
        ldr     x20, [sp]                       // x20 = worker tid (slot at top-16)
        mov     x21, #0                         // x21 = my_gen
        adrp    x25, tp_waiters
        add     x25, x25, :lo12:tp_waiters
        adrp    x26, tp_spin_ticks
        add     x26, x26, :lo12:tp_spin_ticks
        adrp    x27, tp_gen
        add     x27, x27, :lo12:tp_gen

tp_worker_entry.wait:
        ldr     x23, [x26]                      // time-bounded spin budget (cntvct ticks)
        mrs     x22, cntvct_el0                 // t0
tp_worker_entry.spin_lp:
        ldar    w8, [x27]                       // pair P1': acquire tp_gen
        cmp     w8, w21
        b.ne    tp_worker_entry.got_job
        cbz     x23, tp_worker_entry.sleep_prep
        isb                                     // spin hint (replaces NOP yield)
        mrs     x9, cntvct_el0
        sub     x9, x9, x22
        cmp     x9, x23
        b.lo    tp_worker_entry.spin_lp

tp_worker_entry.sleep_prep:
        // Spin budget exhausted: register sleeper + Dekker 1 fence before re-checking tp_gen
        mov     w10, #1
        ATOM_ADD32 w11, w10, x25                // tp_waiters++ (acquire-release)
        dmb     ish                             // Dekker 1 fence: order waiters++ before ldar tp_gen
        ldar    w8, [x27]
        cmp     w8, w21
        b.ne    tp_worker_entry.unwait
        mov     x0, x27                         // uaddr = &tp_gen
        mov     w1, w21                         // val = my_gen
        bl      tp_hal_sleep
tp_worker_entry.unwait:
        mov     w10, #-1
        ATOM_ADD32 w11, w10, x25                // tp_waiters-- (acquire-release)
        b       tp_worker_entry.wait

tp_worker_entry.got_job:
        // Latch the EXACT generation observed by ldar [tp_gen] BEFORE checking
        // tp_stop, so a concurrent tp_shutdown cannot advance tp_gen past a
        // stale tp_stop==0 read.
        mov     w21, w8
        adrp    x9, tp_stop
        add     x9, x9, :lo12:tp_stop
        ldar    w8, [x9]                        // ordered after spin_lp's ldar [tp_gen]
        cbnz    w8, tp_worker_entry.exit

        and     w0, w21, #0x7FFF                // expected_tag = my_gen & 0x7FFF
        bl      tp_run_claims
        b       tp_worker_entry.wait

tp_worker_entry.exit:
        bl      tp_hal_exit_worker              // never returns
        brk     #0x100
        .size   tp_worker_entry, . - tp_worker_entry

// ----------------------------------------------------------------------------
// Internal helper: void tp_run_claims(uint32 expected_tag)   w0 = expected_tag
// Dynamically claims [start, end) chunks from 64-bit tp_claim_word via CAS,
// dispatches by tp_job_kind (0=q8_0, 1=gqa_attn, 2=q8il, 3=q8b), and updates
// tp_claim_done. If this chunk completes M total items, performs Dekker 2 wake.
// Preserves x19-x29, d8-d15 per AAPCS64.
// ----------------------------------------------------------------------------
        .type   tp_run_claims, %function
tp_run_claims:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]

        mov     w19, w0                         // w19 = expected_tag (15-bit)
        adrp    x22, tp_claim_word
        add     x22, x22, :lo12:tp_claim_word
        adrp    x23, tp_claim_done
        add     x23, x23, :lo12:tp_claim_done
        adrp    x24, tp_join_wait
        add     x24, x24, :lo12:tp_join_wait

tp_run_claims.lp:
        ldar    x8, [x22]                       // acquire tp_claim_word
tp_run_claims.cas_lp:
        lsr     x9, x8, #49                     // [63:49] tag
        cmp     w9, w19
        b.ne    tp_run_claims.ret               // stale or next-gen job -> exit safely

        ubfx    x20, x8, #24, #24               // [47:24] M
        and     x11, x8, #0xFFFFFF              // [23:0]  start = next
        cmp     x11, x20
        b.hs    tp_run_claims.ret               // all chunks claimed

        adrp    x12, tp_chunk
        add     x12, x12, :lo12:tp_chunk
        ldr     x12, [x12]                      // chunk size
        add     x13, x11, x12                   // end = start + chunk
        cmp     x13, x20
        csel    x13, x20, x13, hi               // clamp end <= M

        bic     x12, x8, #0xFFFFFF
        orr     x12, x12, x13                   // new_word = (old & ~0xFFFFFF) | end
        mov     x14, x8
        ATOM_CAS64 x14, x12, x22
        cmp     x14, x8
        b.eq    tp_run_claims.claimed
        mov     x8, x14                         // retry with observed value
        b       tp_run_claims.cas_lp

tp_run_claims.claimed:
        // Exclusively own [start=x11, end=x13). Save count in callee-saved x21.
        sub     x21, x13, x11                   // count = end - start (>= 1)
        adrp    x9, tp_W
        add     x9, x9, :lo12:tp_W
        ldr     x0, [x9]                        // tp_W (or layer_kv_base)
        ldr     x1, [x9, #8]                    // tp_x (or pos, or B_M_packed)
        ldr     x2, [x9, #16]                   // tp_out (or scale_gqa_packed)
        ldr     w10, [x9, #40]                  // tp_job_kind
        cmp     w10, #1
        b.eq    tp_run_claims.do_attn
        ldr     x3, [x9, #32]                   // tp_K (offset +32 from tp_W)
        mov     x4, x11                         // r0 = start
        mov     x5, x13                         // r1 = end
        cmp     w10, #2
        b.eq    tp_run_claims.do_q8il
        cmp     w10, #3
        b.eq    tp_run_claims.do_q8b
        mov     x1, #0                          // x unused by Q8 matmul path
        bl      matmul_q8_0_range
        b       tp_run_claims.chunk_done

tp_run_claims.do_q8il:
        mov     x1, #0                          // x unused by Q8IL matmul path
        bl      matmul_q8il_range
        b       tp_run_claims.chunk_done

tp_run_claims.do_q8b:
        bl      matmul_q8b_range                // x1 = tp_x = B_M_packed
        b       tp_run_claims.chunk_done

tp_run_claims.do_attn:
        mov     x3, x11                         // h0 = start
        mov     x4, x13                         // h1 = end
        bl      gqa_attn_range

tp_run_claims.chunk_done:
        ATOM_ADD32 w9, w21, x23                 // w9 = old tp_claim_done; adds count
        add     w9, w9, w21                     // new_done = old + count
        cmp     w9, w20                         // new_done == M ?
        b.ne    tp_run_claims.lp
        dmb     ish                             // Dekker 2 fence: order claim_done add before ldr join_wait
        ldr     w10, [x24]                      // tp_join_wait
        cbz     w10, tp_run_claims.lp
        mov     x0, x23                         // uaddr = &tp_claim_done
        bl      tp_hal_wake
        b       tp_run_claims.lp

tp_run_claims.ret:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size   tp_run_claims, . - tp_run_claims

// ----------------------------------------------------------------------------
// Internal helper: void tp_dispatch_and_join(uint64 M, uint64 is_attn)
//   x0 = M (1..0xFFFFFF), x1 = is_attn (0 or 1).
// Expects tp_W..tp_K and tp_chunk already stored. Publishes CLAIM_WORD and
// tp_gen, wakes workers via Dekker 1, participates in claiming, then waits via
// time-bounded spin + Dekker 2 futex on tp_claim_done == M.
// ----------------------------------------------------------------------------
        .type   tp_dispatch_and_join, %function
tp_dispatch_and_join:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]

        mov     x19, x0                         // x19 = M
        adrp    x20, tp_claim_done
        add     x20, x20, :lo12:tp_claim_done
        adrp    x21, tp_join_wait
        add     x21, x21, :lo12:tp_join_wait

        str     wzr, [x20]                      // tp_claim_done = 0
        str     wzr, [x21]                      // tp_join_wait = 0

        adrp    x8, tp_gen
        add     x8, x8, :lo12:tp_gen
        ldr     w9, [x8]
        add     w9, w9, #1                      // new_gen = tp_gen + 1
        and     x24, x9, #0x7FFF                // tag = new_gen & 0x7FFF

        // init_claim = (tag << 49) | (is_attn << 48) | (M << 24) | 0
        lsl     x10, x24, #49
        and     x11, x1, #1
        lsl     x11, x11, #48
        orr     x10, x10, x11
        orr     x10, x10, x19, lsl #24

        adrp    x12, tp_claim_word
        add     x12, x12, :lo12:tp_claim_word
        stlr    x10, [x12]                      // P1: release payload, claim_done=0, CLAIM_WORD
        stlr    w9, [x8]                        // P1: release new_gen

        // Dekker 1: full barrier before checking tp_waiters
        dmb     ish
        adrp    x12, tp_waiters
        add     x12, x12, :lo12:tp_waiters
        ldr     w13, [x12]
        cbz     w13, tp_dispatch_and_join.participate
        mov     x0, x8                          // uaddr = &tp_gen
        bl      tp_hal_wake

tp_dispatch_and_join.participate:
        mov     w0, w24                         // expected_tag
        bl      tp_run_claims

        // Dekker 2: time-bounded spin, then main-thread futex sleep on tp_claim_done
        adrp    x8, tp_spin_ticks
        add     x8, x8, :lo12:tp_spin_ticks
        ldr     x23, [x8]
tp_dispatch_and_join.join_wait:
        mrs     x22, cntvct_el0                 // t0
tp_dispatch_and_join.join_spin:
        ldar    w8, [x20]                       // acquire tp_claim_done
        cmp     w8, w19
        b.eq    tp_dispatch_and_join.all_done
        cbz     x23, tp_dispatch_and_join.join_sleep
        isb
        mrs     x9, cntvct_el0
        sub     x9, x9, x22
        cmp     x9, x23
        b.lo    tp_dispatch_and_join.join_spin

tp_dispatch_and_join.join_sleep:
        mov     w9, #1
        ATOM_SWP32 w10, w9, x21                 // tp_join_wait = 1 (acquire-release)
        dmb     ish                             // Dekker 2 fence: order join_wait=1 before ldar claim_done
        ldar    w8, [x20]
        cmp     w8, w19
        b.eq    tp_dispatch_and_join.unjoin
        mov     x0, x20                         // uaddr = &tp_claim_done
        mov     w1, w8                          // val = observed tp_claim_done
        bl      tp_hal_sleep
tp_dispatch_and_join.unjoin:
        stlr    wzr, [x21]                      // tp_join_wait = 0
        b       tp_dispatch_and_join.join_wait

tp_dispatch_and_join.all_done:
        dmb     ish                             // P5: full barrier before returning
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size   tp_dispatch_and_join, . - tp_dispatch_and_join

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// Signals all workers to exit, joins via tp_hal_join(&tp_ctids[tid]), frees
// worker stacks, and resets pool state to 1 thread.
// ----------------------------------------------------------------------------
        .type   tp_shutdown, %function
tp_shutdown:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]

        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x20, [x8]
        cmp     x20, #1
        b.ls    tp_shutdown.ret

        adrp    x9, tp_stop
        add     x9, x9, :lo12:tp_stop
        mov     w10, #1
        str     w10, [x9]                       // tp_stop = 1 (released by stlr tp_gen)

        adrp    x9, tp_gen
        add     x9, x9, :lo12:tp_gen
        ldr     w11, [x9]
        add     w11, w11, #1
        stlr    w11, [x9]                       // release-publish stop + new_gen
        dmb     ish                             // Dekker 1 fence before waking sleepers
        mov     x0, x9                          // uaddr = &tp_gen
        bl      tp_hal_wake

        // Join every worker tid = 1..N-1 (128-byte stride for tp_ctids)
        mov     x19, #1
        adrp    x21, tp_ctids
        add     x21, x21, :lo12:tp_ctids
        add     x21, x21, #128                  // &tp_ctids[1]
        adrp    x22, tp_stacks
        add     x22, x22, :lo12:tp_stacks
        add     x22, x22, #8                    // &tp_stacks[1]
tp_shutdown.join_lp:
        cmp     x19, x20
        b.hs    tp_shutdown.join_done
        mov     x0, x21                         // &tp_ctids[tid]
        bl      tp_hal_join
        ldr     x0, [x22]                       // tp_stacks[tid]
        cbz     x0, tp_shutdown.next_tid
        str     xzr, [x22]
        mov     x1, #WORKER_STACK_SIZE
        bl      tp_hal_free_stack
tp_shutdown.next_tid:
        add     x19, x19, #1
        add     x21, x21, #128
        add     x22, x22, #8
        b       tp_shutdown.join_lp

tp_shutdown.join_done:
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        mov     x9, #1
        str     x9, [x8]
        adrp    x8, tp_stop
        add     x8, x8, :lo12:tp_stop
        str     wzr, [x8]
        adrp    x8, tp_waiters
        add     x8, x8, :lo12:tp_waiters
        str     wzr, [x8]
        adrp    x8, tp_gen
        add     x8, x8, :lo12:tp_gen
        str     wzr, [x8]
        adrp    x8, tp_claim_word
        add     x8, x8, :lo12:tp_claim_word
        str     xzr, [x8]
        adrp    x8, tp_claim_done
        add     x8, x8, :lo12:tp_claim_done
        str     wzr, [x8]
        adrp    x8, tp_join_wait
        add     x8, x8, :lo12:tp_join_wait
        str     wzr, [x8]
        adrp    x8, tp_job_kind
        add     x8, x8, :lo12:tp_job_kind
        str     wzr, [x8]
tp_shutdown.ret:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size   tp_shutdown, . - tp_shutdown

// ----------------------------------------------------------------------------
// Internal helper: void tp_store_q8_chunk(uint64 M, uint64 N)
// Computes chunk = align4(max(16, ceil(M / (4 * N)))) so every worker chunk
// starts on a 4-row q8il panel boundary, and stores it to tp_chunk.
// Frameless leaf (clobbers x8-x11).
// ----------------------------------------------------------------------------
        .type   tp_store_q8_chunk, %function
tp_store_q8_chunk:
        lsl     x9, x1, #2                      // denom = 4 * N
        sub     x10, x9, #1
        add     x10, x0, x10
        udiv    x10, x10, x9
        cmp     x10, #16
        mov     x11, #16
        csel    x10, x11, x10, lo
        add     x10, x10, #3
        and     x10, x10, #-4                   // 4-row panel aligned
        adrp    x8, tp_chunk
        add     x8, x8, :lo12:tp_chunk
        str     x10, [x8]
        ret
        .size   tp_store_q8_chunk, . - tp_store_q8_chunk

// ----------------------------------------------------------------------------
// Internal shared body for tp_matmul_q8_0 (w5=0) and tp_matmul_q8il (w5=2).
// x0=W, x1=x, x2=out, x3=M, x4=K, w5=job_kind
// ----------------------------------------------------------------------------
        .type   tp_matmul_q8_common, %function
tp_matmul_q8_common:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]

        // Quantize x ONCE for all workers
        mov     w19, w5                         // job_kind (0 or 2)
        mov     x20, x0                         // W
        mov     x21, x2                         // out
        mov     x22, x3                         // M
        mov     x23, x4                         // K
        mov     x0, x1                          // x
        mov     x1, x23                         // K
        bl      quantize_x_q8_0

        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]                        // n_threads
        cmp     x9, #1
        b.le    tp_matmul_q8_common.single
        cbz     x22, tp_matmul_q8_common.single // M == 0 -> single
        lsr     x10, x22, #24
        cbnz    x10, tp_matmul_q8_common.single // M > 0xFFFFFF -> single

        adrp    x8, tp_W
        add     x8, x8, :lo12:tp_W
        str     x20, [x8]                       // tp_W
        str     xzr, [x8, #8]                   // tp_x (unused by Q8/Q8IL path)
        str     x21, [x8, #16]                  // tp_out
        str     x22, [x8, #24]                  // tp_M
        str     x23, [x8, #32]                  // tp_K
        str     w19, [x8, #40]                  // tp_job_kind (0 or 2)

        mov     x0, x22                         // M
        mov     x1, x9                          // N
        bl      tp_store_q8_chunk

        mov     x0, x22                         // M
        mov     x1, #0                          // is_attn = 0
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        b       tp_dispatch_and_join

tp_matmul_q8_common.single:
        mov     x0, x20                         // W
        mov     x1, #0                          // x (unused by Q8/Q8IL path)
        mov     x2, x21                         // out
        mov     x3, x23                         // K
        mov     x4, #0                          // r0 = 0
        mov     x5, x22                         // r1 = M
        cmp     w19, #0
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        b.ne    matmul_q8il_range
        b       matmul_q8_0_range
        .size   tp_matmul_q8_common, . - tp_matmul_q8_common

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out,
//                     uint64 M, uint64 K)
// x0=W, x1=x, x2=out, x3=M, x4=K
// ----------------------------------------------------------------------------
        .type   tp_matmul_q8_0, %function
tp_matmul_q8_0:
        mov     w5, #0
        b       tp_matmul_q8_common
        .size   tp_matmul_q8_0, . - tp_matmul_q8_0

// ----------------------------------------------------------------------------
// void tp_matmul_q8il(const void *W_il, const float *x, float *out,
//                     uint64 M, uint64 K)
// x0=W_il, x1=x, x2=out, x3=M, x4=K
// ----------------------------------------------------------------------------
        .type   tp_matmul_q8il, %function
tp_matmul_q8il:
        mov     w5, #2
        b       tp_matmul_q8_common
        .size   tp_matmul_q8il, . - tp_matmul_q8il

// ----------------------------------------------------------------------------
// void tp_matmul_q8b(const void *W_il, const float *X_batch, float *out,
//                    uint64 B_M_packed, uint64 K)
// x0=W_il, x1=X_batch, x2=out, x3=(B<<32)|M, x4=K
// ----------------------------------------------------------------------------
        .type   tp_matmul_q8b, %function
tp_matmul_q8b:
        lsr     x9, x3, #32                     // B = B_M_packed >> 32
        mov     w10, w3                         // M = B_M_packed & 0xFFFFFFFF
        cbz     x9, tp_matmul_q8b.early_ret
        cbz     x10, tp_matmul_q8b.early_ret

        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]

        mov     x19, x0                         // W_il
        mov     x20, x3                         // B_M_packed
        mov     x21, x2                         // out
        mov     x22, x10                        // M
        mov     x23, x4                         // K

        // Quantize X_batch[0..B-1] ONCE for all workers
        mov     x0, x1                          // X_batch
        mov     x1, x9                          // B
        mov     x2, x23                         // K
        bl      quantize_x_q8b

        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]                        // n_threads
        cmp     x9, #1
        b.le    tp_matmul_q8b.single
        lsr     x10, x22, #24
        cbnz    x10, tp_matmul_q8b.single       // M > 0xFFFFFF -> single

        adrp    x8, tp_W
        add     x8, x8, :lo12:tp_W
        str     x19, [x8]                       // tp_W = W_il
        str     x20, [x8, #8]                   // tp_x = B_M_packed
        str     x21, [x8, #16]                  // tp_out = out
        str     x22, [x8, #24]                  // tp_M = M
        str     x23, [x8, #32]                  // tp_K = K
        mov     w10, #3
        str     w10, [x8, #40]                  // tp_job_kind = 3 (q8b)

        mov     x0, x22                         // M
        mov     x1, x9                          // N
        bl      tp_store_q8_chunk

        mov     x0, x22                         // M
        mov     x1, #0                          // is_attn = 0
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        b       tp_dispatch_and_join

tp_matmul_q8b.single:
        mov     x0, x19                         // W_il
        mov     x1, x20                         // B_M_packed
        mov     x2, x21                         // out
        mov     x3, x23                         // K
        mov     x4, #0                          // r0 = 0
        mov     x5, x22                         // r1 = M
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        b       matmul_q8b_range

tp_matmul_q8b.early_ret:
        ret
        .size   tp_matmul_q8b, . - tp_matmul_q8b

// ----------------------------------------------------------------------------
// void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                  uint64 n_heads)
// x0..x3. Dispatches GQA attention across the pool (is_attn = 1, chunk = 1).
// ----------------------------------------------------------------------------
        .type   tp_gqa_attn, %function
tp_gqa_attn:
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]
        cmp     x9, #1
        b.le    tp_gqa_attn.single
        cbz     x3, tp_gqa_attn.single          // n_heads == 0 -> single
        lsr     x10, x3, #24
        cbnz    x10, tp_gqa_attn.single         // n_heads > 0xFFFFFF -> single

        adrp    x8, tp_W
        add     x8, x8, :lo12:tp_W
        str     x0, [x8]                        // tp_W = layer_kv_base
        str     x1, [x8, #8]                    // tp_x = pos
        str     x2, [x8, #16]                   // tp_out = scale_gqa_packed
        str     x3, [x8, #24]                   // tp_M = n_heads
        str     xzr, [x8, #32]                  // tp_K = 0
        mov     w10, #1
        str     w10, [x8, #40]                  // tp_job_kind = 1 (gqa_attn)

        mov     x10, #1
        adrp    x8, tp_chunk
        add     x8, x8, :lo12:tp_chunk
        str     x10, [x8]                       // chunk = 1 head

        mov     x0, x3                          // M = n_heads
        mov     x1, #1                          // is_attn = 1
        b       tp_dispatch_and_join

tp_gqa_attn.single:
        mov     x4, x3                          // h1 = n_heads
        mov     x3, #0                          // h0 = 0
        b       gqa_attn_range
        .size   tp_gqa_attn, . - tp_gqa_attn

// ----------------------------------------------------------------------------
// 128-byte cache-line-separated .bss layout (zero false sharing on Apple/Neoverse)
// ----------------------------------------------------------------------------
        .bss
        // Line 0: read-mostly dispatch metadata (tp_W..tp_job_kind contiguous at +0..+40)
        .balign 128
tp_gen:         .space 4
tp_stop:        .space 4
tp_n_threads:   .space 8
tp_spin_ticks:  .space 8
tp_chunk:       .space 8
tp_W:           .space 8
tp_x:           .space 8
tp_out:         .space 8
tp_M:           .space 8
tp_K:           .space 8
tp_job_kind:    .space 4

        // Line 1: Dekker 1 worker sleeper count
        .balign 128
tp_waiters:     .space 4

        // Line 2: Self-describing 64-bit dynamic claim word
        .balign 128
tp_claim_word:  .space 8

        // Line 3: Completed rows/heads count & Dekker 2 join futex word
        .balign 128
tp_claim_done:  .space 4

        // Line 4: Dekker 2 main-thread sleeping flag
        .balign 128
tp_join_wait:   .space 4

        // Line 5: Worker stacks and 128B-strided CLONE_CHILD_CLEARTID words
        .balign 128
tp_stacks:      .space MAX_THREADS * 8
        .balign 128
tp_ctids:       .space MAX_THREADS * 128

        .section .note.GNU-stack,"",@progbits

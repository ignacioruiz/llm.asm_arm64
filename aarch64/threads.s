// ============================================================================
// aarch64/threads.s — Zero-libc Linux clone() + futex() thread pool.
// Port of shared/threads.asm WITH THE MEMORY-MODEL REWORK (the #1 porting
// hazard in notes/03): the x86 original relies on TSO for its lock-free
// completion protocol ("plain TSO release store" + Dekker fence). AArch64 is
// weakly ordered, so every inter-thread site below carries an explicit
// acquire/release pairing:
//
//   P1  main:   arg stores (tp_W..tp_K)  -> stlxr gen (release publish)
//   P1' worker: ldar gen (acquire)       -> arg loads
//   P2  worker: stlr done_arr[tid]=gen   -> (release) signals payload done
//   P2' main:   ldar done_arr[tid]       -> (acquire) then reads outputs
//   P3  gen increment: ldaxr/stlxr loop  (atomic + release)
//   P4  waiters inc/dec: ldaxr/stlxr loop (atomic)
//   P5  all_done: dmb ish                -> belt-and-braces before returning
//
// PLATFORM SEAM (2026-12-01, notes/07 §4.6): this file contains NO syscall.
// The four things the pool needs from the platform live in a HAL object:
// tp_hal_spawn (start a worker on a private stack), tp_hal_sleep /
// tp_hal_wake (the blocking pair behind the spin-then-sleep protocol) and
// tp_hal_exit_worker. Linux links tp_hal_linux.s (clone + futex); the bare-
// metal build links tp_hal_bm.s (PSCI CPU_ON + wfe/sev) and this file stays
// byte-for-byte the same.
//
// NOTE: LDAR/STLR take base-register-only addressing — no reg offsets.
// Any site changed here must keep its "pair:" annotation (PORTING.md §6).
// ============================================================================
        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .ifndef SPIN_LIMIT
        .equ    SPIN_LIMIT, 200000
        .endif

        .text

        .global tp_init
        .global tp_shutdown
        .global tp_matmul_q8_0
        .global tp_gqa_attn
        .global tp_worker_entry             // entered by the HAL's worker start

        .extern tp_hal_spawn
        .extern tp_hal_sleep
        .extern tp_hal_wake
        .extern tp_hal_exit_worker
        .extern tp_hal_alloc_stack
        .extern tp_hal_free_stack
        .extern matmul_q8_0_range
        .extern gqa_attn_range
        .extern quantize_x_q8_0

// ----------------------------------------------------------------------------
// uint64 tp_init(uint64 n_threads)   x0 = requested count (clamped [1, MAX])
// Returns actual initialized thread count (1..MAX_THREADS) in x0.
// ----------------------------------------------------------------------------
        .type   tp_init, %function
tp_init:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]

        cmp     x0, #1
        b.hs    tp_init.chk_max
        mov     x0, #1
tp_init.chk_max:
        cmp     x0, #MAX_THREADS
        b.ls    tp_init.n_ok
        mov     x0, #MAX_THREADS
tp_init.n_ok:
        mov     x20, x0                          // x20 = target total threads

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

        // clear per-worker completion, ctid, and stack tracking arrays
        adrp    x9, tp_done_arr
        add     x9, x9, :lo12:tp_done_arr
        adrp    x12, tp_ctids
        add     x12, x12, :lo12:tp_ctids
        adrp    x13, tp_stacks
        add     x13, x13, :lo12:tp_stacks
        mov     x10, #0
tp_init.clr_lp:
        cmp     x10, #MAX_THREADS
        b.hs    tp_init.clr_done
        lsl     x11, x10, #6                    // tid * 64
        str     wzr, [x9, x11]
        str     wzr, [x12, x11]
        str     xzr, [x13, x10, lsl #3]
        add     x10, x10, #1
        b       tp_init.clr_lp
tp_init.clr_done:

        mov     x19, #1                          // worker tid = 1..n-1
        cmp     x20, #1
        b.ls    tp_init.done                     // single thread: no workers

tp_init.spawn_lp:
        cmp     x19, x20
        b.hs    tp_init.done

        mov     x0, #WORKER_STACK_SIZE
        bl      tp_hal_alloc_stack
        tbnz    x0, #63, tp_init.done            // alloc failed -> keep spawned workers

        mov     x21, x0                          // x21 = stack_base
        adrp    x8, tp_stacks
        add     x8, x8, :lo12:tp_stacks
        str     x21, [x8, x19, lsl #3]           // tp_stacks[tid] = stack_base

        // Mark worker slot alive before clone so tp_shutdown always observes ctid=1
        adrp    x8, tp_ctids
        add     x8, x8, :lo12:tp_ctids
        lsl     x9, x19, #6
        add     x22, x8, x9                      // x22 = &tp_ctids[tid]
        mov     w10, #1
        stlr    w10, [x22]

        // tid stored at stack top - 16 (SP stays 16-aligned)
        mov     x1, #WORKER_STACK_SIZE
        add     x1, x21, x1
        sub     x1, x1, #16
        str     x19, [x1]

        mov     x0, x19                          // tid (x1 = stack_top)
        mov     x2, x22                          // ctid = &tp_ctids[tid]
        bl      tp_hal_spawn                     // CHILD never returns; parent: 0 / -1
        tbnz    x0, #63, tp_init.spawn_fail      // parent: failure -> free stack & stop
        add     x19, x19, #1
        b       tp_init.spawn_lp

tp_init.spawn_fail:
        str     wzr, [x22]                       // clear tp_ctids[tid]
        adrp    x8, tp_stacks
        add     x8, x8, :lo12:tp_stacks
        str     xzr, [x8, x19, lsl #3]           // clear tp_stacks[tid]
        mov     x0, x21
        mov     x1, #WORKER_STACK_SIZE
        bl      tp_hal_free_stack
tp_init.done:
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        str     x19, [x8]                        // actual active thread count
        mov     x0, x19                          // return actual tp_n_threads
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size   tp_init, . - tp_init

// ----------------------------------------------------------------------------
// Worker entry — runs on its private stack; tid popped from stack top.
// ----------------------------------------------------------------------------
        .type   tp_worker_entry, %function
tp_worker_entry:
        mov     x29, #0
        ldr     x20, [sp]                        // x20 = worker tid (slot at top-16)
        mov     x21, #0                          // x21 = my_gen
        adrp    x27, tp_gen
        add     x27, x27, :lo12:tp_gen
        adrp    x26, tp_done_arr
        add     x26, x26, :lo12:tp_done_arr
        mov     w23, #(SPIN_LIMIT & 0xFFFF)      // spin budget (default 200000)
        movk    w23, #(SPIN_LIMIT >> 16), lsl #16

tp_init.worker_wait:
        mov     w22, w23                         // spin budget
tp_init.spin_lp:
        ldar    w8, [x27]                        // pair P1': acquire gen
        cmp     w8, w21
        b.ne    tp_init.got_job
        cbz     w22, tp_init.sleep_prep
        yield
        sub     w22, w22, #1
        b       tp_init.spin_lp
tp_init.sleep_prep:
        // budget exhausted: register as sleeper then futex-wait
        adrp    x9, tp_waiters
        add     x9, x9, :lo12:tp_waiters
tp_init.w_inc:
        ldaxr   w11, [x9]
        add     w11, w11, #1
        stlxr   w12, w11, [x9]                   // pair P4: atomic waiters++
        cbnz    w12, tp_init.w_inc
        dmb     ish                              // Dekker fence: order waiters++ before ldar gen
        ldar    w8, [x27]                        // re-check after registering
        cmp     w8, w21
        b.ne    tp_init.unwait
        mov     x0, x27                          // uaddr = &tp_gen
        mov     x1, x21                          // val = my_gen
        bl      tp_hal_sleep
tp_init.unwait:
        adrp    x9, tp_waiters
        add     x9, x9, :lo12:tp_waiters
tp_init.w_dec:
        ldaxr   w11, [x9]
        sub     w11, w11, #1
        stlxr   w12, w11, [x9]                   // pair P4: atomic waiters--
        cbnz    w12, tp_init.w_dec
        b       tp_init.worker_wait

tp_init.got_job:
        adrp    x9, tp_stop
        add     x9, x9, :lo12:tp_stop
        ldar    w8, [x9]                         // acquire stop (ordered vs gen)
        cbnz    w8, tp_init.worker_exit
        ldar    w8, [x27]                        // pair P1': re-acquire gen
        mov     w21, w8                          // latch new generation

        // deterministic ceiling-balanced slice [r0, r1) for tid x20
        adrp    x9, tp_M
        add     x9, x9, :lo12:tp_M
        ldr     x22, [x9]                        // M
        adrp    x9, tp_n_threads
        add     x9, x9, :lo12:tp_n_threads
        ldr     x13, [x9]                        // N (keep w23 = SPIN_LIMIT intact!)
        sub     x12, x13, #1                     // N - 1
        mul     x8, x22, x20
        add     x8, x8, x12
        udiv    x14, x8, x13                     // r0
        add     x8, x20, #1
        cmp     x8, x13
        b.eq    tp_init.last_slice
        mul     x8, x22, x8
        add     x8, x8, x12
        udiv    x15, x8, x13                     // r1
        b       tp_init.run_slice
tp_init.last_slice:
        mov     x15, x22                         // r1 = M

tp_init.run_slice:
        cmp     x15, x14
        b.ls    tp_init.job_done                 // empty slice
        adrp    x9, tp_W
        add     x9, x9, :lo12:tp_W
        ldr     x0, [x9]                         // W (attn: layer_kv_base)
        ldr     x1, [x9, #8]                     // x (attn: pos)
        ldr     x2, [x9, #16]                    // out (attn: scale_packed)
        adrp    x9, tp_K
        add     x9, x9, :lo12:tp_K
        ldr     x3, [x9]                         // K (0 -> attn job)
        mov     x4, x14                          // r0 / h0
        mov     x5, x15                          // r1 / h1
        cbz     x3, tp_init.run_attn
        bl      matmul_q8_0_range
        b       tp_init.job_done
tp_init.run_attn:
        mov     x3, x14                          // h0
        mov     x4, x15                          // h1
        bl      gqa_attn_range

tp_init.job_done:
        // pair P2: RELEASE store of new gen to this worker's 64B slot
        lsl     x8, x20, #6                      // tid * 64
        add     x8, x26, x8                      // LDAR/STLR: base-only addressing
        stlr    w21, [x8]
        b       tp_init.worker_wait

tp_init.worker_exit:
        bl      tp_hal_exit_worker               // never returns
        brk     #0x100
        .size   tp_worker_entry, . - tp_worker_entry

// ----------------------------------------------------------------------------
// void tp_shutdown(void)
// Signals all workers to exit, joins via CLONE_CHILD_CLEARTID futex, frees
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
        str     w10, [x9]                        // tp_stop = 1 — ordered by the
        // stlxr gen release below (workers read stop after ldar gen, pair P1')
        adrp    x9, tp_gen
        add     x9, x9, :lo12:tp_gen
tp_shutdown.gen_inc:
        ldaxr   w11, [x9]
        add     w11, w11, #1
        stlxr   w12, w11, [x9]                   // release-publish stop+gen
        cbnz    w12, tp_shutdown.gen_inc
        dmb     ish                              // Dekker fence before waking sleepers
        mov     x0, x9                           // uaddr = &tp_gen
        bl      tp_hal_wake

        // Join every worker tid = 1..N-1 (kernel clears ctid & wakes AFTER exit)
        mov     x19, #1
        adrp    x21, tp_ctids
        add     x21, x21, :lo12:tp_ctids
        add     x21, x21, #64                    // &tp_ctids[1]
        adrp    x22, tp_stacks
        add     x22, x22, :lo12:tp_stacks
        add     x22, x22, #8                     // &tp_stacks[1]
tp_shutdown.join_lp:
        cmp     x19, x20
        b.hs    tp_shutdown.join_done
tp_shutdown.wait_ctid:
        ldar    w1, [x21]                        // w1 = tp_ctids[tid]
        cbz     w1, tp_shutdown.ctid_zero
        mov     x0, x21                          // uaddr = &tp_ctids[tid]
        bl      tp_hal_sleep
        b       tp_shutdown.wait_ctid
tp_shutdown.ctid_zero:
        ldr     x0, [x22]                        // tp_stacks[tid]
        cbz     x0, tp_shutdown.next_tid
        str     xzr, [x22]
        mov     x1, #WORKER_STACK_SIZE
        bl      tp_hal_free_stack
tp_shutdown.next_tid:
        add     x19, x19, #1
        add     x21, x21, #64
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
tp_shutdown.ret:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size   tp_shutdown, . - tp_shutdown

// ----------------------------------------------------------------------------
// void tp_matmul_q8_0(const void *W, const float *x, float *out,
//                     uint64 M, uint64 K)
// x0=W, x1=x, x2=out, x3=M, x4=K
// ----------------------------------------------------------------------------
        .type   tp_matmul_q8_0, %function
tp_matmul_q8_0:
        // frame 80B: saves x20-x25 @16..48, spill slot for new_gen @64
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]

        // quantize x ONCE for all workers (pair P1: arg stores precede the
        // release-publish of gen below)
        mov     x20, x0                          // W
        mov     x21, x2                          // out
        mov     x22, x3                          // M
        mov     x23, x4                          // K
        mov     x0, x1                           // x
        mov     x1, x23                          // K
        bl      quantize_x_q8_0                  // clobbers x0-x23!
        // x20-x23 are callee-saved — quantize preserves them ✓

        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]                         // n_threads
        cmp     x9, #1
        b.le    tp_matmul_q8_0.single

        adrp    x8, tp_W
        add     x8, x8, :lo12:tp_W
        str     x20, [x8]                        // pair P1: arg stores
        str     x20, [x8, #8]                    // tp_x (unused by Q8 path)
        str     x21, [x8, #16]                   // tp_out
        adrp    x8, tp_M
        add     x8, x8, :lo12:tp_M
        str     x22, [x8]                        // tp_M
        adrp    x8, tp_K
        add     x8, x8, :lo12:tp_K
        str     x23, [x8]                        // tp_K

        // pair P3: atomically gen++ (stlxr releases the arg stores above)
        adrp    x9, tp_gen
        add     x9, x9, :lo12:tp_gen
tp_matmul_q8_0.gen_inc:
        ldaxr   w11, [x9]
        add     w11, w11, #1
        stlxr   w12, w11, [x9]
        cbnz    w12, tp_matmul_q8_0.gen_inc
        dmb     ish                              // Dekker fence: order gen++ before ldr waiters
        // w11 is ALREADY the new generation (ldaxr+add == xadd's old+1);
        // the x86 does `lock xadd` (old in reg) + `inc` — do NOT add another 1.
        mov     w25, w11                         // w25 = new_gen
        // NOTE: x24/x25 are scratch in matmul_q8_0_range (it uses x25 as the
        // row stride and does not save them) — spill new_gen to the frame so
        // wait_workers compares against the real generation, not a clobbered
        // register. (This exact clobber was the -t>1 deadlock.)
        str     w25, [sp, #64]                   // [sp+48..56] hold saved x24/x25

        // wake sleeping workers if any
        adrp    x8, tp_waiters
        add     x8, x8, :lo12:tp_waiters
        ldr     w9, [x8]                         // ordered after gen++ by dmb ish
        cbz     w9, tp_matmul_q8_0.main_slice
        adrp    x9, tp_gen
        add     x9, x9, :lo12:tp_gen
        mov     x0, x9
        bl      tp_hal_wake

tp_matmul_q8_0.main_slice:
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]                         // reload N (clobbered by futex)
        // tid 0's own slice: [0, ceil(M / N))
        sub     x10, x9, #1
        add     x8, x22, x10
        udiv    x8, x8, x9                       // r1 = ceil(M / N)
        cbz     x8, tp_matmul_q8_0.wait_workers

        mov     x0, x20                          // W
        mov     x1, #0                           // x (unused by Q8 path)
        mov     x2, x21                          // out
        mov     x3, x23                          // K
        mov     x4, #0                           // r0
        mov     x5, x8                           // r1
        bl      matmul_q8_0_range

tp_matmul_q8_0.wait_workers:
        // pair P2': acquire-load each worker's completion slot
        ldr     w25, [sp, #64]                   // reload new_gen (see gen_inc note)
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]
        adrp    x8, tp_done_arr
        add     x8, x8, :lo12:tp_done_arr
        mov     x10, #1                          // tid
tp_matmul_q8_0.wait_tid:
        cmp     x10, x9
        b.hs    tp_matmul_q8_0.all_done
        lsl     x11, x10, #6                     // tid * 64
        add     x11, x8, x11                     // STLR/LDAR: base-only addressing
tp_matmul_q8_0.spin_tid:
        ldar    w12, [x11]
        cmp     w12, w25
        b.eq    tp_matmul_q8_0.next_tid
        yield
        b       tp_matmul_q8_0.spin_tid
tp_matmul_q8_0.next_tid:
        add     x10, x10, #1
        b       tp_matmul_q8_0.wait_tid

tp_matmul_q8_0.all_done:
        dmb     ish                              // pair P5
        ldp     x24, x25, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

tp_matmul_q8_0.single:
        // x86 passes the original W/x/out — x1 (x ptr) is unused by the Q8
        // path (activations come from q8_xq/q8_xs, quantized above).
        mov     x0, x20                          // W
        mov     x2, x21                          // out
        mov     x3, x23                          // K
        mov     x5, x22                          // r1 = M
        mov     x4, #0                           // r0 = 0
        bl      matmul_q8_0_range
        ldp     x24, x25, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size   tp_matmul_q8_0, . - tp_matmul_q8_0

// ----------------------------------------------------------------------------
// void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
//                  uint64 n_heads)
// x0..x3. Dispatches GQA attention across the pool (tp_K = 0 signals attn).
// ----------------------------------------------------------------------------
        .type   tp_gqa_attn, %function
tp_gqa_attn:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x25, [sp, #48]

        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]
        cmp     x9, #1
        b.le    tp_gqa_attn.single

        mov     x20, x0                          // layer_kv_base
        mov     x21, x1                          // pos
        mov     x22, x2                          // scale_gqa_packed
        mov     x23, x3                          // n_heads

        adrp    x8, tp_W
        add     x8, x8, :lo12:tp_W
        str     x20, [x8]                        // pair P1: arg stores
        str     x21, [x8, #8]
        str     x22, [x8, #16]
        adrp    x8, tp_M
        add     x8, x8, :lo12:tp_M
        str     x23, [x8]                        // tp_M = n_heads
        adrp    x8, tp_K
        add     x8, x8, :lo12:tp_K
        str     xzr, [x8]                        // K == 0 -> attn job

        adrp    x9, tp_gen
        add     x9, x9, :lo12:tp_gen
tp_gqa_attn.gen_inc:
        ldaxr   w11, [x9]
        add     w11, w11, #1
        stlxr   w12, w11, [x9]
        cbnz    w12, tp_gqa_attn.gen_inc
        dmb     ish                              // Dekker fence: order gen++ before ldr waiters
        mov     w25, w11                         // new_gen (gqa_attn_range preserves x25)

        adrp    x8, tp_waiters
        add     x8, x8, :lo12:tp_waiters
        ldr     w9, [x8]                         // ordered after gen++ by dmb ish
        cbz     w9, tp_gqa_attn.main_slice
        adrp    x9, tp_gen
        add     x9, x9, :lo12:tp_gen
        mov     x0, x9
        bl      tp_hal_wake

tp_gqa_attn.main_slice:
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]                         // reload N
        // own slice: heads [0, ceil(n_heads / N))
        sub     x10, x9, #1
        add     x8, x23, x10
        udiv    x8, x8, x9
        cbz     x8, tp_gqa_attn.wait_workers
        mov     x0, x20                          // layer_kv_base
        mov     x1, x21                          // pos
        mov     x2, x22                          // scale_gqa_packed
        mov     x3, #0                           // h0
        mov     x4, x8                           // h1
        bl      gqa_attn_range

tp_gqa_attn.wait_workers:
        adrp    x8, tp_n_threads
        add     x8, x8, :lo12:tp_n_threads
        ldr     x9, [x8]
        adrp    x8, tp_done_arr
        add     x8, x8, :lo12:tp_done_arr
        mov     x10, #1
tp_gqa_attn.wait_tid:
        cmp     x10, x9
        b.hs    tp_gqa_attn.all_done
        lsl     x11, x10, #6
        add     x11, x8, x11
tp_gqa_attn.spin_tid:
        ldar    w12, [x11]
        cmp     w12, w25
        b.eq    tp_gqa_attn.next_tid
        yield
        b       tp_gqa_attn.spin_tid
tp_gqa_attn.next_tid:
        add     x10, x10, #1
        b       tp_gqa_attn.wait_tid
tp_gqa_attn.all_done:
        dmb     ish                              // pair P5
        ldp     x24, x25, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

tp_gqa_attn.single:
        // caller's x0/x1/x2 unchanged (as in the x86 tail-jump)
        mov     x4, x3                           // h1 = n_heads
        mov     x3, #0                           // h0 = 0
        bl      gqa_attn_range
        ldp     x24, x25, [sp, #48]
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size   tp_gqa_attn, . - tp_gqa_attn

// ----------------------------------------------------------------------------
        .bss
        .balign 64
tp_gen:         .space 4
tp_stop:        .space 4
tp_n_threads:   .space 8
tp_W:           .space 8
tp_x:           .space 8
tp_out:         .space 8
tp_M:           .space 8
tp_K:           .space 8

        .balign 64
tp_waiters:     .space 4
                .space 60

        .balign 64
tp_done_arr:    .space MAX_THREADS * 64

        .balign 64
tp_stacks:      .space MAX_THREADS * 8

        .balign 64
tp_ctids:       .space MAX_THREADS * 64

        .section .note.GNU-stack,"",@progbits

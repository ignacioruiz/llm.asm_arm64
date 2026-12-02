// ============================================================================
// aarch64/tp_hal_linux.s — thread-pool HAL, Linux bodies (clone + futex).
// The four primitives threads.s needs from the platform. The bare-metal build
// links tp_hal_bm.s instead (PSCI CPU_ON, wfe/sev) and threads.s is unchanged
// (notes/07 §4.6). Contract:
//   tp_hal_spawn(tid, stack_top)   parent: 0, or -1 if the worker could not
//                                  start; child: never returns — enters
//                                  tp_worker_entry with SP = stack_top and the
//                                  tid at [SP].
//   tp_hal_sleep(addr, val)        block until tp_hal_wake(addr); callers
//                                  re-check their condition after returning.
//   tp_hal_wake(addr)              wake every sleeper on addr.
//   tp_hal_exit_worker()           terminate this worker; never returns.
// AAPCS: x19-x29 preserved; x0-x18, x30 clobbered.
// ============================================================================

        .arch   armv8.2-a+dotprod+fp16
        .include "constants.s.inc"

        .text
        .global tp_hal_spawn
        .global tp_hal_sleep
        .global tp_hal_wake
        .global tp_hal_exit_worker
        .extern tp_worker_entry

// int64 tp_hal_spawn(uint64 tid, uint64 stack_top)   x0 = tid, x1 = stack_top
tp_hal_spawn:
        mov     x2, #0                          // parent_tid
        mov     x3, #0                          // tls      (arm64 arg order!)
        mov     x4, #0                          // child_tid
        mov     x5, #0
        mov     x0, #0x0F00                     // CLONE_VM|FS|FILES|SIGHAND|THREAD
        movk    x0, #0x1, lsl #16               // | CLONE_THREAD (0x10000)
        mov     w8, #SYS_clone                  // 220
        svc     #0
        cbz     x0, tp_hal_spawn.child          // CHILD -> worker loop
        tbnz    x0, #63, tp_hal_spawn.fail      // parent: errno
        mov     x0, #0
        ret
tp_hal_spawn.fail:
        mov     x0, #-1
        ret
tp_hal_spawn.child:
        b       tp_worker_entry                  // SP = stack_top, tid at [SP]

// void tp_hal_sleep(uint32 *addr, uint32 val)   x0, w1
tp_hal_sleep:
        mov     w2, w1                          // val
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     x3, #0                          // timeout
        mov     x4, #0
        mov     x5, #0
        mov     w8, #SYS_futex                  // 98
        svc     #0
        ret

// void tp_hal_wake(uint32 *addr)   x0
tp_hal_wake:
        mov     x1, #FUTEX_WAKE_PRIVATE
        movz    x2, #0x7FFF, lsl #16            // FUTEX_WAKE_ALL = INT_MAX
        movk    x2, #0xFFFF
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     w8, #SYS_futex
        svc     #0
        ret

// void tp_hal_exit_worker(void)   never returns
tp_hal_exit_worker:
        mov     x0, #0
        mov     w8, #SYS_exit                   // 93
        svc     #0
        brk     #0x100

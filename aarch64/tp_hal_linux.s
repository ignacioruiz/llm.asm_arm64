// ============================================================================
// aarch64/tp_hal_linux.s — thread-pool HAL, Linux bodies (clone + futex).
// The platform primitives threads.s needs from the OS. The bare-metal build
// links tp_hal_bm.s instead (PSCI CPU_ON, wfe/sev) and threads.s is unchanged
// (notes/07 §4.6). Contract:
//   tp_hal_spawn(tid, stack_top, ctid)
//                                  parent: 0, or -1 if the worker could not
//                                  start; child: never returns — enters
//                                  tp_worker_entry with SP = stack_top and the
//                                  tid at [SP]. Kernel clears *ctid and wakes
//                                  futex on child exit (CLONE_CHILD_CLEARTID).
//   tp_hal_sleep(addr, val)        block until tp_hal_wake(addr) or kernel
//                                  CLONE_CHILD_CLEARTID wake; callers re-check
//                                  their condition after returning.
//   tp_hal_wake(addr)              wake every sleeper on addr.
//   tp_hal_exit_worker()           terminate this worker; never returns.
//   tp_hal_alloc_stack(size)       allocate worker stack (returns base or <0).
//   tp_hal_free_stack(base, size)  release worker stack.
// AAPCS: x19-x29 preserved; x0-x18, x30 clobbered.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .equ    CLONE_CHILD_CLEARTID,   0x00200000
        .equ    TP_CLONE_FLAGS,         (CLONE_THREAD_FLAGS | CLONE_CHILD_CLEARTID)
        // Non-private futex ops (0/1) match the Linux kernel's mm_release()
        // CLONE_CHILD_CLEARTID wake (FUTEX_WAKE) on both native Linux and
        // qemu-aarch64, while still waking tp_gen sleepers cleanly.
        .equ    FUTEX_WAIT,             0
        .equ    FUTEX_WAKE,             1

        .text
        .global tp_hal_spawn
        .global tp_hal_sleep
        .global tp_hal_wake
        .global tp_hal_exit_worker
        .global tp_hal_alloc_stack
        .global tp_hal_free_stack
        .extern tp_worker_entry
        .extern sys_mmap_anon
        .extern sys_munmap

// int64 tp_hal_spawn(uint64 tid, uint64 stack_top, uint32 *ctid)
//   x0 = tid, x1 = stack_top, x2 = ctid
        .type   tp_hal_spawn, %function
tp_hal_spawn:
        mov     x4, x2                          // child_tid (must save before zeroing x2)
        mov     x2, #0                          // parent_tid
        mov     x3, #0                          // tls      (arm64 arg order!)
        mov     x5, #0
        movz    x0, #(TP_CLONE_FLAGS & 0xFFFF)  // CLONE_VM|FS|FILES|SIGHAND|THREAD|SYSVSEM|CHILD_CLEARTID
        movk    x0, #(TP_CLONE_FLAGS >> 16), lsl #16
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
        .size   tp_hal_spawn, . - tp_hal_spawn

// void tp_hal_sleep(uint32 *addr, uint32 val)   x0, w1
        .type   tp_hal_sleep, %function
tp_hal_sleep:
        mov     w2, w1                          // val
        mov     x1, #FUTEX_WAIT
        mov     x3, #0                          // timeout
        mov     x4, #0
        mov     x5, #0
        mov     w8, #SYS_futex                  // 98
        svc     #0
        ret
        .size   tp_hal_sleep, . - tp_hal_sleep

// void tp_hal_wake(uint32 *addr)   x0
        .type   tp_hal_wake, %function
tp_hal_wake:
        mov     x1, #FUTEX_WAKE
        movz    x2, #0x7FFF, lsl #16            // FUTEX_WAKE_ALL = INT_MAX
        movk    x2, #0xFFFF
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     w8, #SYS_futex
        svc     #0
        ret
        .size   tp_hal_wake, . - tp_hal_wake

// void tp_hal_exit_worker(void)   never returns
        .type   tp_hal_exit_worker, %function
tp_hal_exit_worker:
        mov     x0, #0
        mov     w8, #SYS_exit                   // 93
        svc     #0
        brk     #0x100
        .size   tp_hal_exit_worker, . - tp_hal_exit_worker

// void *tp_hal_alloc_stack(uint64 size)   x0 = size -> x0 = base (or <0)
        .type   tp_hal_alloc_stack, %function
tp_hal_alloc_stack:
        b       sys_mmap_anon
        .size   tp_hal_alloc_stack, . - tp_hal_alloc_stack

// int64 tp_hal_free_stack(void *base, uint64 size)   x0 = base, x1 = size
        .type   tp_hal_free_stack, %function
tp_hal_free_stack:
        b       sys_munmap
        .size   tp_hal_free_stack, . - tp_hal_free_stack

        .section .note.GNU-stack,"",@progbits

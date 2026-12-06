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
//   tp_hal_sleep(addr, val)        private futex wait (FUTEX_WAIT_PRIVATE) on
//                                  addr while *addr == val; callers re-check
//                                  their condition after returning.
//   tp_hal_wake(addr)              private futex wake (FUTEX_WAKE_PRIVATE)
//                                  for all sleepers on addr.
//   tp_hal_join(ctid)              wait until *ctid == 0 using shared
//                                  FUTEX_WAIT to match kernel mm_release()
//                                  CLONE_CHILD_CLEARTID wake.
//   tp_hal_exit_worker()           terminate this worker; never returns.
//   tp_hal_alloc_stack(size)       allocate worker stack (returns base or <0).
//   tp_hal_free_stack(base, size)  release worker stack.
//   tp_hal_usable_cpus()           returns usable CPU count (>= 1).
// AAPCS: x19-x29 preserved; x0-x18, x30 clobbered.
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .equ    CLONE_CHILD_CLEARTID,   0x00200000
        .equ    TP_CLONE_FLAGS,         (CLONE_THREAD_FLAGS | CLONE_CHILD_CLEARTID)

        .text
        .global tp_hal_spawn
        .global tp_hal_sleep
        .global tp_hal_wake
        .global tp_hal_join
        .global tp_hal_exit_worker
        .global tp_hal_alloc_stack
        .global tp_hal_free_stack
        .global tp_hal_usable_cpus
        .extern tp_worker_entry
        .extern sys_mmap_anon
        .extern sys_munmap
        .extern sys_usable_cpus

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
        b       tp_worker_entry                 // SP = stack_top, tid at [SP]
        .size   tp_hal_spawn, . - tp_hal_spawn

// void tp_hal_sleep(uint32 *addr, uint32 val)   x0, w1
        .type   tp_hal_sleep, %function
tp_hal_sleep:
        mov     w2, w1                          // val
        mov     x1, #FUTEX_WAIT_PRIVATE         // 128: fast private hot-path futex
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
        mov     x1, #FUTEX_WAKE_PRIVATE         // 129: fast private hot-path futex
        movz    x2, #(FUTEX_WAKE_ALL & 0xFFFF)
        movk    x2, #(FUTEX_WAKE_ALL >> 16), lsl #16
        mov     x3, #0
        mov     x4, #0
        mov     x5, #0
        mov     w8, #SYS_futex
        svc     #0
        ret
        .size   tp_hal_wake, . - tp_hal_wake

// void tp_hal_join(uint32 *ctid)   x0 = ctid
// Uses shared FUTEX_WAIT (0) strictly to match Linux kernel mm_release()
// CLONE_CHILD_CLEARTID wake on native Linux and qemu-aarch64.
        .type   tp_hal_join, %function
tp_hal_join:
        stp     x19, x30, [sp, #-16]!
        mov     x19, x0                         // preserve ctid across svc
tp_hal_join.lp:
        ldar    w2, [x19]
        cbz     w2, tp_hal_join.done
        mov     x0, x19                         // uaddr = ctid
        mov     x1, #FUTEX_WAIT                 // 0 (shared)
        mov     x3, #0                          // timeout
        mov     x4, #0
        mov     x5, #0
        mov     w8, #SYS_futex                  // 98
        svc     #0
        b       tp_hal_join.lp
tp_hal_join.done:
        ldp     x19, x30, [sp], #16
        ret
        .size   tp_hal_join, . - tp_hal_join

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

// uint64 tp_hal_usable_cpus(void)   returns usable CPU count (>= 1) in x0
        .type   tp_hal_usable_cpus, %function
tp_hal_usable_cpus:
        b       sys_usable_cpus
        .size   tp_hal_usable_cpus, . - tp_hal_usable_cpus

        .section .note.GNU-stack,"",@progbits

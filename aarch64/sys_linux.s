// ============================================================================
// aarch64/sys_linux.s — Raw Linux AArch64 syscall wrappers (the platform layer).
// Split out of syscalls.s on 2026-12-01 (notes/07 §4.6): the wrappers are the
// ONLY Linux-dependent code in the core; a bare-metal build links hal_bm.s
// instead and keeps every other object unchanged. The formatting helpers that
// used to live in the same file are now strutil.s (platform-independent).
// Port of shared/syscalls.asm. Zero libc, zero external libraries.
//
// KEY DIFFS vs x86 (see PORTING.md §5):
//   * syscall # in w8 (not rax); `svc #0` (not `syscall`)
//   * NUMBERS from the asm-generic table: write=64, mmap=222, openat=56,
//     fstat=80, munmap=215, exit_group=94, clock_gettime=113, read=63
//   * mmap's 6 args go in x0..x5 (x86: rdi,rsi,rdx,r10,r8,r9)
//   * AArch64 SP must stay 16-byte aligned at call sites; no red zone —
//     x86's `sub rsp, 24` frames become 32B frames
//   * GAS has no NASM-style local labels: all labels are function-prefixed
// ============================================================================

        .arch   armv8.2-a+dotprod
        .include "constants.s.inc"

        .text

        .global sys_openat_ro
        .global sys_openat_wr
        .global sys_close
        .global sys_fstat
        .global sys_mmap_file
        .global sys_mmap_anon
        .global sys_munmap
        .global sys_write_all
        .global sys_clock_ns
        .global sys_exit_group
        .global read_stdin_line

// ----------------------------------------------------------------------------
// int64 sys_openat_ro(const char *path)   x0=path -> x0=fd (or -errno)
// ----------------------------------------------------------------------------
        .type   sys_openat_ro, %function
sys_openat_ro:
        mov     x1, x0                  // path
        mov     x0, #AT_FDCWD           // dirfd = AT_FDCWD (-100)
        mov     x2, #O_RDONLY
        mov     x3, #0                  // mode
        mov     w8, #SYS_openat         // 56
        svc     #0
        ret
        .size   sys_openat_ro, . - sys_openat_ro

// ----------------------------------------------------------------------------
// int64 sys_openat_wr(const char *path)
// ----------------------------------------------------------------------------
        .type   sys_openat_wr, %function
sys_openat_wr:
        mov     x1, x0
        mov     x0, #AT_FDCWD
        mov     w2, #O_WRONLY_CREAT_TR  // 0x241
        mov     w3, #MODE_0644          // 0x1a4
        mov     w8, #SYS_openat
        svc     #0
        ret
        .size   sys_openat_wr, . - sys_openat_wr

// ----------------------------------------------------------------------------
// int64 sys_close(int fd)
// ----------------------------------------------------------------------------
        .type   sys_close, %function
sys_close:
        mov     w8, #SYS_close          // 57
        svc     #0
        ret
        .size   sys_close, . - sys_close

// ----------------------------------------------------------------------------
// int64 sys_fstat(int fd, void *statbuf)
// ----------------------------------------------------------------------------
        .type   sys_fstat, %function
sys_fstat:
        mov     w8, #SYS_fstat          // 80
        svc     #0
        ret
        .size   sys_fstat, . - sys_fstat

// ----------------------------------------------------------------------------
// void *sys_mmap_file(uint64 size, int fd)  x0=size, x1=fd
// ----------------------------------------------------------------------------
        .type   sys_mmap_file, %function
sys_mmap_file:
        mov     x4, x1                  // fd
        mov     x1, x0                  // length
.ifdef THP
        // Opt-in (make THP=1 BUILD=aarch64/build-thp): 2 MiB mappings.
        // Measured on a THP=`madvise` kernel 6.8 (notes/07 §7.1): MADV_HUGEPAGE
        // alone leaves a tmpfs model on 4 KiB pages. The kernel maps the file
        // with PMD entries only when (a) its folios are huge (tmpfs huge=always
        // + dd bs=2M) and (b) the VMA starts on a 2 MiB boundary
        // (thp_vma_suitable_order). So: reserve L + 2 MiB, re-map the file at
        // the 2 MiB boundary inside the reservation (the mapping must keep
        // file offset 0 at its start), drop head and tail, then MADV_HUGEPAGE
        // (not needed for the file itself, see do_set_pmd; the anon arena
        // below needs it: lazy 2 MiB pages on first touch). No MADV_COLLAPSE:
        // it forces huge folios for any tmpfs file, ignoring the mount option
        // (shmem_is_huge(force) in __thp_vma_allowable_orders).
        // x9..x12 are scratch here; x4 (fd) and x5 (offset) survive `svc`.
        cbz     x1, sys_mmap_file.skip_thp_sz
        adrp    x9, g_page_size
        add     x9, x9, :lo12:g_page_size
        ldr     x9, [x9]                // page_size (4096 or 65536)
        sub     x12, x9, #1             // page_mask = page_size - 1
        add     x9, x1, x12
        bic     x9, x9, x12             // L = (len + page_mask) & ~page_mask
        add     x1, x9, #0x200000       // request L + 2 MiB
sys_mmap_file.skip_thp_sz:
.endif
        mov     x0, #0                  // addr = NULL
        mov     w2, #PROT_READ
        mov     x3, #MAP_PRIVATE
        mov     x5, #0                  // offset
        mov     w8, #SYS_mmap           // 222
        svc     #0
.ifdef THP
        tbnz    x0, #63, sys_mmap_file.nothp     // mmap failed: return the error
        mov     x10, x0                 // base
        movz    x12, #0xFFFF
        movk    x12, #0x1F, lsl #16     // 0x1FFFFF (2 MiB - 1)
        add     x11, x10, x12
        bic     x11, x11, x12           // aligned = (base + 0x1FFFFF) & -0x200000
        mov     x0, x11
        mov     x1, x9                  // L
        mov     w2, #PROT_READ
        mov     x3, #MAP_PRIV_FIXED     // MAP_PRIVATE | MAP_FIXED
        mov     w8, #SYS_mmap
        svc     #0                      // the file again, offset 0 at the boundary
        tbnz    x0, #63, sys_mmap_file.err_unreserve
        sub     x1, x11, x10            // head = aligned - base
        cbz     x1, sys_mmap_file.nohead
        mov     x0, x10
        mov     w8, #SYS_munmap
        svc     #0                      // munmap(base, head)
sys_mmap_file.nohead:
        add     x0, x11, x9             // aligned + L
        add     x1, x10, x9
        add     x1, x1, #0x200000       // base + L + 2 MiB
        sub     x1, x1, x0              // tail = (base + L + 2 MiB) - (aligned + L)
        cbz     x1, sys_mmap_file.notail
        mov     w8, #SYS_munmap
        svc     #0                      // munmap(aligned + L, tail)
sys_mmap_file.notail:
        mov     x0, x11                 // aligned
        mov     x1, x9                  // L
        mov     x2, #MADV_HUGEPAGE      // 14
        mov     w8, #SYS_madvise        // 233
        svc     #0                      // advice is best-effort: results discarded
        mov     x0, x11                 // return the mapping, never an advice result
sys_mmap_file.nothp:
.endif
        ret
.ifdef THP
sys_mmap_file.err_unreserve:                    // fixed re-map failed: drop the reservation
        mov     x12, x0
        mov     x0, x10
        add     x1, x9, #0x200000
        mov     w8, #SYS_munmap
        svc     #0
        mov     x0, x12
        ret
.endif
        .size   sys_mmap_file, . - sys_mmap_file

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size)  x0=size -> zeroed, page-aligned
// ----------------------------------------------------------------------------
        .type   sys_mmap_anon, %function
sys_mmap_anon:
        mov     x1, x0                  // length
.ifdef THP
        cbz     x1, sys_mmap_anon.skip_thp_sz
        adrp    x9, g_page_size
        add     x9, x9, :lo12:g_page_size
        ldr     x9, [x9]                // page_size
        sub     x12, x9, #1             // page_mask = page_size - 1
        add     x9, x1, x12
        bic     x9, x9, x12             // L = (len + page_mask) & ~page_mask
        add     x1, x9, #0x200000       // request L + 2 MiB (see sys_mmap_file)
sys_mmap_anon.skip_thp_sz:
.endif
        mov     x0, #0
        mov     w2, #PROT_RW
        mov     x3, #MAP_PRIV_ANON
        mov     x4, #-1                 // fd = -1
        mov     x5, #0
        mov     w8, #SYS_mmap
        svc     #0
.ifdef THP
        tbnz    x0, #63, sys_mmap_anon.nothp     // mmap failed: return the error
        mov     x10, x0                 // base
        movz    x12, #0xFFFF
        movk    x12, #0x1F, lsl #16     // 0x1FFFFF (2 MiB - 1)
        add     x11, x10, x12
        bic     x11, x11, x12           // aligned = (base + 0x1FFFFF) & -0x200000
        sub     x1, x11, x10            // head = aligned - base
        cbz     x1, sys_mmap_anon.nohead
        mov     x0, x10
        mov     w8, #SYS_munmap
        svc     #0
sys_mmap_anon.nohead:
        add     x0, x11, x9             // aligned + L
        add     x1, x10, x9
        add     x1, x1, #0x200000       // base + L + 2 MiB
        sub     x1, x1, x0              // tail = (base + L + 2 MiB) - (aligned + L)
        cbz     x1, sys_mmap_anon.notail
        mov     w8, #SYS_munmap
        svc     #0
sys_mmap_anon.notail:
        mov     x0, x11                 // aligned
        mov     x1, x9                  // L
        mov     x2, #MADV_HUGEPAGE      // 14 (the KV/activation arena)
        mov     w8, #SYS_madvise        // 233
        svc     #0                      // best-effort
        mov     x0, x11                 // return the mapping
sys_mmap_anon.nothp:
.endif
        ret
        .size   sys_mmap_anon, . - sys_mmap_anon

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size)
// ----------------------------------------------------------------------------
        .type   sys_munmap, %function
sys_munmap:
        mov     w8, #SYS_munmap         // 215
        svc     #0
        ret
        .size   sys_munmap, . - sys_munmap

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// Handles partial writes. Returns 0 on success, <0 on error.
// ----------------------------------------------------------------------------
        .type   sys_write_all, %function
sys_write_all:
        stp     x19, x20, [sp, #-48]!   // frame: 48B, SP stays 16-aligned
        stp     x21, x30, [sp, #16]
        mov     x19, x0                 // fd
        mov     x20, x1                 // buf
        mov     x21, x2                 // remaining
sys_write_all.loop:
        cbz     x21, sys_write_all.done
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     w8, #SYS_write          // 64
        svc     #0
        cmn     x0, #4                  // x0 == -EINTR ?
        b.eq    sys_write_all.loop
        cbz     x0, sys_write_all.err   // x86 `jle` covers 0 too
        tbnz    x0, #63, sys_write_all.err
        add     x20, x20, x0
        sub     x21, x21, x0
        b       sys_write_all.loop
sys_write_all.done:
        mov     x0, #0
        ldp     x21, x30, [sp, #16]
        ldp     x19, x20, [sp], #48
        ret
sys_write_all.err:
        ldp     x21, x30, [sp, #16]
        ldp     x19, x20, [sp], #48
        ret                             // x0 < 0 already
        .size   sys_write_all, . - sys_write_all

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void) — CLOCK_MONOTONIC in nanoseconds
// ----------------------------------------------------------------------------
        .type   sys_clock_ns, %function
sys_clock_ns:
        sub     sp, sp, #32             // 16-aligned (x86 used 24!)
        mov     w0, #CLOCK_MONOTONIC
        mov     x1, sp                  // &timespec {tv_sec, tv_nsec}
        mov     w8, #SYS_clock_gettime  // 113
        svc     #0
        ldr     x0, [sp]                // tv_sec
        mov     x9, #0xCA00             // 1e9 = 0x3B9ACA00
        movk    x9, #0x3B9A, lsl #16
        mul     x0, x0, x9              // wraps like x86 imul
        ldr     x10, [sp, #8]           // tv_nsec
        add     x0, x0, x10
        add     sp, sp, #32
        ret
        .size   sys_clock_ns, . - sys_clock_ns

// ----------------------------------------------------------------------------
// void sys_exit_group(int code)
// ----------------------------------------------------------------------------
        .type   sys_exit_group, %function
sys_exit_group:
        mov     w8, #SYS_exit_group     // 94
        svc     #0
        brk     #0x1000                 // unreachable (x86 `hlt`)
        .size   sys_exit_group, . - sys_exit_group

// ----------------------------------------------------------------------------
// int64 read_stdin_line(char *buf, uint64 max_len)  x0, x1
// Moved from main.s (2026-12-01): the only inline syscall main.s had. The bare-
// metal platform layer supplies the console version under the same name.
// ----------------------------------------------------------------------------
        .type   read_stdin_line, %function
read_stdin_line:
        stp     x29, x30, [sp, #-64]!
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        cbz     x1, read_stdin_line.ret_zero
        mov     x20, x0                         // buf
        sub     x21, x1, #1                     // max-1
        mov     x22, #0                         // len
read_stdin_line.lp:
        add     x1, sp, #48                     // 1-byte scratch in frame tail
        mov     x0, #0                          // stdin
        mov     x2, #1
        mov     w8, #SYS_read                   // 63
        svc     #0
        cmn     x0, #4                          // EINTR
        b.eq    read_stdin_line.lp
        cmp     x0, #0
        b.le    read_stdin_line.eof
        ldrb    w9, [sp, #48]
        cmp     w9, #10                         // '\n'
        b.eq    read_stdin_line.done
        cmp     w9, #13                         // '\r'
        b.eq    read_stdin_line.lp
        cmp     x22, x21
        b.hs    read_stdin_line.lp
        strb    w9, [x20, x22]
        add     x22, x22, #1
        b       read_stdin_line.lp
read_stdin_line.eof:
        cbnz    x22, read_stdin_line.done
        mov     x0, #-1
        b       read_stdin_line.ret
read_stdin_line.done:
        strb    wzr, [x20, x22]
        mov     x0, x22
        b       read_stdin_line.ret
read_stdin_line.ret_zero:
        mov     x0, #0
read_stdin_line.ret:
        ldp     x22, x23, [sp, #32]
        ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size   read_stdin_line, . - read_stdin_line

        .data
        .balign 8
        .global g_page_size
        .type   g_page_size, %object
g_page_size:
        .quad   4096
        .size   g_page_size, 8

        .global g_hwcap
        .type   g_hwcap, %object
g_hwcap:
        .quad   0
        .size   g_hwcap, 8

        .global g_hwcap2
        .type   g_hwcap2, %object
g_hwcap2:
        .quad   0
        .size   g_hwcap2, 8

        .section .note.GNU-stack,"",@progbits

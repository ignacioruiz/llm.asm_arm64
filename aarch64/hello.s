// ============================================================================
// aarch64/hello.s — Stage 0 gate: trivial static AArch64 Linux ELF.
// Purpose: proves cross toolchain + execution path (PORT-PLAN.md Stage 0).
// Expected when run: prints "stage0 OK" and exits 0.
// ============================================================================

        .arch   armv8.2-a+dotprod+fp16
        .global _start
        .text

_start:
        // write(1, msg, 10) — SYS_write = 64 on AArch64 (NOT 1!)
        mov     w8, #64
        mov     w0, #1                  // fd = stdout
        adrp    x1, msg
        add     x1, x1, :lo12:msg
        mov     w2, #10                 // length
        svc     #0

        // exit(0) — SYS_exit = 93 on AArch64 (NOT 60!)
        mov     w8, #93
        mov     w0, #0
        svc     #0

        .p2align 2
msg:    .ascii  "stage0 OK\n"

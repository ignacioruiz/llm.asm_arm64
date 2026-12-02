#!/usr/bin/env python3
# thp_probe.py — which tmpfs files a Linux kernel maps with 2 MiB page-table
# entries (notes/07 §7, §7.1). Pure ctypes: mmap + madvise + /proc/self/smaps.
# Run on the host in question (needs the model on a tmpfs with and without
# huge=always); prints ShmemPmdMapped after (a) MADV_COLLAPSE without touching,
# (b) a sequential touch with MADV_HUGEPAGE only, (c) a misaligned VMA.
# Measured on kernel 6.8 (m2 colima VM, 2026-12-01): PMD entries need huge
# folios in the page cache AND a 2 MiB-aligned VMA; MADV_COLLAPSE forces huge
# folios for any tmpfs file regardless of the mount option (here ENOMEM = -12
# partway under memory pressure); MADV_HUGEPAGE alone does nothing for the file.
import ctypes, os, sys, mmap, re
B = sys.argv[1] if len(sys.argv) > 1 else "/mnt/hp_always2/model.asmbin"
A = sys.argv[2] if len(sys.argv) > 2 else "/mnt/hp_never/model.asmbin"
libc = ctypes.CDLL(None, use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int
PMD = 2 << 20
def pmd_kb():
    cur = None
    for line in open("/proc/self/smaps"):
        if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line): cur = line
        elif cur and "model.asmbin" in cur and line.startswith("ShmemPmdMapped:"): return int(line.split()[1])
    return -1
def shmem_huge_kb():
    for line in open("/proc/meminfo"):
        if line.startswith("ShmemHugePages:"): return int(line.split()[1])
def run(path, collapse, touch, misalign):
    fd = os.open(path, os.O_RDONLY); L = (os.fstat(fd).st_size + 4095) & ~4095
    base = libc.mmap(None, L + PMD, 1, 2, fd, 0)                 # PROT_READ, MAP_PRIVATE
    al = (base + PMD) & ~(PMD - 1); al += 4096 * misalign
    p = libc.mmap(al, L, 1, 0x12, fd, 0)                         # MAP_PRIVATE|MAP_FIXED at the boundary
    assert p == al, hex(p)
    libc.munmap(base, al - base); libc.munmap(al + L, base + L + PMD - (al + L))
    h0 = shmem_huge_kb()
    libc.madvise(p, L, 14)                                       # MADV_HUGEPAGE
    if collapse:
        r = libc.madvise(p, L, 25); r = -ctypes.get_errno() if r else 0
    else: r = None
    m = mmap.mmap(fd, 0, prot=mmap.PROT_READ) if False else (ctypes.c_char * L).from_address(p)
    if touch:
        for off in range(0, L, 64):                              # every cache line, sequentially
            m[off]
    print(f"{path:28s} collapse={collapse!s:5s} touch={touch!s:5s} misalign={misalign} : ShmemPmdMapped {pmd_kb()/1024:6.1f} MiB  ShmemHugePages {shmem_huge_kb()/1024:6.1f} MiB (was {h0/1024:.1f})  madvise rc {r}")
    del m; libc.munmap(p, L); os.close(fd)

run(B, True,  False, 0)
run(B, False, True,  0)
run(B, True,  False, 1)
run(A, True,  False, 0)
run(A, False, True,  0)

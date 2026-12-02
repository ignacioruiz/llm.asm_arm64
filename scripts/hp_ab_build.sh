#!/bin/bash
# hp_ab_build.sh — container-side (a64-perf, CWD = repo root of the seam branch)
# build step for the huge-page A/B (notes/07 §7.1): build the THP=1 engine and
# prove the default build is unchanged by the THP code path.
set -u
A=aarch64
echo "== THP build (BUILD=$A/build-thp THP=1) =="
make -f $A/Makefile.aarch64 BUILD=$A/build-thp THP=1 llm || { echo "BUILD FAILED"; exit 1; }
ls -l $A/build-thp/asm-llm
n=$(aarch64-linux-gnu-objdump -d $A/build-thp/sys_linux.o | grep -c svc)
echo "svc sites: THP sys_linux.o = $n (expect 19 = 11 default + fixed mmap + 3 munmap + 1 madvise (file) + 2 munmap + 1 madvise (anon))"
[ "$n" = 19 ] || { echo "UNEXPECTED SVC COUNT"; exit 1; }

echo "== default build unchanged by the THP code? =="
# assemble sys_linux.s WITHOUT THP and compare .text/.rodata with the default object
# of the previous (gated) build still sitting in $A/build/.
if [ -f $A/build/sys_linux.o ]; then
  as -I $A -o /tmp/sys_linux_def.o $A/sys_linux.s || exit 1
  for s in text rodata; do
    objcopy -O binary --only-section=.$s /tmp/sys_linux_def.o /tmp/def.$s
    objcopy -O binary --only-section=.$s $A/build/sys_linux.o /tmp/gated.$s
    if cmp -s /tmp/def.$s /tmp/gated.$s; then echo ".$s identical to the gated default build ($(stat -c %s /tmp/def.$s) B)"
    else echo ".$s DIFFERS from the gated default build"; fi
  done
else
  echo "(no $A/build/sys_linux.o to compare against — skipped)"
fi
echo "HPAB BUILD DONE"

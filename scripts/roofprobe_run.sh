#!/bin/bash
# roofprobe_run.sh — host characterisation for the G5 gate, the same way on
# every bare Linux ARM host:
#   1. memory bandwidth (scripts/g5_bwprobe.c): t=1 (per-core read rate a
#      single-threaded decode can hope for) and t=nproc (the host's total)
#   2. scheme probe over the real weights (scripts/roofprobe.c): engine
#      scheme (FP reduce per 32-wide block) vs llama scheme (fmla, one reduce
#      per row) on a DRAM-cold lm_head and a cache-resident gate_proj — tells
#      whether the engine's extra reduce is hidden on this µarch (M4 ≈ 0,
#      N2 12–19 %), i.e. the G2/G5 tension per host.
# Usage (CWD anywhere; sudo for drop_caches — cold runs are skipped without):
#   scripts/roofprobe_run.sh <model.asmbin> <outfile>
# Env: MARCH=armv8.2-a+dotprod+fp16   BW_T="1 4"  (bwprobe thread counts; empty = skip)
# Reference output: cobalt-profiling/profiling/fresh-2026-11-30/roofprobe_2026-11-30.txt
set -u
M="${1:?model.asmbin}"; OUT="${2:?outfile}"
MARCH="${MARCH:-armv8.2-a+dotprod+fp16}"
BW_T="${BW_T-1 $(nproc)}"
HERE="$(cd "$(dirname "$0")" && pwd)"
B="${TMPDIR:-/tmp}/llm-roofprobe.$$"; mkdir -p "$B"
gcc -O3 -march="$MARCH" -o "$B/roofprobe" "$HERE/roofprobe.c" || { echo "roofprobe build failed"; exit 1; }
[ -n "$BW_T" ] && gcc -O2 -pthread -o "$B/bwprobe" "$HERE/g5_bwprobe.c" || true

{
echo "# roofprobe on $(lscpu | grep -m1 'Model name' | cut -d: -f2 | sed 's/^ *//') ($(hostname), $(nproc) cpus), $(date -u +%FT%TZ), gcc $(gcc -dumpfullversion), -O3 -march=$MARCH"
echo "# usage: roofprobe <model> <offset_hex> <M> <K> <scale_bytes> <iters>; modes: 1=loads+SDOT (1 cvt/row) 2=engine FP reduce/block 3=llama fmla 1 reduce/row"
echo "# mode1 on a DRAM-cold tensor is page-fault bound (first touch of the mmap), not a bandwidth figure"
if [ -n "$BW_T" ] && [ -x "$B/bwprobe" ]; then
  echo "# --- read bandwidth (g5_bwprobe.c: 2 GB, 64-byte sweep, threads start on a barrier; 3 runs each) ---"
  for t in $BW_T; do for i in 1 2 3; do printf 'bwprobe threads=%-2s %8s GB/s\n' "$t" "$("$B/bwprobe" "$t")"; done; done
fi
if sudo -n true 2>/dev/null; then
  echo "# --- lm_head (offset 0x9830c0, M=151936, K=1024), DRAM-COLD: caches dropped before each run, iters=1 ---"
  for i in 1 2 3; do sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; "$B/roofprobe" "$M" 9830c0 151936 1024 2 1; done
else
  echo "# no passwordless sudo: DRAM-cold runs skipped"
fi
echo "# --- gate_proj layer 0 (offset 0xad89cc0, M=3072, K=1024), CACHE-RESIDENT: no drop, iters=200 ---"
for i in 1 2; do "$B/roofprobe" "$M" ad89cc0 3072 1024 2 200; done
} > "$OUT" 2>&1
cat "$OUT"
echo "roofprobe_run: wrote $OUT (binaries in $B)"

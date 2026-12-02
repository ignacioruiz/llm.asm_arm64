#!/bin/bash
# G2 cross-arch golden gate — runs ON the x86 VM.
# Usage: g2_run.sh <model.asmbin> <outfile>
set -u
M="$1"; OUT="$2"
E1=~/llm-asm/build/asm-llm          # FAST_Q8=1 (engine parity with ARM SDOT build)
: > "$OUT"
run() { # tag, extra args..., prompt
  local tag="$1"; shift
  local n="$1"; shift
  local t="$1"; shift
  "$E1" -m "$M" -p "$*" -n "$n" -t "$t" --print-tokens 2>&1 | grep GEN_TOKENS | sed "s/^/x86-$tag /" >> "$OUT"
}
run hi-t1 9 1 Hi
run hi-t2 9 2 Hi
run hi-t4 9 4 Hi
run raw-paris 12 1 "The capital of France is"
run raw-math 6 1 "1+1="
run raw-life 24 1 "The meaning of life is"
run chat-long 32 1 "Explain gravity to a five year old"
# determinism sweep: 5x same config must be byte-identical
for i in 1 2 3 4 5; do
  "$E1" -m "$M" -p Hi -n 9 -t 2 --print-tokens 2>&1 | grep GEN_TOKENS | sed "s/^/x86-det$i /" >> "$OUT"
done
exit 0

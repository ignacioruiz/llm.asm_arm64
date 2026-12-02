#!/bin/bash
# G2 suite v2 — flags now match the ARM captures exactly.
set -u
M="$1"; OUT="$2"
E1=~/llm-asm/build/asm-llm          # FAST_Q8=1
: > "$OUT"
r(){ local tag="$1" n="$2" t="$3" raw="$4"; shift 4
  if [ "$raw" = raw ]; then R="--raw"; else R=""; fi
  "$E1" -m "$M" -p "$*" -n "$n" -t "$t" $R --print-tokens 2>&1 | grep GEN_TOKENS | sed "s/^/x86-$tag /" >> "$OUT"; }
r hi-t1 9 1 no Hi
r hi-t2 9 2 no Hi
r hi-t4 9 4 no Hi
r raw-paris 12 1 raw "The capital of France is"
r raw-math 6 1 raw "1+1="
r raw-life 24 1 raw "The meaning of life is"
r chat-long 32 1 no "Explain gravity to a five year old"
for i in 1 2 3 4 5; do
  "$E1" -m "$M" -p Hi -n 9 -t 2 --print-tokens 2>&1 | grep GEN_TOKENS | sed "s/^/x86-det$i /" >> "$OUT"
done
exit 0

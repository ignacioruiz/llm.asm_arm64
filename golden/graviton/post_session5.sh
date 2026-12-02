#!/bin/bash
# post_session5.sh — does llama.cpp's DECODE touch the GGUF's duplicated token_embd table?
# (G5's normalization factor 1.2611 assumes it streams it: 798.5 vs our 633.2 MB/token.)
# The PMU is not usable in this Nitro guest (every event -> EINVAL) and the residency test
# cannot tell streaming from load-time prefetch. This test can:
#   while the engine runs, a second process keeps calling posix_fadvise(POSIX_FADV_DONTNEED)
#   on ONE byte range of the model file. Clean page-cache pages that no process has mapped
#   are dropped; a page the engine touches by its own loads is faulted back in (a MAJOR
#   fault) and, once mapped, can no longer be dropped. So
#       major faults of the run  =  distinct pages of that range the engine itself touched
#   (llama.cpp populates the page cache at load with madvise(WILLNEED) — prefetch, no touch.)
#   token_embd range : ~40,384 major faults if the table is streamed per token;
#                      at most a few hundred (one embedding row per token + readahead) if not
#   output.weight range (control: the lm_head, certainly streamed): ~40,384
#   no evictor        : ~0
# Usage: bash golden/post_session5.sh   (log post_session5.log; ends "POST5 DONE")
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
LL=$WS/thirdparty/llama.cpp; G=golden; LB=$LL/build-llama/bin/llama-bench
GGUF=$WS/models/qwen3-0.6b-q8_0.gguf; ASM=$WS/models/qwen3-0.6b-q8_0.asmbin
TB=165306368                                   # bytes of one 151936 x 1024 Q8_0 table (40,358 pages + 26)
log(){ echo "[post5 $(date -u +%T)Z] $*"; }
cat > /tmp/ru.c <<'C'
// ru.c — run a command, then report the child's elapsed time and page faults (getrusage)
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <sys/time.h>
int main(int argc, char **argv){
    if (argc < 2) return 2; fflush(NULL);
    struct timeval t0, t1; gettimeofday(&t0, 0); pid_t p = fork();
    if (!p) { execvp(argv[1], argv + 1); perror("exec"); _exit(127); }
    int st; struct rusage ru; wait4(p, &st, 0, &ru); gettimeofday(&t1, 0);
    fprintf(stderr, "ru: elapsed %.2f s   major faults %6ld   minor faults %ld\n",
            (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) / 1e6, ru.ru_majflt, ru.ru_minflt);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
C
cat > /tmp/evictor.py <<'PY'
# evictor.py <file> <offset> <length> <seconds> — keep dropping one range from the page cache
import os, sys, time
path, off, ln, secs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
fd = os.open(path, os.O_RDONLY); t_end = time.time() + secs; n = 0
while time.time() < t_end:
    os.posix_fadvise(fd, off, ln, os.POSIX_FADV_DONTNEED); n += 1; time.sleep(0.004)
print(f"evictor: {n} DONTNEED passes over [{off}, {off + ln}) of {os.path.basename(path)} in {secs:.0f} s")
PY
gcc -O2 -o /tmp/ru /tmp/ru.c || { echo "ru build failed"; exit 1; }
# tensor offsets in the GGUF (GGUFReader, see post_session3.log): output.weight then token_embd.weight
read -r OUT_OFF TB_OFF < <(venv/bin/python - "$GGUF" <<'PY'
import sys
from gguf import GGUFReader
t = {x.name: x.data_offset for x in GGUFReader(sys.argv[1], "r").tensors}
print(t["output.weight"], t["token_embd.weight"])
PY
)
echo "GGUF: output.weight at $OUT_OFF, token_embd.weight at $TB_OFF, $TB bytes each = $((TB/4096)) pages; one 4 KiB page = 3.8 embedding rows"
echo "warm-up run first, so that everything else is page-cached:"
( export LD_LIBRARY_PATH="$(dirname "$LB")"; "$LB" -m "$GGUF" -t 1 -p 0 -n 16 -ngl 0 -r 1 -o csv >/dev/null 2>&1 ); echo "  rc=$?"
lb(){ # <label> <evictor offset or ->
  local label="$1" off="$2" ev=""
  [ "$off" != "-" ] && { venv/bin/python /tmp/evictor.py "$GGUF" "$off" "$TB" 25 > "$G/graviton_evictor_$label.txt" 2>&1 & ev=$!; sleep 3; }
  echo "--- llama-bench -t 1 -n 16 -r 1   [evictor on: $label]"
  ( export LD_LIBRARY_PATH="$(dirname "$LB")"; /tmp/ru "$LB" -m "$GGUF" -t 1 -p 0 -n 16 -ngl 0 -r 1 -o csv >/dev/null ) 2>&1 | grep "^ru:"
  [ -n "$ev" ] && { wait "$ev" 2>/dev/null; cat "$G/graviton_evictor_$label.txt"; }
}
{
  lb none       -
  lb token_embd "$TB_OFF"
  lb output     "$OUT_OFF"
  lb token_embd_again "$TB_OFF"
} | tee "$G/graviton_llama_pagefaults.txt"
echo "--- control, our engine (asmbin: lm_head at 0x9830c0, streamed once per token)"
A_OFF=$((0x9830c0))
"$WS/repo/aarch64/build/asm-llm" -m "$ASM" -p "Write a detailed step by step recipe for baking sourdough bread" -n 16 -t 1 >/dev/null 2>&1
venv/bin/python /tmp/evictor.py "$ASM" "$A_OFF" "$TB" 20 > "$G/graviton_evictor_engine_lmhead.txt" 2>&1 & ev=$!; sleep 3
/tmp/ru "$WS/repo/aarch64/build/asm-llm" -m "$ASM" -p "Write a detailed step by step recipe for baking sourdough bread" -n 16 -t 1 2>&1 >/dev/null | grep "^ru:\|prefill" | tee -a "$G/graviton_llama_pagefaults.txt"
wait "$ev" 2>/dev/null; cat "$G/graviton_evictor_engine_lmhead.txt"
log "POST5 DONE"

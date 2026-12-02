#!/bin/bash
# post_session6.sh — does llama.cpp's DECODE read the GGUF's duplicated token_embd table?
# (G5's normalization factor 1.2611 assumes it streams it: 798.5 vs our 633.2 MB/token.)
# Two earlier attempts could not see decode's own touches on this host: the PMU is unusable
# in the Nitro guest (every event EINVAL), and posix_fadvise(DONTNEED) cannot drop pages
# the model loader has already mapped (major faults stayed 0 even for the lm_head control).
# This one can: while llama-bench runs, a second process (root) keeps calling
# process_madvise(MADV_PAGEOUT) on ONE byte range of llama-bench's mapping of the GGUF —
# that reclaims even mapped file pages, so a page is re-read from disk every time the
# engine reads it:
#   token_embd range : decode collapses if the table is streamed once per token;
#                      unchanged if only the current token's row (1-2 pages) is read
#   output.weight range (the lm_head, certainly streamed): collapse = the control
#   no evictor        : baseline
# 64 decode tokens per run: a PAGEOUT pass over the range takes a fraction of a second,
# so a run must outlast the pass to show the effect (8 tokens finish in ~0.15 s).
# Usage: bash golden/post_session6.sh   (needs sudo; log post_session6.log; ends "POST6 DONE")
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
LL=$WS/thirdparty/llama.cpp; G=golden; LB=$LL/build-llama/bin/llama-bench
GGUF=$WS/models/qwen3-0.6b-q8_0.gguf
TB=165306368                                   # bytes of one 151936 x 1024 Q8_0 table = 40,358 pages
log(){ echo "[post6 $(date -u +%T)Z] $*"; }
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
    fprintf(stderr, "ru: elapsed %.2f s   major faults %7ld   minor faults %ld\n",
            (t1.tv_sec - t0.tv_sec) + (t1.tv_usec - t0.tv_usec) / 1e6, ru.ru_majflt, ru.ru_minflt);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
C
cat > /tmp/pageout.py <<'PY'
# pageout.py <file> <offset> <length> <seconds>  (root) — keep reclaiming one range of llama-bench's
# mapping with process_madvise(MADV_PAGEOUT); pages survive only until the next pass
import ctypes, os, sys, time
path, OFF, LEN, SECS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
libc = ctypes.CDLL(None, use_errno=True); libc.syscall.restype = ctypes.c_long
class Iovec(ctypes.Structure): _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]
def find_pid():
    for p in os.listdir("/proc"):
        if p.isdigit():
            try: cmd = open(f"/proc/{p}/cmdline", "rb").read()
            except OSError: continue
            if b"llama-bench" in cmd and b"-m" in cmd: return int(p)
def find_map(pid):                      # virtual address of file offset OFF inside llama-bench
    try: maps = open(f"/proc/{pid}/maps")
    except OSError: return None
    for line in maps:
        f = line.split()
        if len(f) >= 6 and f[1][0] == "r" and os.path.basename(f[5]) == os.path.basename(path):
            s, e = (int(x, 16) for x in f[0].split("-")); o = int(f[2], 16)
            if o <= OFF < o + (e - s): return s + (OFF - o)
t_end = time.time() + SECS; pid = None; addr = None; pidfd = -1; passes = 0; last = 0; err = 0
while time.time() < t_end:
    if pid is None:
        pid = find_pid()
        if pid is None: time.sleep(0.002); continue
        pidfd = libc.syscall(434, pid, 0)                     # pidfd_open
        if pidfd < 0:
            err = ctypes.get_errno(); print(f"pidfd_open failed, errno {err}", flush=True)
            pid = None; time.sleep(0.002); continue
    if addr is None:
        addr = find_map(pid)
        if addr is None: time.sleep(0.002); continue
        print(f"mapping of offset {OFF} at 0x{addr:x} in pid {pid}, reclaiming {LEN} B", flush=True)
    iov = Iovec(ctypes.c_void_p(addr), LEN)
    ctypes.set_errno(0)
    last = libc.syscall(440, pidfd, ctypes.byref(iov), 1, 21, 0)   # process_madvise(MADV_PAGEOUT)
    if last < 0: err = ctypes.get_errno()
    passes += 1
    try:
        os.kill(pid, 0)
    except OSError:
        break                                                # llama-bench exited
    time.sleep(0.002)
print(f"evictor: {passes} PAGEOUT passes (last return {last}, errno {err}) over [{OFF}, {OFF + LEN})")
PY
gcc -O2 -o /tmp/ru /tmp/ru.c || { echo "ru build failed"; exit 1; }
read -r OUT_OFF TB_OFF < <(venv/bin/python - "$GGUF" <<'PY'
import sys
from gguf import GGUFReader
t = {x.name: x.data_offset for x in GGUFReader(sys.argv[1], "r").tensors}
print(t["output.weight"], t["token_embd.weight"])
PY
)
echo "GGUF: output.weight at $OUT_OFF, token_embd.weight at $TB_OFF, $TB bytes each = $((TB/4096)) pages of 4 KiB (3.8 embedding rows per page)"
echo "warm-up run first, so that everything else is page-cached:"
( export LD_LIBRARY_PATH="$(dirname "$LB")"; "$LB" -m "$GGUF" -t 1 -p 0 -n 4 -ngl 0 -r 1 -o csv >/dev/null 2>&1 ); echo "  rc=$?"
run(){ # <label> <offset or ->   : llama-bench -t 1 -n 64 -r 1 (64 decode tokens + warm-up), evictor optional
  local label="$1" off="$2" ev=""
  echo "--- llama-bench -t 1 -n 64 -r 1   [PAGEOUT evictor on: $label]"
  if [ "$off" != "-" ]; then
    sudo -n venv/bin/python /tmp/pageout.py "$GGUF" "$off" "$TB" 120 > "$G/graviton_pageout_$label.txt" 2>&1 &
    ev=$!; sleep 0.3
  fi
  ( export LD_LIBRARY_PATH="$(dirname "$LB")"; /tmp/ru "$LB" -m "$GGUF" -t 1 -p 0 -n 64 -ngl 0 -r 1 -o csv >/dev/null ) 2>&1 | grep "^ru:"
  [ -n "$ev" ] && { wait "$ev"; cat "$G/graviton_pageout_$label.txt"; }
}
{
  run baseline -
  run token_embd "$TB_OFF"
  run output "$OUT_OFF"
  run token_embd_again "$TB_OFF"
} | tee "$G/graviton_llama_pageout.txt"
log "POST6 DONE"

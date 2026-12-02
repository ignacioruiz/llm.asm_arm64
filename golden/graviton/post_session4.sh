#!/bin/bash
# post_session4.sh — DIRECT measurement of bytes streamed per decode token, both engines.
# The G5 gate's bandwidth-normalization factor 1.2611 (llama 798.5 vs our 633.2 MB/token)
# assumes llama.cpp streams BOTH GGUF tables (token_embd + the duplicated output.weight).
# The residency test (post_session3.sh) could not tell streaming from load-time touches;
# this one counts last-level-cache read misses with the PMUv3 counters the Nitro guest
# exposes (armv8_pmuv3_0), through a 40-line perf_event_open wrapper — nothing installed.
#   calibration : bwprobe reading a known 2 GiB        -> count x 64 B must give ~2 GiB
#   llama.cpp   : llama-bench -n 272 -r 1 vs -r 2      -> delta = exactly 272 tokens
#                 (same model load and warm-up in both runs, so they cancel)
#   engine      : asm-llm -n 16 vs -n 272 (default, --fast) -> delta = 256 tokens
# Usage: bash golden/post_session4.sh   (log post_session4.log; ends "POST4 DONE")
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
LL=$WS/thirdparty/llama.cpp; G=golden; LB=$LL/build-llama/bin/llama-bench
GGUF=$WS/models/qwen3-0.6b-q8_0.gguf; ASM=$WS/models/qwen3-0.6b-q8_0.asmbin
E="3b 37"      # PMUv3 raw events: 0x3B LL_CACHE_RD (last-level read misses), 0x37 L3D_CACHE_REFILL
log(){ echo "[post4 $(date -u +%T)Z] $*"; }
cat > /tmp/perfcount.c <<'C'
// perfcount.c — run a command under PMUv3 raw counters (inherited by its threads) and
// print the counts. usage: perfcount <event_hex>... -- command [args...]
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
static int open_ev(unsigned long cfg){
    struct perf_event_attr a; memset(&a, 0, sizeof a);
    a.size = sizeof a; a.type = PERF_TYPE_RAW; a.config = cfg;
    a.disabled = 1; a.inherit = 1; a.exclude_kernel = 1; a.exclude_hv = 1;
    int fd = (int)syscall(__NR_perf_event_open, &a, 0, -1, -1);
    if (fd < 0) { perror("perf_event_open"); exit(1); }
    if (ioctl(fd, PERF_EVENT_IOC_ENABLE, 0)) perror("enable");
    return fd;
}
int main(int argc, char **argv){
    int sep = 1; while (sep < argc && strcmp(argv[sep], "--")) sep++;
    if (sep < 2 || sep >= argc - 1 || sep - 1 > 8) { fprintf(stderr, "usage: perfcount <event_hex>... -- cmd args\n"); return 2; }
    int n = sep - 1, fds[8]; unsigned long long start[8];
    for (int i = 0; i < n; i++) { fds[i] = open_ev(strtoul(argv[i + 1], 0, 16)); if (read(fds[i], &start[i], 8) != 8) perror("read"); }
    fflush(NULL); pid_t p = fork();
    if (p == 0) { for (int i = 0; i < n; i++) ioctl(fds[i], PERF_EVENT_IOC_ENABLE, 0); execvp(argv[sep + 1], argv + sep + 1); perror("exec"); _exit(127); }
    int st; waitpid(p, &st, 0);
    for (int i = 0; i < n; i++) {
        unsigned long long v; if (lseek(fds[i], 0, SEEK_SET) < 0 || read(fds[i], &v, 8) != 8) v = start[i];
        ioctl(fds[i], PERF_EVENT_IOC_DISABLE, 0);
        printf("event 0x%02llx count %llu\n", (unsigned long long)strtoul(argv[i + 1], 0, 16), v - start[i]);
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
C
gcc -O2 -o /tmp/perfcount /tmp/perfcount.c || { echo "perfcount build failed"; exit 1; }
gcc -O2 -pthread -o /tmp/bwprobe "$WS/scripts/g5_bwprobe.c"
echo "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid)   pmu: $(ls /sys/bus/event_source/devices/ | tr '\n' ' ')"
PC=/tmp/perfcount; $PC 3b -- /bin/true >/dev/null 2>&1 || { PC="sudo -n /tmp/perfcount"; echo "unprivileged perf_event_open failed -> using sudo"; }
echo "=== calibration: bwprobe, 1 thread, reads a known 2.00 GiB (64 B per access) ==="
$PC $E -- /tmp/bwprobe 1
echo "=== llama-bench warm-up logic (source, for the record):"; grep -n -i -E "warm" "$LL/tools/llama-bench/llama-bench.cpp" | head -4
lb(){ # <n_gen> <reps>
  echo "--- llama-bench -t 1 -n $1 -r $2"
  ( export LD_LIBRARY_PATH="$(dirname "$LB")"; $PC $E -- "$LB" -m "$GGUF" -t 1 -p 0 -n "$1" -ngl 0 -r "$2" -o csv ) 2>&1 | grep -E "^event|warning|error" 
}
{ lb 272 1; lb 272 2; } | tee "$G/graviton_llama_pmuv3.txt"
eng(){ # <n_gen> <extra flags>
  echo "--- asm-llm -t 1 -n $1 $2"
  $PC $E -- "$WS/repo/aarch64/build/asm-llm" -m "$ASM" -p "Write a detailed step by step recipe for baking sourdough bread" -n "$1" -t 1 $2 2>/dev/null | grep -E "^event"
}
{ eng 16 ""; eng 272 ""; eng 16 "--fast"; eng 272 "--fast"; } | tee "$G/graviton_engine_pmuv3.txt"
log "POST4 DONE"

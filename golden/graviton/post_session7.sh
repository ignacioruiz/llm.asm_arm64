#!/bin/bash
# post_session7.sh — bytes of WEIGHTS each engine reads per decode token, counted directly.
# post_session6.sh made 0 PAGEOUT passes: llama-bench never showed a mapping of the GGUF, so
# its weights are not file-backed on this build and no page-fault method can see them.
# In-memory method: MADV_COLD (advice 20) through process_madvise clears the accessed bits
# of a VMA's pages; /proc/<pid>/smaps "Referenced:" counts the pages accessed since then.
# Every decode token reads the same weight pages, so after ONE full token the count
# saturates at the distinct weight pages a token touches:
#   633.2 MB = 154,600 pages  -> one embedding row per token (factor 1.0 is the right one)
#   798.5 MB = 195,000 pages  -> the duplicated token_embd table is streamed (factor 1.2611)
# Control: our engine on the same host (expected 154,600 pages).
# Usage: bash golden/post_session7.sh   (needs sudo; log post_session7.log; ends "POST7 DONE")
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
LL=$WS/thirdparty/llama.cpp; G=golden; LB=$LL/build-llama/bin/llama-bench
GGUF=$WS/models/qwen3-0.6b-q8_0.gguf; ASM=$WS/models/qwen3-0.6b-q8_0.asmbin
log(){ echo "[post7 $(date -u +%T)Z] $*"; }
cat > /tmp/coldref.py <<'PY'
# coldref.py <pid> <hex start> <hex end>  (root) — MADV_COLD the range via process_madvise,
# then watch the VMA's "Referenced:" in /proc/<pid>/smaps
import ctypes, sys, time
pid, S, E = int(sys.argv[1]), int(sys.argv[2], 16), int(sys.argv[3], 16)
libc = ctypes.CDLL(None, use_errno=True); libc.syscall.restype = ctypes.c_long
class Iovec(ctypes.Structure): _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]
fd = libc.syscall(434, pid, 0); print(f"pidfd_open -> {fd} errno {ctypes.get_errno()}")
def vma_stats():                        # Size / Rss / Referenced of the VMA starting at S
    st, on = {}, False
    for line in open(f"/proc/{pid}/smaps"):
        if line[0] not in " \t": on = line.startswith(f"{S:x}-")
        elif on:
            k = line.split(":")[0]
            if k in ("Size", "Rss", "Referenced"): st[k] = int(line.split()[1])
        if on and line.startswith("VmFlags"): break
    return st
print("before:", vma_stats())
iov = Iovec(ctypes.c_void_p(S), E - S); t0 = time.time()
r = libc.syscall(440, fd, ctypes.byref(iov), 1, 20, 0)        # process_madvise(MADV_COLD)
t1 = time.time(); print(f"MADV_COLD over {E - S} B -> {r} errno {ctypes.get_errno()} in {(t1 - t0) * 1e3:.1f} ms")
for d in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
    while time.time() - t1 < d: time.sleep(0.002)
    ref = vma_stats().get("Referenced", 0)
    print(f"  +{d:.1f} s: Referenced {ref} kB = {ref * 1024 // 4096} pages ({ref / 1024:.0f} MiB)")
PY
bigvma(){ # <pid> -> "start end kb" of the largest VMA if it is >= 500 MB, else nothing
  awk -F'[- ]' '/^[0-9a-f]+-[0-9a-f]+ /{s=strtonum("0x"$1); e=strtonum("0x"$2); if (e-s>mx){mx=e-s; a=$1; b=$2}} END{if (mx>=500*1048576) printf "%s %s %d\n", a, b, mx/1024}' /proc/$1/maps
}
biglist(){ # <pid> -> every VMA >= 50 MB, size prefixed
  awk -F'[- ]' '/^[0-9a-f]+-[0-9a-f]+ /{s=strtonum("0x"$1); e=strtonum("0x"$2); if (e-s>=50*1048576) printf "  %6d MB  %s", (e-s)/1048576, $0}' /proc/$1/maps
}
waitbig(){ # <comm> -> pid once it has a VMA >= 500 MB (then time to finish loading + warm-up)
  local p; for i in $(seq 300); do p=$(pgrep -x "$1"); [ -n "$p" ] && [ -n "$(bigvma "$p")" ] && break; sleep 0.1; done
  sleep 1.5; echo "$p"
}
measure(){ # <pid> <outfile> <label>
  local S E KB; read -r S E KB < <(bigvma "$1")
  echo "pid $1; largest VMA $S-$E = $KB kB; VMAs >= 50 MB:"; biglist "$1"
  sudo -n venv/bin/python /tmp/coldref.py "$1" "$S" "$E" | tee "$2"
  echo "--- second measurement"
  sudo -n venv/bin/python /tmp/coldref.py "$1" "$S" "$E" | tee -a "$2"
}
echo "=== build: is the pairing llama.cpp built with mmap model loading? ==="
grep -i "mmap" "$WS/cmake-build-llama.log" "$LL/build-llama/CMakeCache.txt" 2>/dev/null | head -5
grep -n -i "mmap" "$LL/tools/llama-bench/llama-bench.cpp" | head -6
grep -rn "GGML_USE_MMAP" "$LL/src/CMakeLists.txt" "$LL/ggml/src/ggml-cpu/CMakeLists.txt" "$LL/ggml/CMakeLists.txt" 2>/dev/null | head -6
echo "=== llama.cpp: llama-bench -t 1 -p 0 -n 1024 -r 1 ==="
( export LD_LIBRARY_PATH="$(dirname "$LB")"; "$LB" -m "$GGUF" -t 1 -p 0 -n 1024 -ngl 0 -r 1 -o csv >/dev/null 2>&1 ) &
P=$(waitbig llama-bench)
measure "$P" "$G/graviton_coldref_llama.txt" llama
pkill -x llama-bench; sleep 1
echo "=== our engine: asm-llm -t 1 -n 1024 ==="
"$WS/repo/aarch64/build/asm-llm" -m "$ASM" -p "Write a detailed step by step recipe for baking sourdough bread" -n 1024 -t 1 >/dev/null 2>&1 &
P=$(waitbig asm-llm)
measure "$P" "$G/graviton_coldref_engine.txt" engine
pkill -x asm-llm; wait
log "POST7 DONE"

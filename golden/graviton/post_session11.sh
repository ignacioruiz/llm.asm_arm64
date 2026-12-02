#!/bin/bash
# post_session11.sh — per-chunk map of what a decode token touches inside each weight region.
# post_session10.sh: llama.cpp's merged anonymous region (1.33 GiB: weight copies + KV cache +
# compute buffers) re-references ~193,000 pages within 25-50 ms of a MADV_COLD — more than
# blocks + one lm_head copy (154,600 pages) and close to the 195,000 pages of the
# 798.5 MB/token accounting — while the GGUF mapping holding token_embd.weight gets ~26
# pages per token. This script says WHICH pages: for every 16 MiB chunk of a region, clear
# its accessed bits (MADV_COLD), read the region's smaps "Referenced:" right after the clear
# and again >= 2 tokens later; the difference = the chunk's pages touched in between.
# A chunk read every token shows its full 4096 pages; a KV/compute chunk shows a fraction.
# Control: the same map over our engine's asmbin mapping (every chunk should read 4096).
# Usage: bash golden/post_session11.sh  (needs sudo; log post_session11.log; ends "POST11 DONE")
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
LL=$WS/thirdparty/llama.cpp; G=golden; LB=$LL/build-llama/bin/llama-bench
GGUF=$WS/models/qwen3-0.6b-q8_0.gguf; ASM=$WS/models/qwen3-0.6b-q8_0.asmbin
log(){ echo "[post11 $(date -u +%T)Z] $*"; }
for c in llama-bench asm-llm; do pgrep -x "$c" >/dev/null && { echo "a $c is already running — abort"; exit 1; }; done
cat > /tmp/chunkmap.py <<'PY'
# chunkmap.py <pid> <spec> <chunk_MiB>  (root) — per-chunk map of the pages decode touches in
# one VMA. spec = file:<basename> | anon:<min_bytes>:<max_bytes>
import ctypes, os, re, sys, time
pid, spec, CH = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) * 1048576
libc = ctypes.CDLL(None, use_errno=True); libc.syscall.restype = ctypes.c_long
class Iovec(ctypes.Structure): _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]
hdr = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) (\S+) (\S+) (\S+)(?:\s+(.*))?")
kind, _, arg = spec.partition(":")
def vmas():
    out = []
    for line in open(f"/proc/{pid}/maps"):
        m = hdr.match(line)
        if not m: continue
        s, e = int(m[1], 16), int(m[2], 16); path = (m[7] or "").strip()
        if kind == "file" and path and os.path.basename(path) == arg: out.append((s, e, m[3], path))
        elif kind == "anon" and not path:
            lo, hi = (int(x) for x in arg.split(":"))
            if lo <= e - s <= hi: out.append((s, e, m[3], "anon"))
    return out
def smaps_field(S, name):
    on = False
    for line in open(f"/proc/{pid}/smaps"):
        if hdr.match(line): on = line.startswith(f"{S:x}-")
        elif on and line.startswith(name + ":"): return int(line.split()[1])
        if on and line.startswith("VmFlags"): break
    return None
fd = libc.syscall(434, pid, 0)
if fd < 0: print(f"pidfd_open failed, errno {ctypes.get_errno()}"); sys.exit(1)
found = vmas(); print(f"pid {pid}: {len(found)} matching VMA(s), chunk {CH // 1048576} MiB")
for S, E, perms, path in found:
    if E - S < 4 * CH: continue
    print(f"VMA {S:x}-{E:x} {perms} {path}: {E - S} B; Size {smaps_field(S, 'Size')} kB, Rss {smaps_field(S, 'Rss')} kB")
    print("  chunk  offset_MiB  drop_pg  touched_pg / npg     bar (60 chars = every page of the chunk)")
    tot_drop = tot_touch = 0
    for i, a in enumerate(range(S, E, CH)):
        b = min(a + CH, E); npg = (b - a) // 4096
        rb = smaps_field(S, "Referenced")
        iov = Iovec(ctypes.c_void_p(a), b - a)
        libc.syscall(440, fd, ctypes.byref(iov), 1, 20, 0)      # process_madvise(MADV_COLD) on the chunk
        rc = smaps_field(S, "Referenced"); t0 = time.time()
        while time.time() - t0 < 0.08: time.sleep(0.002)
        ra = smaps_field(S, "Referenced")
        if rb is None or rc is None or ra is None: print("  <process exited>"); break
        d = max(0, rb - rc) // 4; t = max(0, ra - rc) // 4
        tot_drop += d; tot_touch += t
        print(f"  {i:5d}  {(a - S) // 1048576:9d}  {d:7d}  {t:10d} / {npg:<6d}  {'#' * min(60, t * 60 // npg)}")
    print(f"  TOTAL: drop {tot_drop} pages ({tot_drop*4/1024:.1f} MiB), touched {tot_touch} pages ({tot_touch*4/1024:.1f} MiB)")
PY
waitproc(){ # <comm> -> pid once it exists (then time to load + warm up)
  local p; for i in $(seq 300); do p=$(pgrep -x "$1"); [ -n "$p" ] && break; sleep 0.1; done
  sleep 1.5; echo "$p"
}
echo "=== llama.cpp: llama-bench -t 1 -p 0 -n 4096 -r 1 ==="
( export LD_LIBRARY_PATH="$(dirname "$LB")"; exec "$LB" -m "$GGUF" -t 1 -p 0 -n 4096 -ngl 0 -r 1 -o csv ) >/dev/null 2>&1 &
P=$(waitproc llama-bench)
sudo -n venv/bin/python /tmp/chunkmap.py "$P" anon:104857600:4000000000 16 | tee "$G/graviton_chunkmap_llama_anon.txt"
pkill -x llama-bench; sleep 1
( export LD_LIBRARY_PATH="$(dirname "$LB")"; exec "$LB" -m "$GGUF" -t 1 -p 0 -n 4096 -ngl 0 -r 1 -o csv ) >/dev/null 2>&1 &
P=$(waitproc llama-bench)
sudo -n venv/bin/python /tmp/chunkmap.py "$P" file:qwen3-0.6b-q8_0.gguf 16 | tee "$G/graviton_chunkmap_llama_gguf.txt"
pkill -x llama-bench; sleep 1
echo "=== our engine: asm-llm -t 1 -n 4096 ==="
( exec "$WS/repo/aarch64/build/asm-llm" -m "$ASM" -p "Write a detailed step by step recipe for baking sourdough bread" -n 4096 -t 1 ) >/dev/null 2>&1 &
P=$(waitproc asm-llm)
sudo -n venv/bin/python /tmp/chunkmap.py "$P" file:qwen3-0.6b-q8_0.asmbin 16 | tee "$G/graviton_chunkmap_engine.txt"
pkill -x asm-llm; wait
log "POST11 DONE"

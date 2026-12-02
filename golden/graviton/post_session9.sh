#!/bin/bash
# post_session9.sh — where llama.cpp reads its weights from, per decode token (direct count).
# post_session8.sh's first measurement (interrupted run, kept in post_session8.log) showed the
# GGUF mapping (token_embd + blocks) receiving only ~26 pages per token — one 64 KiB cont-pte
# block per embedding lookup — so the per-token weight streams come from anonymous memory:
# the ~911 MiB VMA (a private copy of the 28 blocks + KV cache + compute buffers) and the
# ~158 MiB VMA (the output.weight copy). This script counts those two, the GGUF mapping again,
# and our engine's asmbin mapping. Method as in post_session8.sh: MADV_COLD clears the accessed
# bits, smaps "Referenced:" counts the pages touched since; every token reads the same pages,
# so the count saturates after one full token.
#   blocks copy      467.9 MB = 114,235 pages (+ a few hundred for KV / compute per token)
#   lm_head copy     165.3 MB =  40,358 pages
#   GGUF mapping     ~26 pages per token, not saturating (one embedding row per token)
#   engine asmbin    633.2 MB = 154,600 pages
# Usage: bash golden/post_session9.sh   (needs sudo; log post_session9.log; ends "POST9 DONE")
set -u
WS=$HOME/llm-asm; cd "$WS" || exit 1
LL=$WS/thirdparty/llama.cpp; G=golden; LB=$LL/build-llama/bin/llama-bench
GGUF=$WS/models/qwen3-0.6b-q8_0.gguf; ASM=$WS/models/qwen3-0.6b-q8_0.asmbin
log(){ echo "[post9 $(date -u +%T)Z] $*"; }
for c in llama-bench asm-llm; do pgrep -x "$c" >/dev/null && { echo "a $c is already running — abort"; exit 1; }; done
cat > /tmp/coldref.py <<'PY'
# coldref.py <pid> <spec>...  (root) — for each VMA matching a spec: MADV_COLD it through
# process_madvise (clears the accessed bits), then watch its "Referenced:" in smaps.
#   spec = file:<basename>               file-backed VMA naming that file
#        | anon:<min_bytes>:<max_bytes>  anonymous VMA whose size lies in the range
import ctypes, os, re, sys, time
pid, specs = int(sys.argv[1]), sys.argv[2:]
libc = ctypes.CDLL(None, use_errno=True); libc.syscall.restype = ctypes.c_long
class Iovec(ctypes.Structure): _fields_ = [("base", ctypes.c_void_p), ("len", ctypes.c_size_t)]
hdr = re.compile(r"^([0-9a-f]+)-([0-9a-f]+) (\S+) (\S+) (\S+) (\S+)(?:\s+(.*))?")
def vmas():
    out = []
    for line in open(f"/proc/{pid}/maps"):
        m = hdr.match(line)
        if not m: continue
        s, e = int(m[1], 16), int(m[2], 16); path = (m[7] or "").strip()
        for sp in specs:
            kind, _, arg = sp.partition(":")
            if kind == "file" and path and os.path.basename(path) == arg: out.append((s, e, m[3], path))
            elif kind == "anon" and not path:
                lo, hi = (int(x) for x in arg.split(":"))
                if lo <= e - s <= hi: out.append((s, e, m[3], "anon"))
    return out
def vma_stats(S):                       # Size / Rss / Referenced (kB) of the VMA starting at S
    st, on = {}, False
    for line in open(f"/proc/{pid}/smaps"):
        if hdr.match(line): on = line.startswith(f"{S:x}-")
        elif on:
            k = line.split(":")[0]
            if k in ("Size", "Rss", "Referenced"): st[k] = int(line.split()[1])
        if on and line.startswith("VmFlags"): break
    return st
fd = libc.syscall(434, pid, 0)
if fd < 0: print(f"pidfd_open failed, errno {ctypes.get_errno()}"); sys.exit(1)
found = vmas(); print(f"pid {pid}: {len(found)} matching VMA(s)")
for S, E, perms, path in found:
    st = vma_stats(S)
    print(f"VMA {S:x}-{E:x} {perms} {path}: Size {st.get('Size')} kB, Rss {st.get('Rss')} kB, Referenced {st.get('Referenced')} kB")
    iov = Iovec(ctypes.c_void_p(S), E - S); t0 = time.time()
    r = libc.syscall(440, fd, ctypes.byref(iov), 1, 20, 0)        # process_madvise(MADV_COLD)
    t1 = time.time(); print(f"  MADV_COLD over {E - S} B -> {r} errno {ctypes.get_errno()} in {(t1 - t0) * 1e3:.1f} ms")
    for d in (0.1, 0.2, 0.4, 0.8, 1.6, 3.2):
        while time.time() - t1 < d: time.sleep(0.002)
        ref = vma_stats(S).get("Referenced", 0)
        print(f"    +{d:.1f} s: Referenced {ref} kB = {ref * 1024 // 4096} pages ({ref / 1024:.0f} MiB)")
PY
waitproc(){ # <comm> -> pid once it exists (then time to load + warm up)
  local p; for i in $(seq 300); do p=$(pgrep -x "$1"); [ -n "$p" ] && break; sleep 0.1; done
  sleep 1.5; echo "$p"
}
echo "=== llama.cpp: llama-bench -t 1 -p 0 -n 4096 -r 1  (two independent runs) ==="
for i in 1 2; do
  ( export LD_LIBRARY_PATH="$(dirname "$LB")"; exec "$LB" -m "$GGUF" -t 1 -p 0 -n 4096 -ngl 0 -r 1 -o csv ) >/dev/null 2>&1 &
  P=$(waitproc llama-bench)
  echo "--- run $i, $(date -u +%T)Z" | tee -a "$G/graviton_coldref3_llama.txt"
  sudo -n venv/bin/python /tmp/coldref.py "$P" file:qwen3-0.6b-q8_0.gguf anon:165306368:171000000 anon:900000000:960000000 | tee -a "$G/graviton_coldref3_llama.txt"
  pkill -x llama-bench; sleep 1
done
echo "=== our engine: asm-llm -t 1 -n 4096  (two independent runs) ==="
for i in 1 2; do
  ( exec "$WS/repo/aarch64/build/asm-llm" -m "$ASM" -p "Write a detailed step by step recipe for baking sourdough bread" -n 4096 -t 1 ) >/dev/null 2>&1 &
  P=$(waitproc asm-llm)
  echo "--- run $i, $(date -u +%T)Z" | tee -a "$G/graviton_coldref3_engine.txt"
  sudo -n venv/bin/python /tmp/coldref.py "$P" file:qwen3-0.6b-q8_0.asmbin | tee -a "$G/graviton_coldref3_engine.txt"
  pkill -x asm-llm; sleep 1
done
wait
log "POST9 DONE"

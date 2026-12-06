#!/usr/bin/env python3
"""
aarch64/tests/test_phase2.py — Phase 2 QA Gate Verification Suite.

Covers:
  1. Malformed .asmbin fuzz/negative suite (Part 5 #5) + positive -1 b2t test
  2. Startup AT_HWCAP CPU feature gate (qemu-aarch64 -cpu cortex-a53 -> exit 4;
     qemu-aarch64 -cpu max -> exit 0)
  3. CLI TOK_TOO_LONG error handling (prompt > 8192 tokens -> exit 3)
  4. test_stage1a smoke test with pretok.o + tokenizer.o
  5. Production ELF, hex FP constants, .arch, .note.GNU-stack, .type/.size,
     dual-assembler (GNU as & clang), and bare-metal seam checks
"""

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synth_asmbin import generate_synth_asmbin

HDR_MAGIC          = 0
HDR_VERSION        = 4
HDR_DIM            = 8
HDR_HIDDEN_DIM     = 12
HDR_N_LAYERS       = 16
HDR_N_HEADS        = 20
HDR_N_KV_HEADS     = 24
HDR_HEAD_DIM       = 28
HDR_VOCAB_SIZE     = 32
HDR_MAX_SEQ_LEN    = 36
HDR_HT_MASK        = 56
HDR_OFF_TOKENIZER  = 64
HDR_OFF_EMBED      = 72
HDR_OFF_LAYERS     = 80
HDR_LAYER_STRIDE   = 88
HDR_OFF_FINAL_NORM = 96
HDR_FILE_SIZE      = 104

PROD_SRCS = [
    "aarch64/sys_linux.s",
    "aarch64/strutil.s",
    "aarch64/tp_hal_linux.s",
    "aarch64/threads.s",
    "aarch64/pretok.s",
    "aarch64/tokenizer.s",
    "aarch64/math.s",
    "aarch64/matmul.s",
    "aarch64/matmul_i8mm.s",
    "aarch64/transformer.s",
    "aarch64/main.s",
    "aarch64/prof.s",
]


def main():
    ap = argparse.ArgumentParser(description="Phase 2 QA Gate Suite")
    ap.add_argument("--bin", default="aarch64/build/asm-llm")
    ap.add_argument("--stage1a", default="aarch64/build/test_stage1a")
    args = ap.parse_args()
    asm_bin = args.bin

    results = []

    def record(name: str, ok: bool, detail: str):
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name:<48s} {detail}")
        results.append((name, ok, detail))

    base_path = "/tmp/p2_base_v2.asmbin"
    generate_synth_asmbin(base_path, variant="v2", seed=12345, force_eos=False, max_seq_len=64)
    with open(base_path, "rb") as f:
        base_bytes = f.read()

    # Parse key offsets from base_bytes
    vocab_size = struct.unpack_from("<I", base_bytes, HDR_VOCAB_SIZE)[0]
    ht_mask = struct.unpack_from("<I", base_bytes, HDR_HT_MASK)[0]
    off_tok = struct.unpack_from("<Q", base_bytes, HDR_OFF_TOKENIZER)[0]
    layer_stride = struct.unpack_from("<Q", base_bytes, HDR_LAYER_STRIDE)[0]
    file_size = struct.unpack_from("<Q", base_bytes, HDR_FILE_SIZE)[0]
    off_b2t, off_offs, off_bytes, off_ht = struct.unpack_from("<QQQQ", base_bytes, off_tok)

    # ==================== 1. Malformed .asmbin fuzz/negative suite ====================
    def run_mutated(label: str, mutator, expect_rc: int = 2):
        buf = bytearray(base_bytes)
        res = mutator(buf)
        if res is not None:
            buf = res
        fd, path = tempfile.mkstemp(prefix="p2_fuzz_", suffix=".asmbin", dir="/tmp")
        try:
            os.write(fd, buf)
            os.close(fd)
            p = subprocess.run(
                [asm_bin, "-m", path, "-p", "hi", "-n", "1", "-t", "1"],
                capture_output=True, text=True, timeout=15,
            )
            err = p.stderr.strip().replace("\n", " | ")
            if expect_rc == 0:
                ok = (p.returncode == 0)
            else:
                ok = (p.returncode == expect_rc) and (len(err) > 0) and (not re.search(r"1844674407370955\d+", err))
            record(f"fuzz: {label}", ok, f"rc={p.returncode} (exp={expect_rc}) err={err[:90]!r}")
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def set_u32(off, val):
        def fn(b):
            struct.pack_into("<I", b, off, val)
        return fn

    def set_u64(off, val):
        def fn(b):
            struct.pack_into("<Q", b, off, val)
        return fn

    # Truncated files (<128 B)
    run_mutated("truncated 0B", lambda b: bytearray(b""))
    run_mutated("truncated 64B", lambda b: bytearray(b[:64]))
    run_mutated("truncated 127B", lambda b: bytearray(b[:127]))

    # HDR_FILE_SIZE bounds
    run_mutated("HDR_FILE_SIZE > file_size", set_u64(HDR_FILE_SIZE, file_size + 64))
    run_mutated("HDR_FILE_SIZE < 128", set_u64(HDR_FILE_SIZE, 64))

    # Bad magic / version
    run_mutated("bad magic", lambda b: b.__setitem__(slice(0, 4), b"NOPE"))
    run_mutated("bad version=0", set_u32(HDR_VERSION, 0))
    run_mutated("bad version=3", set_u32(HDR_VERSION, 3))

    # All 8 dims == 0
    for dname, doff in [
        ("dim=0", HDR_DIM),
        ("hidden_dim=0", HDR_HIDDEN_DIM),
        ("n_layers=0", HDR_N_LAYERS),
        ("n_heads=0", HDR_N_HEADS),
        ("n_kv_heads=0", HDR_N_KV_HEADS),
        ("head_dim=0", HDR_HEAD_DIM),
        ("vocab_size=0", HDR_VOCAB_SIZE),
        ("max_seq_len=0", HDR_MAX_SEQ_LEN),
    ]:
        run_mutated(dname, set_u32(doff, 0))

    # Non-32-multiple dims
    run_mutated("dim=48 (not %32)", set_u32(HDR_DIM, 48))
    run_mutated("hidden_dim=48 (not %32)", set_u32(HDR_HIDDEN_DIM, 48))
    run_mutated("head_dim=16 (not %32)", set_u32(HDR_HEAD_DIM, 16))

    # GQA divisibility & ordering
    run_mutated("n_heads=5 % n_kv_heads=2 != 0", set_u32(HDR_N_HEADS, 5))
    run_mutated("n_heads=2 < n_kv_heads=4", lambda b: (
        struct.pack_into("<I", b, HDR_N_HEADS, 2),
        struct.pack_into("<I", b, HDR_N_KV_HEADS, 4),
    ) and None)

    # Limit bounds: n_layers > 255, K > 16384
    run_mutated("n_layers=256 (> MAX_LAYERS=255)", set_u32(HDR_N_LAYERS, 256))
    run_mutated("dim=16416 (> Q8_MAX_K=16384)", set_u32(HDR_DIM, 16416))
    run_mutated("hidden_dim=16416 (> Q8_MAX_K=16384)", set_u32(HDR_HIDDEN_DIM, 16416))
    run_mutated("q_dim=513*32=16416 (> Q8_MAX_K)", lambda b: (
        struct.pack_into("<I", b, HDR_N_HEADS, 513),
        struct.pack_into("<I", b, HDR_N_KV_HEADS, 1),
    ) and None)

    # Invalid ht_mask
    run_mutated("ht_mask=0", set_u32(HDR_HT_MASK, 0))
    run_mutated("ht_mask=524286 (not pow2-1)", set_u32(HDR_HT_MASK, 524286))
    run_mutated("ht_mask=0x01FFFFFF (> 16M-1)", set_u32(HDR_HT_MASK, 0x01FFFFFF))

    # 64-bit overflow offsets
    ovf = 0xFFFFFFFFFFFFFFF0
    run_mutated("off_tokenizer overflow", set_u64(HDR_OFF_TOKENIZER, ovf))
    run_mutated("off_embed overflow", set_u64(HDR_OFF_EMBED, ovf))
    run_mutated("off_layers overflow", set_u64(HDR_OFF_LAYERS, ovf))
    run_mutated("off_final_norm overflow", set_u64(HDR_OFF_FINAL_NORM, ovf))
    run_mutated("TOKH_OFF_B2T overflow", set_u64(off_tok + 0, ovf))
    run_mutated("TOKH_OFF_OFFSETS overflow", set_u64(off_tok + 8, ovf))
    run_mutated("TOKH_OFF_HT overflow", set_u64(off_tok + 24, ovf))

    # layer_stride < computed_layer_bytes
    run_mutated("layer_stride < computed_layer_bytes", set_u64(HDR_LAYER_STRIDE, layer_stride - 64))

    # Non-monotonic tok_offs & tok_offs[vocab] > avail
    def mut_nonmono_offs(b):
        p = off_tok + off_offs + 10 * 4
        v10, v11 = struct.unpack_from("<II", b, p)
        struct.pack_into("<II", b, p, v11 + 5, v10)
    run_mutated("non-monotonic tok_offs", mut_nonmono_offs)

    def mut_offs_oob(b):
        p = off_tok + off_offs + vocab_size * 4
        struct.pack_into("<I", b, p, file_size + 100)
    run_mutated("tok_offs[vocab] > tok_bytes_avail", mut_offs_oob)

    # byte_to_tok invalid ID & POSITIVE -1 unmapped byte test
    run_mutated("b2t[0] == vocab_size (OOB)", set_u32(off_tok + off_b2t, vocab_size))
    run_mutated("POSITIVE b2t[0x80] == -1 unmapped", set_u32(off_tok + off_b2t + 0x80 * 4, 0xFFFFFFFF), expect_rc=0)

    # Full merge HT (0 empty slots)
    def mut_full_ht(b):
        ht_start = off_tok + off_ht
        ht_len = (ht_mask + 1) * 16
        arr = np.frombuffer(b, dtype=np.uint32, count=ht_len // 4, offset=ht_start)
        arr[0::4] = 0      # key_lo
        arr[1::4] = 0      # key_hi
        arr[2::4] = 0      # merged_id
        arr[3::4] = 0      # rank = 0 (non-empty!)
    run_mutated("full merge HT (0 empty slots)", mut_full_ht)

    # Out-of-range merged_id / key_lo / key_hi in a used HT slot
    def mut_ht_entry(field_u32_idx, val):
        def fn(b):
            slot0 = off_tok + off_ht
            struct.pack_into("<QII", b, slot0, (1 << 32) | 2, 3, 0)  # valid non-empty entry
            struct.pack_into("<I", b, slot0 + field_u32_idx * 4, val)
        return fn
    run_mutated("HT key_lo >= vocab_size", mut_ht_entry(0, vocab_size))
    run_mutated("HT key_hi >= vocab_size", mut_ht_entry(1, vocab_size))
    run_mutated("HT merged_id >= vocab_size", mut_ht_entry(2, vocab_size))

    # ==================== 2. Startup AT_HWCAP gate ====================
    p_a53 = subprocess.run(
        ["qemu-aarch64", "-cpu", "cortex-a53", asm_bin, "-h"],
        capture_output=True, text=True, timeout=15,
    )
    ok_a53 = (p_a53.returncode == 4) and ("CPU" in p_a53.stderr or "asimddp" in p_a53.stderr.lower())
    record(
        "HWCAP gate: qemu -cpu cortex-a53 exits 4", ok_a53,
        f"rc={p_a53.returncode} stderr={p_a53.stderr.strip()!r}",
    )

    p_max = subprocess.run(
        ["qemu-aarch64", "-cpu", "max", asm_bin, "-m", base_path, "-p", "hi", "-n", "2", "-t", "1"],
        capture_output=True, text=True, timeout=30,
    )
    record(
        "HWCAP gate: qemu -cpu max passes (exit 0)", p_max.returncode == 0,
        f"rc={p_max.returncode}",
    )

    # ==================== 3. CLI TOK_TOO_LONG ====================
    long_prompt = "a " * 5000  # ~10,000 tokens > MAX_PROMPT_TOKENS (8192)
    p_long = subprocess.run(
        [asm_bin, "-m", base_path, "-p", long_prompt, "-n", "1", "-t", "1"],
        capture_output=True, text=True, timeout=20,
    )
    ok_long = (p_long.returncode == 3) and ("too long" in p_long.stderr.lower())
    record(
        "CLI TOK_TOO_LONG: >8192-tok prompt exits 3", ok_long,
        f"rc={p_long.returncode} stderr={p_long.stderr.strip()!r}",
    )

    # ==================== 4. test_stage1a smoke test ====================
    p_s1a = subprocess.run(
        [args.stage1a, base_path],
        capture_output=True, text=True, timeout=15,
    )
    ok_s1a = (p_s1a.returncode == 0) and ("PROMPT_TOKENS:" in p_s1a.stdout or "PROMPT_TOKENS:" in p_s1a.stderr)
    record(
        "test_stage1a smoke test (with pretok.o)", ok_s1a,
        f"rc={p_s1a.returncode}",
    )

    # ==================== 5. Source, ELF, Dual-Assembler & Seam Hygiene ====================
    # 5a. Zero .float / .double literals & zero +fp16 in .arch & .note.GNU-stack present
    bad_fp_lit = []
    bad_arch = []
    missing_stack_note = []
    missing_type_size = []
    for src in PROD_SRCS:
        with open(src, "r", encoding="utf-8") as f:
            txt = f.read()
        for ln_no, ln in enumerate(txt.splitlines(), 1):
            code = ln.split("//", 1)[0]
            if re.search(r"\.(float|double)\b", code):
                bad_fp_lit.append(f"{src}:{ln_no}")
            if re.search(r"\.arch\b.*\+fp16", code):
                bad_arch.append(f"{src}:{ln_no}")
        if '.section .note.GNU-stack,"",@progbits' not in txt:
            missing_stack_note.append(src)
        # Check every .global symbol that is a text label (not .bss/.data object) has .type and .size
        for m in re.finditer(r"^\s*\.global\s+([A-Za-z0-9_]+)", txt, re.M):
            sym = m.group(1)
            # Exclude pure data objects (.type sym, %object or defined in .bss/.data)
            if sym in ("g_ctx", "g_fp16_scales", "g_fast", "g_use_i8mm",
                       "q8_xq", "q8_xs", "q8b_xq", "q8b_xs",
                       "g_page_size", "g_hwcap", "g_hwcap2", "prof_enabled"):
                continue
            if not re.search(rf"\.type\s+{sym}\s*,\s*%function", txt):
                missing_type_size.append(f"{src}:no-.type({sym})")
            if not re.search(rf"\.size\s+{sym}\s*,", txt):
                missing_type_size.append(f"{src}:no-.size({sym})")

    n_srcs = len(PROD_SRCS)
    record("hygiene: 0 .float/.double literals", len(bad_fp_lit) == 0,
           "clean" if not bad_fp_lit else ", ".join(bad_fp_lit))
    record("hygiene: 0 +fp16 in .arch directives", len(bad_arch) == 0,
           "clean" if not bad_arch else ", ".join(bad_arch))
    record(f"hygiene: .note.GNU-stack in all {n_srcs} .s files", len(missing_stack_note) == 0,
           f"{n_srcs}/{n_srcs} present" if not missing_stack_note else ", ".join(missing_stack_note))
    record("hygiene: .type/.size on every global fn", len(missing_type_size) == 0,
           "all present" if not missing_type_size else ", ".join(missing_type_size))

    # 5b. Dual-assembler check (GNU as + clang) on all production .s files
    as_bad, cl_bad = [], []
    for src in PROD_SRCS:
        base = os.path.basename(src)[:-2]
        r1 = subprocess.run(["aarch64-linux-gnu-as", "-I", "aarch64", "-o", f"/tmp/p2_as_{base}.o", src],
                            capture_output=True, text=True)
        if r1.returncode != 0:
            as_bad.append(f"{src}: {r1.stderr.strip()}")
        march = "armv8.2-a+dotprod+i8mm" if base == "matmul_i8mm" else "armv8.2-a+dotprod"
        r2 = subprocess.run(["clang", "--target=aarch64-linux-gnu", f"-march={march}",
                             "-I", "aarch64", "-c", "-o", f"/tmp/p2_cl_{base}.o", src],
                            capture_output=True, text=True)
        if r2.returncode != 0:
            cl_bad.append(f"{src}: {r2.stderr.strip()}")
    record(f"dual-assembler: GNU as ({n_srcs}/{n_srcs} .s)", len(as_bad) == 0,
           f"{n_srcs}/{n_srcs} clean" if not as_bad else "; ".join(as_bad))
    record(f"dual-assembler: clang ({n_srcs}/{n_srcs} .s)", len(cl_bad) == 0,
           f"{n_srcs}/{n_srcs} clean" if not cl_bad else "; ".join(cl_bad))

    # 5c. Bare-metal seam: 0 svc outside sys_linux.o & tp_hal_linux.o; 0 x18 in all .o
    svc_bad = []
    x18_bad = []
    for src in PROD_SRCS:
        base = os.path.basename(src)[:-2]
        obj = f"/tmp/p2_as_{base}.o"
        dis = subprocess.run(["aarch64-linux-gnu-objdump", "-d", obj], capture_output=True, text=True).stdout
        svc_cnt = len(re.findall(r"\bsvc\b", dis))
        if base not in ("sys_linux", "tp_hal_linux") and svc_cnt > 0:
            svc_bad.append(f"{base}.o({svc_cnt})")
        x18_cnt = len(re.findall(r"\b[xw]18\b", dis))
        if x18_cnt > 0:
            x18_bad.append(f"{base}.o({x18_cnt})")
    record("seam: 0 svc outside sys_linux & tp_hal_linux", len(svc_bad) == 0,
           "clean" if not svc_bad else ", ".join(svc_bad))
    record(f"ABI: 0 x18/w18 insns in all {n_srcs} prod .o", len(x18_bad) == 0,
           "clean" if not x18_bad else ", ".join(x18_bad))

    # 5d. ELF hardening check via readelf -lW / -SW
    rl = subprocess.run(["readelf", "-lW", asm_bin], capture_output=True, text=True).stdout
    rs = subprocess.run(["readelf", "-SW", asm_bin], capture_output=True, text=True).stdout
    has_rwe_stack = bool(re.search(r"GNU_STACK.*RWE", rl))
    has_rw_stack = bool(re.search(r"GNU_STACK.*\bRW\b", rl))
    has_dynsym = ".dynsym" in rs
    has_symtab = ".symtab" in rs
    elf_ok = has_rw_stack and (not has_rwe_stack) and (not has_dynsym) and (not has_symtab)
    record("ELF: GNU_STACK=RW, no .dynsym, stripped", elf_ok,
           f"rw_stack={has_rw_stack} rwe={has_rwe_stack} dynsym={has_dynsym} symtab={has_symtab}")

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n=== Phase 2 E2E/Fuzz/Hygiene Summary: {n_pass} PASS, {n_fail} FAIL ===")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()

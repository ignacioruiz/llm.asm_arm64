#!/usr/bin/env python3
"""
aarch64/tests/test_e2e_p1.py — Phase 1 End-to-End Regression Suite.

Tests aarch64/build/asm-llm against tiny synthetic .asmbin models:
  (a) BUG-03: v2 (FP16), v1 (FP32), and v1-with-FP16-flag match NumPy Qwen3 ref
  (b) BUG-04: Multi-turn --chat KV-cache close on BOTH max_tok-stop (-n 2)
              and EOS-stop (--force-eos, -n 4) matches single-turn --tokens
  (c) BUG-02: strace -c -f on -t 4 -n 8 futex syscall count check
  (d) BUG-11: qemu-aarch64 -strace on -t 2 -n 2 verifies clone() succeeds
  (e) BUG-16: Missing & bad .asmbin print human-readable error (no u64 wrap)
"""

import argparse
import math
import mmap
import os
import re
import struct
import subprocess
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_synth_asmbin import generate_synth_asmbin

FIB_MULT = 0x9E3779B97F4A7C15
HT_BITS = 19


def align64(n: int) -> int:
    return (n + 63) & ~63


class RefAsmBinModel:
    """Self-contained NumPy Qwen3 reference matching asm-llm's Q8_0 INT8xINT8 path."""

    def __init__(self, path: str):
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.buf = memoryview(self._mm)
        hdr = struct.unpack_from("<4sIIIIIIIIIffIIIIQQQQQQ", self.buf, 0)
        assert hdr[0] == b"ASML"
        (
            self.magic,
            self.version,
            self.dim,
            self.hidden_dim,
            self.n_layers,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.vocab_size,
            self.max_seq_len,
            self.rms_norm_eps,
            self.rope_theta,
            self.eos_1,
            self.eos_2,
            self.ht_mask,
            self.flags,
            self.off_tokenizer,
            self.off_embed,
            self.off_layers,
            self.layer_stride,
            self.off_final_norm,
            self.file_size,
        ) = hdr
        self.fp16_scales = bool(self.flags & 4) or (self.version >= 2)
        self.scale_bytes = 2 if self.fp16_scales else 4
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self._load_tokenizer()
        self._load_weights()

    def close(self):
        self.layers.clear()
        for attr in ("emb_q", "emb_s", "final_norm", "byte_to_tok", "tok_offsets", "ht"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.buf.release()
        self._mm.close()
        self._f.close()

    def _load_tokenizer(self):
        base = self.off_tokenizer
        off_b2t, off_offs, off_bytes, off_ht = struct.unpack_from("<QQQQ", self.buf, base)
        self.byte_to_tok = np.frombuffer(self.buf, dtype="<u4", count=256, offset=base + off_b2t)
        self.tok_offsets = np.frombuffer(
            self.buf, dtype="<u4", count=self.vocab_size + 1, offset=base + off_offs
        )
        ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
        self.ht = np.frombuffer(self.buf, dtype=ht_dtype, count=self.ht_mask + 1, offset=base + off_ht)

    def _view_q8_0(self, offset: int, rows: int, cols: int):
        nb = cols // 32
        row_stride = cols + nb * self.scale_bytes
        raw = np.frombuffer(self.buf, dtype=np.uint8, count=rows * row_stride, offset=offset).reshape(
            rows, row_stride
        )
        q = raw[:, :cols].view(np.int8)
        if self.fp16_scales:
            s = np.ascontiguousarray(raw[:, cols:]).view("<f2").reshape(rows, nb).astype(np.float32)
        else:
            s = np.ascontiguousarray(raw[:, cols:]).view("<f4").reshape(rows, nb)
        return q, s

    def _load_weights(self):
        self.emb_q, self.emb_s = self._view_q8_0(self.off_embed, self.vocab_size, self.dim)
        self.final_norm = np.frombuffer(self.buf, dtype="<f4", count=self.dim, offset=self.off_final_norm)
        self.layers = []
        for l in range(self.n_layers):
            pos = self.off_layers + l * self.layer_stride
            in_norm = np.frombuffer(self.buf, dtype="<f4", count=self.dim, offset=pos)
            pos += self.dim * 4
            q_norm = np.frombuffer(self.buf, dtype="<f4", count=self.head_dim, offset=pos)
            pos += self.head_dim * 4
            k_norm = np.frombuffer(self.buf, dtype="<f4", count=self.head_dim, offset=pos)
            pos += self.head_dim * 4
            post_norm = np.frombuffer(self.buf, dtype="<f4", count=self.dim, offset=pos)
            pos += self.dim * 4

            def next_mat(rows, cols):
                nonlocal pos
                pos = align64(pos)
                mat = self._view_q8_0(pos, rows, cols)
                pos += rows * (cols + (cols // 32) * self.scale_bytes)
                return mat

            self.layers.append(
                {
                    "in_norm": in_norm,
                    "q_norm": q_norm,
                    "k_norm": k_norm,
                    "post_norm": post_norm,
                    "q_proj": next_mat(self.q_dim, self.dim),
                    "k_proj": next_mat(self.kv_dim, self.dim),
                    "v_proj": next_mat(self.kv_dim, self.dim),
                    "o_proj": next_mat(self.dim, self.q_dim),
                    "gate_proj": next_mat(self.hidden_dim, self.dim),
                    "up_proj": next_mat(self.hidden_dim, self.dim),
                    "down_proj": next_mat(self.dim, self.hidden_dim),
                }
            )

    def _ht_lookup(self, left_id: int, right_id: int):
        key = (left_id << 32) | right_id
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        while True:
            r = int(self.ht["rank"][slot])
            if r == 0xFFFFFFFF:
                return None
            if int(self.ht["key"][slot]) == key:
                return int(self.ht["merged_id"][slot]), r
            slot = (slot + 1) & self.ht_mask

    def encode_bpe(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        if not raw:
            return []
        toks = [int(self.byte_to_tok[b]) for b in raw]
        while len(toks) > 1:
            best_rank, best_i, best_c = 0xFFFFFFFF, -1, -1
            for i in range(len(toks) - 1):
                res = self._ht_lookup(toks[i], toks[i + 1])
                if res is not None and res[1] < best_rank:
                    best_c, best_rank = res
                    best_i = i
            if best_i < 0:
                break
            toks[best_i] = best_c
            del toks[best_i + 1]
        return toks

    def format_chat_prompt(self, user_prompt: str, think: bool = False) -> list[int]:
        ids = [151644, 872, 198] + self.encode_bpe(user_prompt) + [151645, 198, 151644, 77091, 198]
        if not think:
            ids += [151667, 271, 151668, 271]
        return ids

    @staticmethod
    def matvec_q8_q8(wq: np.ndarray, ws: np.ndarray, x: np.ndarray) -> np.ndarray:
        M, K = wq.shape
        nb = K // 32
        xb = x.reshape(nb, 32).astype(np.float32)
        amax = np.max(np.abs(xb), axis=1)
        xs = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
        inv = np.where(amax > 0.0, np.float32(127.0) / amax, np.float32(0.0)).astype(np.float32)
        xq = np.clip(np.rint(xb * inv[:, None]), -127, 127).astype(np.int32)
        wb = wq.reshape(M, nb, 32).astype(np.int32)
        dots = np.einsum("mnb,nb->mn", wb, xq, optimize=True).astype(np.float32)
        return np.sum(dots * (ws * xs[None, :]), axis=1, dtype=np.float32)

    @staticmethod
    def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
        ss = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
        inv = np.float32(1.0) / np.sqrt(ss + np.float32(eps))
        return (x * inv * w).astype(np.float32)

    @staticmethod
    def silu_mul(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        ax = np.abs(gate)
        e = np.exp(-ax).astype(np.float32)
        num = np.where(gate < 0, e, np.float32(1.0))
        silu = (gate * num) / (np.float32(1.0) + e)
        return (silu * up).astype(np.float32)

    def forward_prefill_logits(self, prompt_ids: list[int]) -> np.ndarray:
        k_cache = np.zeros((self.n_layers, len(prompt_ids) + 4, self.n_kv_heads, self.head_dim), dtype=np.float32)
        v_cache = np.zeros((self.n_layers, len(prompt_ids) + 4, self.n_kv_heads, self.head_dim), dtype=np.float32)
        half = self.head_dim // 2
        freqs = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float64) / self.head_dim))
        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        gqa_group = self.n_heads // self.n_kv_heads

        logits = None
        for pos, tid in enumerate(prompt_ids):
            x = (
                self.emb_q[tid].reshape(-1, 32).astype(np.float32) * self.emb_s[tid][:, None]
            ).reshape(-1)
            angles = pos * freqs
            cos_v = np.cos(angles).astype(np.float32)[None, :]
            sin_v = np.sin(angles).astype(np.float32)[None, :]

            for l in range(self.n_layers):
                L = self.layers[l]
                h = self.rmsnorm(x, L["in_norm"], self.rms_norm_eps)
                q = self.matvec_q8_q8(*L["q_proj"], h).reshape(self.n_heads, self.head_dim)
                k = self.matvec_q8_q8(*L["k_proj"], h).reshape(self.n_kv_heads, self.head_dim)
                v = self.matvec_q8_q8(*L["v_proj"], h).reshape(self.n_kv_heads, self.head_dim)

                q = self.rmsnorm(q, L["q_norm"], self.rms_norm_eps)
                k = self.rmsnorm(k, L["k_norm"], self.rms_norm_eps)

                q1, q2 = q[:, :half], q[:, half:]
                q = np.concatenate([q1 * cos_v - q2 * sin_v, q2 * cos_v + q1 * sin_v], axis=-1)
                k1, k2 = k[:, :half], k[:, half:]
                k = np.concatenate([k1 * cos_v - k2 * sin_v, k2 * cos_v + k1 * sin_v], axis=-1)

                k_cache[l, pos] = k
                v_cache[l, pos] = v

                att_out = np.zeros((self.n_heads, self.head_dim), dtype=np.float32)
                for head in range(self.n_heads):
                    kv_h = head // gqa_group
                    scores = (k_cache[l, : pos + 1, kv_h] @ q[head]) * scale
                    scores = scores - np.max(scores)
                    probs = np.exp(scores).astype(np.float32)
                    probs = probs / np.sum(probs, dtype=np.float32)
                    att_out[head] = probs @ v_cache[l, : pos + 1, kv_h]

                x = x + self.matvec_q8_q8(*L["o_proj"], att_out.reshape(-1))
                h2 = self.rmsnorm(x, L["post_norm"], self.rms_norm_eps)
                gate = self.matvec_q8_q8(*L["gate_proj"], h2)
                up = self.matvec_q8_q8(*L["up_proj"], h2)
                act = self.silu_mul(gate, up)
                x = x + self.matvec_q8_q8(*L["down_proj"], act)

            if pos == len(prompt_ids) - 1:
                x = self.rmsnorm(x, self.final_norm, self.rms_norm_eps)
                logits = self.matvec_q8_q8(self.emb_q, self.emb_s, x)
        return logits


def parse_tokens_stderr(stderr_text: str):
    prompts = []
    gens = []
    for line in stderr_text.splitlines():
        if "PROMPT_TOKENS:" in line:
            raw = line.split("PROMPT_TOKENS:", 1)[1].strip()
            prompts.append([int(x) for x in raw.split(",") if x])
        if "GEN_TOKENS:" in line:
            raw = line.split("GEN_TOKENS:", 1)[1].strip()
            gens.append([int(x) for x in raw.split(",") if x])
    return prompts, gens


def logit_metrics(a: np.ndarray, b: np.ndarray):
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return float("inf"), float("nan")
    diff = np.abs(a - b)
    max_abs = float(np.max(diff))
    na = float(np.linalg.norm(a.astype(np.float64)))
    nb = float(np.linalg.norm(b.astype(np.float64)))
    cos = float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb)) if (na > 0 and nb > 0) else 0.0
    return max_abs, cos


def main():
    ap = argparse.ArgumentParser(description="Phase 1 E2E regression tests for asm-llm")
    ap.add_argument("--bin", default="aarch64/build/asm-llm", help="Path to asm-llm binary")
    args = ap.parse_args()
    asm_bin = args.bin

    results = []

    def record(name: str, ok: bool, detail: str):
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name:<44s} {detail}")
        results.append((name, ok, detail))

    # Generate synthetic models in /tmp.
    # Use max_seq_len=128 for multi-turn --chat models because main.s:646 checks
    # (g_chat_pos + n_prompt + 64 >= CTX_MAX_SEQ) before resetting the KV cache.
    m_v2 = "/tmp/p1_synth_v2.asmbin"
    m_v1 = "/tmp/p1_synth_v1.asmbin"
    m_v1_fp16 = "/tmp/p1_synth_v1_fp16.asmbin"
    m_v2_eos = "/tmp/p1_synth_v2_eos.asmbin"
    generate_synth_asmbin(m_v2, variant="v2", seed=12345, force_eos=False, max_seq_len=128)
    generate_synth_asmbin(m_v1, variant="v1", seed=12345, force_eos=False, max_seq_len=64)
    generate_synth_asmbin(m_v1_fp16, variant="v1_fp16", seed=12345, force_eos=False, max_seq_len=64)
    generate_synth_asmbin(m_v2_eos, variant="v2", seed=54321, force_eos=True, max_seq_len=128)

    # ==================== (a) BUG-03: v2, v1 (FP32), v1_fp16 ====================
    for label, mpath in [
        ("BUG-03 forward parity (v2 FP16)", m_v2),
        ("BUG-03 forward parity (v1 FP32)", m_v1),
        ("BUG-03 forward parity (v1+FP16 flag)", m_v1_fp16),
    ]:
        ref_model = RefAsmBinModel(mpath)
        prompt_ids = ref_model.format_chat_prompt("hi ok", think=False)
        ref_logits = ref_model.forward_prefill_logits(prompt_ids)
        ref_model.close()

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
            dump_path = tf.name
        try:
            proc = subprocess.run(
                [asm_bin, "-m", mpath, "-p", "hi ok", "-n", "2", "-t", "1",
                 "--dump-logits", dump_path, "--print-tokens"],
                capture_output=True, text=True, timeout=30,
            )
            if proc.returncode != 0:
                record(label, False, f"rc={proc.returncode} stderr={proc.stderr.strip()!r}")
            else:
                asm_logits = np.fromfile(dump_path, dtype="<f4")
                prompts, _ = parse_tokens_stderr(proc.stderr)
                max_abs, cos = logit_metrics(asm_logits, ref_logits)
                top1_asm = int(np.argmax(asm_logits))
                top1_ref = int(np.argmax(ref_logits))
                tok_ok = (len(prompts) == 1 and prompts[0] == prompt_ids)
                ok = tok_ok and (max_abs < 5e-3) and (cos > 0.99999) and (top1_asm == top1_ref)
                record(
                    label, ok,
                    f"max_abs={max_abs:.6g} cos={cos:.7f} top1={top1_asm}/{top1_ref} ptoks={tok_ok}",
                )
        finally:
            if os.path.exists(dump_path):
                os.unlink(dump_path)

    # ==================== (b) BUG-04: Multi-turn --chat KV close ====================
    for mode_name, mpath, n_toks, expect_eos_stop in [
        ("BUG-04 --chat multi-turn (max_tok-stop)", m_v2, 2, False),
        ("BUG-04 --chat multi-turn (EOS-stop)", m_v2_eos, 4, True),
    ]:
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf1, \
             tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf2:
            chat_dump = tf1.name
            ref_dump = tf2.name
        try:
            p_chat = subprocess.run(
                [asm_bin, "-m", mpath, "--chat", "-n", str(n_toks), "-t", "1",
                 "--print-tokens", "--dump-logits", chat_dump],
                input="hi\nok\n/quit\n", capture_output=True, text=True, timeout=30,
            )
            if p_chat.returncode != 0:
                record(mode_name, False, f"chat rc={p_chat.returncode} err={p_chat.stderr.strip()!r}")
                continue

            if "[chat] context full" in p_chat.stderr:
                record(mode_name, False, "unexpected KV-cache reset in --chat!")
                continue

            prompts, gens = parse_tokens_stderr(p_chat.stderr)
            if len(prompts) != 2 or len(gens) != 2:
                record(mode_name, False, f"expected 2 turns, got prompts={len(prompts)} gens={len(gens)}")
                continue

            p1, p2 = prompts[0], prompts[1]
            g1, g2 = gens[0], gens[1]

            if expect_eos_stop:
                stop_ok = (len(g1) < n_toks and len(g1) >= 1)
            else:
                stop_ok = (len(g1) == n_toks)

            # Single-turn equivalent: p1 + g1 + [<|im_end|>, \n] + p2
            concat = p1 + g1 + [151645, 198] + p2
            csv_toks = ",".join(str(t) for t in concat)

            p_ref = subprocess.run(
                [asm_bin, "-m", mpath, "--tokens", csv_toks, "-n", str(n_toks), "-t", "1",
                 "--print-tokens", "--dump-logits", ref_dump],
                capture_output=True, text=True, timeout=30,
            )
            if p_ref.returncode != 0:
                record(mode_name, False, f"ref rc={p_ref.returncode}")
                continue

            _, ref_gens = parse_tokens_stderr(p_ref.stderr)
            ref_g2 = ref_gens[0] if ref_gens else []
            chat_logits = np.fromfile(chat_dump, dtype="<f4")
            ref_logits = np.fromfile(ref_dump, dtype="<f4")
            max_abs, cos = logit_metrics(chat_logits, ref_logits)

            ok = stop_ok and (max_abs <= 1e-5) and (g2 == ref_g2)
            record(
                mode_name, ok,
                f"g1={g1} g2={g2} ref_g2={ref_g2} max_abs={max_abs:.6g} cos={cos:.7f} stop_ok={stop_ok}",
            )
        finally:
            for p in (chat_dump, ref_dump):
                if os.path.exists(p):
                    os.unlink(p)

    # ==================== (c) BUG-02: strace futex storm check ====================
    try:
        p_st = subprocess.run(
            ["strace", "-c", "-f", asm_bin, "-m", m_v2, "-p", "hi", "-t", "4", "-n", "8"],
            capture_output=True, text=True, timeout=30,
        )
        futex_calls = 0
        strace_err = None
        if "Operation not permitted" in p_st.stderr or "ptrace" in p_st.stderr.lower():
            strace_err = p_st.stderr.strip().splitlines()[0]
        else:
            for line in p_st.stderr.splitlines():
                m = re.match(r"^\s*[\d.]+\s+[\d.]+\s+\d+\s+(\d+)\s+(?:\d+\s+)?futex\s*$", line)
                if m:
                    futex_calls = int(m.group(1))
                    break
        if strace_err:
            record("BUG-02 strace -c -f futex count (-t 4 -n 8)", False, f"strace error: {strace_err}")
        else:
            ok = (p_st.returncode == 0) and (futex_calls <= 50)
            record(
                "BUG-02 strace -c -f futex count (-t 4 -n 8)", ok,
                f"futex_calls={futex_calls} (threshold<=50, rc={p_st.returncode})",
            )
    except Exception as e:
        record("BUG-02 strace -c -f futex count (-t 4 -n 8)", False, f"exception: {e}")

    # ==================== (d) BUG-11: qemu-aarch64 clone check ====================
    try:
        p_nat = subprocess.run(
            [asm_bin, "-m", m_v2, "-p", "hi", "-t", "1", "-n", "2", "--print-tokens"],
            capture_output=True, text=True, timeout=30,
        )
        _, nat_gens = parse_tokens_stderr(p_nat.stderr)

        p_q_strace = subprocess.run(
            ["qemu-aarch64", "-strace", asm_bin, "-m", m_v2, "-p", "hi", "-t", "2", "-n", "2"],
            capture_output=True, text=True, timeout=30,
        )
        clone_lines = [ln.strip() for ln in p_q_strace.stderr.splitlines() if "clone(" in ln]
        clone_ok = False
        clone_info = "no clone() syscall seen"
        if clone_lines:
            clone_info = clone_lines[0]
            m = re.search(r"\)\s*=\s*(-?\d+)", clone_lines[0])
            if m and int(m.group(1)) > 0:
                clone_ok = True

        p_q = subprocess.run(
            ["qemu-aarch64", asm_bin, "-m", m_v2, "-p", "hi", "-t", "2", "-n", "2", "--print-tokens"],
            capture_output=True, text=True, timeout=30,
        )
        _, q_gens = parse_tokens_stderr(p_q.stderr)
        gens_ok = (len(q_gens) == 1 and q_gens == nat_gens)
        ok = (p_q_strace.returncode == 0) and (p_q.returncode == 0) and clone_ok and gens_ok
        record(
            "BUG-11 qemu-aarch64 -t 2 clone() succeeds", ok,
            f"rc={p_q.returncode} gens_match={gens_ok} clone=\"{clone_info}\"",
        )
    except Exception as e:
        record("BUG-11 qemu-aarch64 -t 2 clone() succeeds", False, f"exception: {e}")

    # ==================== (e) BUG-16: missing/bad model error text ====================
    bad_path = "/tmp/p1_bad_model.asmbin"
    with open(bad_path, "wb") as bf:
        bf.write(b"BAD!" + b"\x00" * 252)

    for tag, mpath in [
        ("BUG-16 missing model human-readable error", "/nonexistent_model_p1_12345.asmbin"),
        ("BUG-16 bad header human-readable error", bad_path),
    ]:
        p_err = subprocess.run(
            [asm_bin, "-m", mpath], capture_output=True, text=True, timeout=15,
        )
        err_txt = p_err.stderr.strip()
        has_u64_wrap = bool(re.search(r"1844674407370955\d+", err_txt))
        ok = (p_err.returncode != 0) and (len(err_txt) > 0) and (not has_u64_wrap)
        record(tag, ok, f"rc={p_err.returncode} stderr={err_txt!r}")

    if os.path.exists(bad_path):
        os.unlink(bad_path)

    n_pass = sum(1 for _, ok, _ in results if ok)
    n_fail = sum(1 for _, ok, _ in results if not ok)
    print(f"\n=== E2E P1 Summary: {n_pass} PASS, {n_fail} FAIL ===")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()

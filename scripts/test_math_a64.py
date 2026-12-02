#!/usr/bin/env python3
"""Unit-test AArch64 NEON math kernels (Stage 1c) against NumPy.

Mirrors scripts/test_math.py: identical input payload construction (same seed
-> same vectors), same reference formulas, same tolerances. Matmul sections
arrive in Stage 1d; this driver consumes the full input payload (so the binary
can read it all) but checks only the math sections.
"""

import math
import subprocess
import sys
import numpy as np


def main():
    bin_path = sys.argv[1] if len(sys.argv) > 1 else "aarch64/build/test_math"
    rng = np.random.default_rng(12345)

    in_exp = np.concatenate([
        np.array([-120.0, -88.0, -87.0, -50.0, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 80.0], dtype=np.float32),
        rng.uniform(-20.0, 15.0, size=48).astype(np.float32),
    ])

    in_sc = np.concatenate([
        np.array([-4096.0, -1000.0, -math.pi, -math.pi/2, -1.0, -0.1, 0.0, 0.1, 1.0, math.pi/2, math.pi, 10.0, 100.0, 1000.0, 4096.0, 12345.67], dtype=np.float32),
        rng.uniform(-500.0, 500.0, size=48).astype(np.float32),
    ])

    in_rms_x = rng.normal(0.0, 2.0, size=128).astype(np.float32)
    in_rms_w = rng.normal(1.0, 0.3, size=128).astype(np.float32)

    in_gate = np.concatenate([
        np.array([-150.0, -90.0, -20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0, 90.0, 150.0, -0.001, 0.001, -50.0, 50.0, -100.0], dtype=np.float32),
        rng.normal(0.0, 5.0, size=48).astype(np.float32),
    ])
    in_up = rng.normal(0.0, 2.0, size=64).astype(np.float32)

    # Matmul weight payloads (Stage 1d) — generated identically so the binary's
    # input format never changes; consumed but ignored here.
    in_mm_x = rng.normal(0.0, 1.5, size=64).astype(np.float32)
    w_f32 = rng.normal(0.0, 0.5, size=(8, 64)).astype(np.float32)
    wb = w_f32.reshape(8, 2, 32)
    ws = (np.max(np.abs(wb), axis=2) / np.float32(127.0)).astype(np.float32)
    wq = np.clip(np.rint(wb / ws[:, :, None]), -127, 127).astype(np.int8)
    in_mm_w = np.concatenate([wq.reshape(8, 64).view(np.uint8), ws.astype("<f4").view(np.uint8).reshape(8, 8)], axis=1).tobytes()
    ws16 = ws.astype(np.float16)
    ws16_f32 = ws16.astype(np.float32)
    wq16 = np.clip(np.rint(wb / ws16_f32[:, :, None]), -127, 127).astype(np.int8)
    in_mm_w16 = np.concatenate([wq16.reshape(8, 64).view(np.uint8), ws16.astype("<f2").view(np.uint8).reshape(8, 4)], axis=1).tobytes()

    # Softmax gate inputs (Stage 1f): lengths 13 (4-wide path + scalar tail),
    # 4 (pure 4-wide), 1 (single element). Score magnitudes match real use.
    in_sm13 = np.array([2.0, 11.5, -3.0, 7.25, 0.5, 12.0, -1.0, 5.0, 11.75, -0.5, 11.0, 4.0, 12.25], dtype=np.float32)
    in_sm4 = np.array([3.0, -2.5, 9.0, 1.5], dtype=np.float32)
    in_sm1 = np.array([11.1145], dtype=np.float32)

    payload = (
        in_exp.tobytes()
        + in_sc.tobytes()
        + in_rms_x.tobytes()
        + in_rms_w.tobytes()
        + in_gate.tobytes()
        + in_up.tobytes()
        + in_mm_x.tobytes()
        + in_mm_w
        + in_mm_w16
        + in_sm13.astype("<f4").tobytes()
        + in_sm4.astype("<f4").tobytes()
        + in_sm1.astype("<f4").tobytes()
    )

    proc = subprocess.run([bin_path], input=payload, capture_output=True, check=True)
    raw = proc.stdout

    off = 0
    def take(dtype, count):
        nonlocal off
        dt = np.dtype(dtype)
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=off)
        off += count * dt.itemsize
        return arr

    out_exp = take("<f4", 64)
    out_sin = take("<f4", 64)
    out_cos = take("<f4", 64)
    out_rope = take("<f8", 64)
    out_rms = take("<f4", 128)
    out_silu = take("<f4", 64)
    out_mm8_v1 = take("<f4", 8)
    out_mm8_v2 = take("<f4", 8)
    out_mm32_v1 = take("<f4", 8)
    out_mm32_v2 = take("<f4", 8)
    out_sm13 = take("<f4", 13)
    out_sm4 = take("<f4", 4)
    out_sm1 = take("<f4", 1)
    assert off == len(raw), f"Extra output bytes: {len(raw) - off}"

    # References (identical formulas to test_math.py)
    ref_exp = np.array([0.0 if x < -87.33654 else math.exp(float(x)) for x in in_exp], dtype=np.float64)
    rel_exp = np.max(np.abs(out_exp.astype(np.float64) - ref_exp) / np.maximum(ref_exp, 1e-30))

    ref_sin = np.array([math.sin(float(x)) for x in in_sc], dtype=np.float64)
    ref_cos = np.array([math.cos(float(x)) for x in in_sc], dtype=np.float64)
    err_sin = np.max(np.abs(out_sin.astype(np.float64) - ref_sin))
    err_cos = np.max(np.abs(out_cos.astype(np.float64) - ref_cos))

    ref_rope = 1.0 / (1000000.0 ** (np.arange(0, 128, 2, dtype=np.float64) / 128.0))
    err_rope = np.max(np.abs(out_rope - ref_rope))

    ss = np.mean(in_rms_x.astype(np.float64) ** 2)
    ref_rms = (in_rms_x.astype(np.float64) / math.sqrt(ss + 1e-6)) * in_rms_w.astype(np.float64)
    err_rms = np.max(np.abs(out_rms.astype(np.float64) - ref_rms))

    ref_silu = np.array([
        (float(g) / (1.0 + math.exp(-float(g))) if g >= 0 else float(g) * math.exp(float(g)) / (1.0 + math.exp(float(g)))) * float(u)
        for g, u in zip(in_gate, in_up)
    ], dtype=np.float64)
    rel_silu = np.max(np.abs(out_silu.astype(np.float64) - ref_silu) / np.maximum(np.abs(ref_silu), 1.0))

    # Matmul references (identical formulas to test_math.py)
    xb = in_mm_x.reshape(2, 32).astype(np.float32)
    ref_mm_f32 = np.sum(np.einsum("mnb,nb->mn", wq.astype(np.float32), xb) * ws, axis=1).astype(np.float32)
    ref_mm16_f32 = np.sum(np.einsum("mnb,nb->mn", wq16.astype(np.float32), xb) * ws16_f32, axis=1).astype(np.float32)

    # Exact Q8_0 x Q8_0 reference for the SDOT (FAST_Q8=1) path
    x_amax = np.max(np.abs(xb), axis=1)
    xs_x = (x_amax * np.float32(1.0 / 127.0)).astype(np.float32)
    x_inv = np.where(x_amax > 0.0, np.float32(127.0) / x_amax, np.float32(0.0)).astype(np.float32)
    xq = np.clip(np.rint(xb * x_inv[:, None]), -127, 127).astype(np.int8)
    ref_mm_q8 = np.sum(np.einsum("mnb,nb->mn", wq.astype(np.int32), xq.astype(np.int32)).astype(np.float32) * (ws * xs_x[None, :]), axis=1).astype(np.float32)
    ref_mm16_q8 = np.sum(np.einsum("mnb,nb->mn", wq16.astype(np.int32), xq.astype(np.int32)).astype(np.float32) * (ws16_f32 * xs_x[None, :]), axis=1).astype(np.float32)

    err_mm8_v1 = float(np.max(np.abs(out_mm8_v1 - ref_mm_q8)))
    err_mm8_v2 = float(np.max(np.abs(out_mm8_v2 - ref_mm16_q8)))
    err_mm32_v1 = float(np.max(np.abs(out_mm32_v1 - ref_mm_f32)))
    err_mm32_v2 = float(np.max(np.abs(out_mm32_v2 - ref_mm16_f32)))
    err_mm8_f32ref = float(np.max(np.abs(out_mm8_v1 - ref_mm_f32)))

    print("=== AArch64 NEON math kernel gate (Stage 1c/1d) ===")
    print(f"fast_expf4        max_rel_err = {rel_exp:.3e}  (target < 1e-6)")
    print(f"fast_sincosf sin max_abs_err = {err_sin:.3e}  (target < 1e-6)")
    print(f"fast_sincosf cos max_abs_err = {err_cos:.3e}  (target < 1e-6)")
    print(f"init_rope_freqs  max_abs_err = {err_rope:.3e}  (target < 1e-12)")
    print(f"rmsnorm          max_abs_err = {err_rms:.3e}  (target < 1e-6)")
    print(f"silu_mul         max_rel_err = {rel_silu:.3e}  (target < 1e-6)")
    print(f"matmul_q8_0 v1 (SDOT) max_abs_err = {err_mm8_v1:.3e}  (target < 1e-5, vs FP32 ref={err_mm8_f32ref:.3e})")
    print(f"matmul_q8_0 v2 (SDOT) max_abs_err = {err_mm8_v2:.3e}  (target < 1e-5)")
    print(f"matmul_f32   v1        max_abs_err = {err_mm32_v1:.3e}  (target < 1e-5)")
    print(f"matmul_f32   v2        max_abs_err = {err_mm32_v2:.3e}  (target < 1e-5)")

    assert rel_exp < 1e-6, f"expf error too high: {rel_exp}"
    assert err_sin < 1e-6, f"sinf error too high: {err_sin}"
    assert err_cos < 1e-6, f"cosf error too high: {err_cos}"
    assert err_rope < 1e-12, f"rope freq error too high: {err_rope}"
    assert err_rms < 1e-6, f"rmsnorm error too high: {err_rms}"
    assert rel_silu < 1e-6, f"silu error too high: {rel_silu}"
    assert err_mm8_v1 < 1e-5, f"matmul q8 v1 error too high: {err_mm8_v1}"
    assert err_mm8_v2 < 1e-5, f"matmul q8 v2 error too high: {err_mm8_v2}"
    assert err_mm32_v1 < 1e-5, f"matmul f32 v1 error too high: {err_mm32_v1}"
    assert err_mm32_v2 < 1e-5, f"matmul f32 v2 error too high: {err_mm32_v2}"
    # Softmax reference: f32 pipeline mirroring the kernel's structure
    def ref_softmax(v):
        v = v.astype(np.float32)
        e = np.exp((v - np.max(v)).astype(np.float32)).astype(np.float32)
        return (e / np.sum(e, dtype=np.float32)).astype(np.float32)

    err_sm13 = float(np.max(np.abs(out_sm13 - ref_softmax(in_sm13))))
    err_sm4 = float(np.max(np.abs(out_sm4 - ref_softmax(in_sm4))))
    err_sm1 = float(np.max(np.abs(out_sm1 - ref_softmax(in_sm1))))
    sum13 = float(np.sum(out_sm13, dtype=np.float32))
    sum4 = float(np.sum(out_sm4, dtype=np.float32))
    sum1 = float(np.sum(out_sm1, dtype=np.float32))
    print(f"softmax n=13     max_abs_err = {err_sm13:.3e}  sum={sum13:.7f}  (target < 1e-6, sum 1.0)")
    print(f"softmax n=4      max_abs_err = {err_sm4:.3e}  sum={sum4:.7f}  (target < 1e-6, sum 1.0)")
    print(f"softmax n=1      max_abs_err = {err_sm1:.3e}  sum={sum1:.7f}  (target < 1e-6, sum 1.0)")
    assert err_sm13 < 1e-6, f"softmax n=13 error too high: {err_sm13}"
    assert err_sm4 < 1e-6, f"softmax n=4 error too high: {err_sm4}"
    assert err_sm1 < 1e-6, f"softmax n=1 error too high: {err_sm1}"
    assert abs(sum13 - 1.0) < 1e-6, f"softmax n=13 sum != 1: {sum13}"
    assert abs(sum4 - 1.0) < 1e-6, f"softmax n=4 sum != 1: {sum4}"
    assert abs(sum1 - 1.0) < 1e-6, f"softmax n=1 sum != 1: {sum1}"
    print("ALL STAGE 1C/1D GATES PASSED")


if __name__ == "__main__":
    main()

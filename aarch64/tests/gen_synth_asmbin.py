#!/usr/bin/env python3
"""
aarch64/tests/gen_synth_asmbin.py — Generate tiny valid synthetic .asmbin models
for Phase 1 automated verification & regression testing.

Geometry:
  dim=64, hidden_dim=128, n_layers=2, n_heads=4, n_kv_heads=2, head_dim=32,
  vocab_size=151700, max_seq_len=64, HT_SIZE=524288.

Every layer projection byte size is verified to be an exact multiple of 64 B so
fused Q+K+V and fused gate+up have zero inter-matrix padding (matching export_weights.py).

Variants:
  - v2      : version=2, flags=TIED|QK_NORM|FP16 (7), FP16 scales
  - v1      : version=1, flags=TIED|QK_NORM (3), FP32 scales
  - v1_fp16 : version=1, flags=TIED|QK_NORM|FP16 (7), FP16 scales

Optional --force-eos:
  Constructs weights so a chat prompt ending in token 271/198 emits token 65 ('A')
  and then token 151645 (<|im_end|>, EOS) while keeping rich random attention weights
  on dims[24:64] so multi-turn KV cache state strongly affects turn-2 logits.
"""

import argparse
import os
import struct
import numpy as np

MAGIC = b"ASML"
VERSION_V1 = 1
VERSION_V2 = 2
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
HEADER_SIZE = 128
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15

DIM = 64
HIDDEN_DIM = 128
N_LAYERS = 2
N_HEADS = 4
N_KV_HEADS = 2
HEAD_DIM = 32
VOCAB_SIZE = 151700
MAX_SEQ_LEN = 64
RMS_EPS = 1e-6
ROPE_THETA = 1000000.0
EOS_1 = 151645
EOS_2 = 151643


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


def quantize_matrix_q8_0_row_split(w: np.ndarray, scale_dtype: str) -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 bytes."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
        scale_bytes_per_block = 2
    elif scale_dtype == "fp32":
        inv_scale = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
        scale_bytes_per_block = 4
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")
    q_flat = q.reshape(M, K)
    row_packed = np.concatenate([q_flat.view(np.uint8), s_bytes], axis=1)
    assert row_packed.shape == (M, K + nb * scale_bytes_per_block)
    return row_packed.tobytes()


def build_synth_tokenizer_blob(vocab_size: int) -> bytes:
    # byte_to_tok[b] = b (single-byte tokens live at IDs 0..255)
    byte_to_tok = np.arange(256, dtype="<u4")

    # Token byte strings (mostly 1-byte ASCII so tok_write_stdout is clean & fast)
    special = {
        10: b"\n",
        198: b"\n",
        271: b"\n\n",
        300: b"hi",
        301: b"ok",
        872: b"user",
        77091: b"assistant",
        151643: b"<|endoftext|>",
        151644: b"<|im_start|>",
        151645: b"<|im_end|>",
        151667: b"<think>",
        151668: b"</think>",
    }
    chunks = []
    tok_offsets = np.empty(vocab_size + 1, dtype="<u4")
    cur = 0
    ascii_letters = [bytes([ord("a") + i]) for i in range(26)]
    for tid in range(vocab_size):
        tok_offsets[tid] = cur
        if tid in special:
            b = special[tid]
        elif 32 <= tid <= 126:
            b = bytes([tid])
        else:
            b = ascii_letters[tid % 26]
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # Fibonacci-hashed open-addressing merge table (524,288 slots)
    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.zeros(HT_SIZE, dtype=ht_dtype)
    ht_arr["rank"] = 0xFFFFFFFF

    merges = [
        (ord("h"), ord("i"), 300, 0),
        (ord("o"), ord("k"), 301, 1),
    ]
    for ia, ib, ic, rank in merges:
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        while ht_arr["rank"][slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
        ht_arr["key"][slot] = key
        ht_arr["merged_id"][slot] = ic
        ht_arr["rank"][slot] = rank

    ht_bytes = ht_arr.tobytes()

    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


def generate_synth_asmbin(
    out_path: str,
    variant: str = "v2",
    seed: int = 12345,
    force_eos: bool = False,
    max_seq_len: int = MAX_SEQ_LEN,
) -> str:
    if variant == "v2":
        version = VERSION_V2
        scale_dtype = "fp16"
        flags = FLAG_TIED_EMB | FLAG_QK_NORM | FLAG_FP16_SCALES
    elif variant == "v1":
        version = VERSION_V1
        scale_dtype = "fp32"
        flags = FLAG_TIED_EMB | FLAG_QK_NORM
    elif variant == "v1_fp16":
        version = VERSION_V1
        scale_dtype = "fp16"
        flags = FLAG_TIED_EMB | FLAG_QK_NORM | FLAG_FP16_SCALES
    else:
        raise ValueError(f"Unknown variant: {variant}")

    rng = np.random.default_rng(seed)
    q_dim = N_HEADS * HEAD_DIM
    kv_dim = N_KV_HEADS * HEAD_DIM
    scale_bytes = 2 if scale_dtype == "fp16" else 4

    # Verify all projection matrix sizes are multiples of 64 bytes (zero inter-matrix padding)
    proj_shapes = [
        ("q_proj", (q_dim, DIM)),
        ("k_proj", (kv_dim, DIM)),
        ("v_proj", (kv_dim, DIM)),
        ("o_proj", (DIM, q_dim)),
        ("gate_proj", (HIDDEN_DIM, DIM)),
        ("up_proj", (HIDDEN_DIM, DIM)),
        ("down_proj", (DIM, HIDDEN_DIM)),
    ]
    for name, (M, K) in proj_shapes:
        row_stride = K + (K // 32) * scale_bytes
        total_bytes = M * row_stride
        assert total_bytes % 64 == 0, (
            f"{name} ({M}x{K}, {scale_dtype}): size {total_bytes} B is not a multiple of 64 B!"
        )

    tok_blob = build_synth_tokenizer_blob(VOCAB_SIZE)

    # Embeddings
    emb = rng.normal(0.0, 0.25, size=(VOCAB_SIZE, DIM)).astype(np.float32)
    if force_eos:
        # Keep dims[0:24] quiet for general vocab, strong rich random signal on dims[24:64]
        emb[:, 0:24] *= 0.08
        emb[271, 0:8] = 1.5
        emb[198, 0:8] = 1.5
        emb[65, 8:16] = 1.5
        emb[151645, 16:24] = 2.0

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as out:
        out.write(b"\x00" * HEADER_SIZE)

        off_tokenizer = pad64(out)
        out.write(tok_blob)

        off_embed = pad64(out)
        out.write(quantize_matrix_q8_0_row_split(emb, scale_dtype=scale_dtype))
        del emb

        off_layers = pad64(out)
        layer_stride = 0
        for l in range(N_LAYERS):
            layer_start = pad64(out)

            in_norm = (1.0 + rng.normal(0.0, 0.05, size=(DIM,))).astype(np.float32)
            q_norm = (1.0 + rng.normal(0.0, 0.05, size=(HEAD_DIM,))).astype(np.float32)
            k_norm = (1.0 + rng.normal(0.0, 0.05, size=(HEAD_DIM,))).astype(np.float32)
            post_norm = (1.0 + rng.normal(0.0, 0.05, size=(DIM,))).astype(np.float32)

            out.write(in_norm.astype("<f4").tobytes())
            out.write(q_norm.astype("<f4").tobytes())
            out.write(k_norm.astype("<f4").tobytes())
            out.write(post_norm.astype("<f4").tobytes())

            mats = {}
            for name, shape in proj_shapes:
                std = 0.20 if not force_eos else 0.12
                mats[name] = rng.normal(0.0, std, size=shape).astype(np.float32)

            if force_eos:
                # Keep attention strong on dims[24:64] so KV cache changes turn-2 logits significantly
                mats["o_proj"][0:24, :] *= 0.15
                mats["o_proj"][24:64, :] *= 2.0
                if l == 1:
                    # Map subspace A (0:8) -> B (8:16), and B (8:16) -> C (16:24)
                    mats["gate_proj"][0:16, :] *= 0.1
                    mats["up_proj"][0:16, :] *= 0.1
                    mats["down_proj"][0:24, :] *= 0.1
                    for i in range(8):
                        mats["gate_proj"][i, i] = 2.0
                        mats["up_proj"][i, i] = 2.0
                        mats["down_proj"][8 + i, i] = 2.5
                        mats["gate_proj"][8 + i, 8 + i] = 2.0
                        mats["up_proj"][8 + i, 8 + i] = 2.0
                        mats["down_proj"][16 + i, 8 + i] = 3.0

            for name, shape in proj_shapes:
                before_pad = out.tell()
                after_pad = pad64(out)
                assert after_pad == before_pad, (
                    f"Unexpected padding ({after_pad - before_pad} B) before {name} in layer {l}!"
                )
                out.write(quantize_matrix_q8_0_row_split(mats[name], scale_dtype=scale_dtype))

            layer_end = pad64(out)
            this_stride = layer_end - layer_start
            if l == 0:
                layer_stride = this_stride
            else:
                assert this_stride == layer_stride

        off_final_norm = pad64(out)
        final_norm = (1.0 + rng.normal(0.0, 0.05, size=(DIM,))).astype(np.float32)
        out.write(final_norm.astype("<f4").tobytes())
        file_size = pad64(out)

        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQ16s",
            MAGIC,
            version,
            DIM,
            HIDDEN_DIM,
            N_LAYERS,
            N_HEADS,
            N_KV_HEADS,
            HEAD_DIM,
            VOCAB_SIZE,
            max_seq_len,
            RMS_EPS,
            ROPE_THETA,
            EOS_1,
            EOS_2,
            HT_MASK,
            flags,
            off_tokenizer,
            off_embed,
            off_layers,
            layer_stride,
            off_final_norm,
            file_size,
            b"\x00" * 16,
        )
        assert len(header) == HEADER_SIZE
        out.seek(0)
        out.write(header)

    return out_path


def main():
    ap = argparse.ArgumentParser(description="Generate tiny synthetic .asmbin models for QA tests")
    ap.add_argument("--out", required=True, help="Output .asmbin path")
    ap.add_argument("--variant", choices=["v2", "v1", "v1_fp16"], default="v2")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--max-seq-len", type=int, default=MAX_SEQ_LEN)
    ap.add_argument("--force-eos", action="store_true", help="Make model emit token 65 then EOS (151645)")
    args = ap.parse_args()
    generate_synth_asmbin(
        args.out, variant=args.variant, seed=args.seed,
        force_eos=args.force_eos, max_seq_len=args.max_seq_len,
    )
    sz = os.path.getsize(args.out)
    print(f"Generated {args.out} (variant={args.variant}, force_eos={args.force_eos}, size={sz:,} B)")


if __name__ == "__main__":
    main()

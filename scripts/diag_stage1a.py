#!/usr/bin/env python3
"""diag_stage1a.py — Python ground truth for the Stage 1a asm diag output.
Parses the .asmbin tokenizer blob the same way the loader does and prints:
vocab, ht_mask, b2t/ht offsets rel to file base, b2t of first 3 prompt bytes.
"""
import struct, sys

path = sys.argv[1]
f = open(path, "rb")
f.seek(0)
hdr = f.read(128)
magic, ver = struct.unpack_from("<II", hdr, 0)
assert magic == 0x4C4D5341, hex(magic)
vocab = struct.unpack_from("<I", hdr, 32)[0]
ht_mask = struct.unpack_from("<I", hdr, 56)[0]
off_tok = struct.unpack_from("<Q", hdr, 64)[0]

f.seek(off_tok)
tokh = f.read(32)
b2t_rel, offs_rel, bytes_rel, ht_rel = struct.unpack_from("<QQQQ", tokh, 0)

f.seek(off_tok + b2t_rel)
b2t = f.read(256 * 4)
first3 = [struct.unpack_from("<I", b2t, b * 4)[0] for b in b"Exp"]

print(f"PYREF vocab={vocab} ht_mask={ht_mask} b2t_rel={off_tok + b2t_rel} "
      f"ht_rel={off_tok + ht_rel} b2t[Exp]={first3}")

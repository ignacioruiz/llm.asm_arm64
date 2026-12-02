#!/usr/bin/env python3
"""gguf_diff.py — why are two GGUF files different? Compares the headers only:
KV metadata (key, type, value for small fields) and the tensor directory
(name, type, shape, data offset). Tensor DATA is not compared (that is what
sha256sum is for). Needs the gguf package (pip install gguf).

Usage: gguf_diff.py a.gguf b.gguf
"""
import struct
import sys
import numpy as np
from gguf import GGUFReader


def type_name(field):
    t = getattr(field, "types_name", None)
    if t:
        return t if isinstance(t, str) else ".".join(getattr(x, "name", str(x)) for x in t)
    return ".".join(getattr(x, "name", str(x)) for x in getattr(field, "types", []))


def value(field, limit=160):
    idx = list(field.data) or [0]
    try:
        data = field.parts[idx[0]]
    except Exception:
        return "?"
    if isinstance(data, str):
        s = repr(data)
    elif isinstance(data, (bytes, bytearray)):
        s = repr(data.decode("utf-8", "replace"))
    else:
        arr = np.asarray(data)
        if arr.dtype.kind in "OUS":
            items = [x.decode("utf-8", "replace") if isinstance(x, (bytes, bytearray)) else str(x)
                     for x in (arr.tolist() if arr.size <= 4 else arr[:4].tolist())]
            s = repr(items) + f" (len {arr.size})"
        elif arr.size <= 8:
            s = repr(arr.tolist())
        else:
            s = f"<array {arr.dtype} {arr.shape}>"
    return s if len(s) <= limit else s[:limit] + f"...({len(s)} chars)"


def load(path):
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
    r = GGUFReader(path, "r")
    kvs = [(name, type_name(r.fields[name]), value(r.fields[name])) for name in r.fields]
    tensors = [(t.name, t.tensor_type.name, tuple(int(d) for d in t.shape), t.data_offset, t.n_bytes)
               for t in r.tensors]
    meta_end = min(t.data_offset for t in r.tensors) if r.tensors else None
    return dict(magic=magic, version=version, n_tensors=n_tensors, n_kv=n_kv,
                meta_end=meta_end), kvs, tensors


def main():
    a, b = sys.argv[1], sys.argv[2]
    ha, kva, ta = load(a)
    hb, kvb, tb = load(b)
    print(f"A = {a}\nB = {b}")
    for tag, h, kv, t in (("A", ha, kva, ta), ("B", hb, kvb, tb)):
        print(f"{tag}: GGUF v{h['version']} {h['magic']!r}, {h['n_kv']} KV fields, {h['n_tensors']} tensors, "
              f"metadata + tensor directory = {h['meta_end']} bytes, tensor bytes = {sum(x[4] for x in t)}")
    da = {k: (ty, v) for k, ty, v in kva}
    db = {k: (ty, v) for k, ty, v in kvb}
    print("\n-- KV only in A:")
    for k in sorted(set(da) - set(db)):
        print(f"  {k} ({da[k][0]}) = {da[k][1]}")
    print("-- KV only in B:")
    for k in sorted(set(db) - set(da)):
        print(f"  {k} ({db[k][0]}) = {db[k][1]}")
    print("-- KV in both but different:")
    for k in da:
        if k in db and da[k] != db[k]:
            print(f"  {k}: A {da[k]}  |  B {db[k]}")
    if ta != tb:
        key = lambda t: t[:3] + (t[4],)                  # name, type, shape, size
        shifted = [(x, y) for x, y in zip(ta, tb) if key(x) == key(y)]
        other = [(x, y) for x, y in zip(ta, tb) if key(x) != key(y)]
        print(f"\n-- tensors: {len(ta)} vs {len(tb)}; {len(shifted)} with identical "
              f"name/type/shape/size (data offsets compared below); {len(other)} otherwise different")
        offs = sorted({y[3] - x[3] for x, y in shifted})
        print(f"   data-offset shifts (B - A) among those: {offs[:8]}{' ...' if len(offs) > 8 else ''}")
        for x, y in other[:20]:
            print(f"   A {x}\n   B {y}")
    else:
        print(f"\n-- tensor directories identical ({len(ta)} tensors)")
    types = {}
    for t in ta:
        types[t[1]] = types.get(t[1], 0) + t[4]
    print("-- tensor bytes by type (A):", dict(sorted(types.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()

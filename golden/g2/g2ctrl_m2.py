import sys, math, numpy as np
sys.path.insert(0, "/Users/trader/Documents/ZCode/Porting/llm-asm/repo/scripts")
from verify_ref import AsmBinModel
D = "/Users/trader/Documents/ZCode/Porting/llm-asm/golden/g2/"
m = AsmBinModel("/Users/trader/Documents/ZCode/Porting/llm-asm/models/qwen3-0.6b-q8_0.asmbin")

def rmsn(x, w, eps=1e-6):
    ss = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(ss + np.float32(eps))
    return (x * inv * w).astype(np.float32)

def q8mv(wq, ws, x):
    K = len(x); nb = K // 32
    xb = x.reshape(nb, 32)
    amax = np.max(np.abs(xb), axis=1)
    xsc = (amax * np.float32(1. / 127.)).astype(np.float32)
    xi = np.where(amax > 0, np.float32(127.) / np.maximum(amax, np.float32(1e-30)), np.float32(0)).astype(np.float32)
    xq = np.clip(np.rint(xb * xi[:, None]), -127, 127).astype(np.int8)
    M = wq.shape[0]; out = np.zeros(M, dtype=np.float32)
    for b in range(nb):
        d = (wq[:, b*32:(b+1)*32].astype(np.int32) * xq[b].astype(np.int32)).sum(axis=1)
        out += (d.astype(np.float32) * (ws[:, b] * xsc[b])).astype(np.float32)
    return out

ids = [16,10,16,28,17,11,220,16,10]   # "1+1=" + "2, 1+"
n_heads, n_kv, hd = m.n_heads, m.n_kv_heads, m.head_dim
half = hd // 2
scale = np.float32(1.0 / math.sqrt(hd))
eps = m.rms_norm_eps
maxlen = len(ids)
kc = np.zeros((m.n_layers, maxlen, n_kv, hd), dtype=np.float32)
vc = np.zeros((m.n_layers, maxlen, n_kv, hd), dtype=np.float32)
freqs = 1.0 / (m.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))

for pos in range(len(ids)):
    x = (m.emb_q[ids[pos]].reshape(-1, 32).astype(np.float32) * m.emb_s[ids[pos]][:, None]).reshape(-1)
    ang = pos * freqs
    cs = np.cos(ang).astype(np.float32)[None, :]; sn = np.sin(ang).astype(np.float32)[None, :]
    for l in range(m.n_layers):
        L = m.layers[l]
        h = rmsn(x, L["in_norm"], eps)
        q = q8mv(*L["q_proj"], h).reshape(n_heads, hd)
        k = q8mv(*L["k_proj"], h).reshape(n_kv, hd)
        v = q8mv(*L["v_proj"], h).reshape(n_kv, hd)
        q = rmsn(q, L["q_norm"], eps); k = rmsn(k, L["k_norm"], eps)
        q1, q2 = q[:, :half], q[:, half:]
        q = np.concatenate([q1 * cs - q2 * sn, q2 * cs + q1 * sn], axis=-1)
        k1, k2 = k[:, :half], k[:, half:]
        k = np.concatenate([k1 * cs - k2 * sn, k2 * cs + k1 * sn], axis=-1)
        kc[l, pos] = k; vc[l, pos] = v
        att = np.zeros((n_heads, hd), dtype=np.float32)
        for head in range(n_heads):
            kvh = head // (n_heads // n_kv)
            sc = (kc[l, :pos+1, kvh] @ q[head]) * scale
            sc = sc - np.max(sc)
            pr = np.exp(sc).astype(np.float32)
            pr = pr / np.sum(pr, dtype=np.float32)
            att[head] = pr @ vc[l, :pos+1, kvh]
        x = x + q8mv(*L["o_proj"], att.reshape(-1))
        h2 = rmsn(x, L["post_norm"], eps)
        g = q8mv(*L["gate_proj"], h2)
        u = q8mv(*L["up_proj"], h2)
        act = np.where(np.abs(g) > 20, g, g / (1 + np.exp(-g))).astype(np.float32) * u
        x = x + q8mv(*L["down_proj"], act)

xf = rmsn(x, m.final_norm, eps)
ref = q8mv(m.emb_q, m.emb_s, xf)
arm = np.fromfile(D + "arm_dv_math.bin", "<f4")
x86 = np.fromfile(D + "x86_dv_math.bin", "<f4")

def cmp(nm, a, b):
    c = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
    print("%-12s vs ref: cos=%.7f max|d|=%.4f  top1=%d" % (nm, c, np.abs(a-b).max(), int(np.argmax(a))))

cmp("x86", x86, ref)
cmp("ARM", arm, ref)
cmp("x86-ARM", x86, arm)
top = np.argsort(ref)[::-1][:5]
print("ref top5:", top.tolist(), [round(float(ref[i]),3) for i in top])

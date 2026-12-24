#!/usr/bin/env python3
"""keyspace.py - Section 7.3.1: effective keys and key sensitivity.
Also writes results/worked_example.txt (Section 4.2.3.1)."""
import os, sys, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esvcp as E
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K1 = 1961521564


def state(k, n=100):
    x = np.asarray(k, float) / 2.0 ** 32
    for _ in range(n):
        x = E.MU * x * (1 - x)
    return x


out = []
r = np.random.default_rng(1)
k = np.unique(r.integers(1, 2 ** 32, 20_000_000))
s = np.sort(state(k)); d = int((np.diff(s) == 0).sum())
out.append(f"sampled distinct keys {len(k)}; coinciding post-warm-up states {d}")
a = r.integers(1, 2 ** 31, 1_000_000)
out.append(f"mirror keys k, 2^32-k with identical post-warm-up state: {np.mean(state(a) == state(2**32 - a)):.6f}")
N = 512 * 512; hd = []
for q in r.integers(2, 2 ** 32 - 2, 50):
    p0, p1 = (E.logistic_map_perm(E.seed_from_key(int(z)), E.MU, N) for z in (q, q + 1))
    hd.append(np.mean(p0 != p1))
out.append(f"adjacent keys (50 pairs): normalised Hamming distance min {min(hd):.6f} mean {np.mean(hd):.6f}; independent permutations give {1-1/N:.6f}")
x, l = 0.3, 0.0
for _ in range(1000): x = E.MU * x * (1 - x)
for _ in range(1_000_000):
    l += np.log(abs(E.MU * (1 - 2 * x))); x = E.MU * x * (1 - x)
out.append(f"Lyapunov exponent at mu={E.MU}: {l/1e6:.4f} nats/iteration (ln 2 = 0.6931)")
open(f"{ROOT}/results/keyspace.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))

cov = np.array(Image.open(f"{ROOT}/data/covers/1.pgm")); i, j = 414, 462
H = E.entropy_map(cov & 0xF8)[i:i+4, j:j+4]; blk = cov[i:i+4, j:j+4]
perm = E.logistic_map_perm(E.seed_from_key(K1), E.MU, 16)
seq = perm[(H >= E.H_THRESH).ravel()[perm]]; L = len(seq); n0, n1, n2 = E._slices(L)
bits = np.array([1,0,1,1,0,0,1,0,1,1,0,1,0,0,1,1][:L], np.uint8); o = blk.ravel().copy()
E._put(o, seq[:n0], 0, bits[:n0]); E._put(o, seq[n0:n0+n1], 1, bits[n0:n0+n1]); E._put(o, seq[n0+n1:], 2, bits[n0+n1:])
t = f"pixels\n{blk}\nH (bits)\n{np.round(H*5,3)}\nH/5\n{np.round(H,3)}\nperm {perm.tolist()}\nseq {seq.tolist()}\nB0 {seq[:n0].tolist()} B1 {seq[n0:n0+n1].tolist()} B2 {seq[n0+n1:].tolist()}\nbits {bits.tolist()}\nstego\n{o.reshape(4,4)}\nchanged {(o!=blk.ravel()).sum()} maxdiff {abs(o.astype(int)-blk.ravel()).max()}\n"
open(f"{ROOT}/results/worked_example.txt", "w").write(t); print(t)

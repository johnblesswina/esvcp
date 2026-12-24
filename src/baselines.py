"""baselines.py - baselines re-executed on the same covers and bit counts.

LSB replacement and LSB matching at keyed random positions; WOW and S-UNIWARD
cost functions with the optimal ternary payload-limited embedding simulator
(the standard protocol for these schemes; a practical coder adds a small loss).
"""
import numpy as np
from scipy.signal import fftconvolve

_H = np.array([-0.0544158422, 0.3128715909, -0.6756307363, 0.5853546837,
               0.0158291053, -0.2840155430, -0.0004724846, 0.1287474266,
               0.0173693010, -0.0440882539, -0.0139810279, 0.0087460940,
               0.0048703530, -0.0003917404, -0.0006754494, -0.0001174768])
_L = ((-1.0) ** np.arange(16)) * _H[::-1]
_F = [np.outer(_L, _H), np.outer(_H, _L), np.outer(_H, _H)]
WET = 1e10


def _corr(x, f):
    return fftconvolve(x, f[::-1, ::-1], mode="same")


def _cost(cover, kind):
    P = 24
    x = np.pad(cover.astype(float), P, mode="symmetric")
    acc = np.zeros_like(x)
    for f in _F:
        r = np.abs(_corr(x, f))
        if kind == "suniward":
            acc += fftconvolve(1.0 / (r + 1.0), np.abs(f), mode="same")
        else:
            acc += 1.0 / np.maximum(fftconvolve(r, np.abs(f), mode="same"), 1e-10)
    # the even-length (16-tap) filters leave the cost map one pixel late
    rho = acc[P + 1:-P + 1, P + 1:-P + 1]
    return np.minimum(np.nan_to_num(rho, nan=WET, posinf=WET), WET)


def adaptive(cover, n_bits, kind, rng):
    rho = _cost(cover, kind)
    rp, rm = rho.copy(), rho.copy()
    rp[cover == 255] = WET
    rm[cover == 0] = WET

    def probs(lam):
        a, b = np.exp(-np.minimum(lam * rp, 700)), np.exp(-np.minimum(lam * rm, 700))
        z = 1 + a + b
        return a / z, b / z

    def H(lam):
        a, b = probs(lam)
        c = 1 - a - b
        t = 0
        for q in (a, b, c):
            t -= np.sum(q * np.log2(np.maximum(q, 1e-300)))
        return t
    lo, hi = 0.0, 1.0 / max(np.median(rho), 1e-12)
    while H(hi) > n_bits:
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if H(mid) > n_bits else (lo, mid)
    a, b = probs(hi)
    u = rng.random(cover.shape)
    d = np.where(u < a, 1, np.where(u < a + b, -1, 0))
    return (cover.astype(int) + d).astype(np.uint8)


def lsbr(cover, bits, rng):
    out = cover.ravel().copy()
    i = rng.permutation(cover.size)[:len(bits)]
    out[i] = (out[i] & 0xFE) | bits
    return out.reshape(cover.shape)


def lsbm(cover, bits, rng):
    out = cover.ravel().astype(int)
    i = rng.permutation(cover.size)[:len(bits)]
    v = out[i]
    d = rng.choice([-1, 1], len(bits))
    d = np.where(v == 0, 1, np.where(v == 255, -1, d))
    out[i] = np.where((v & 1) != bits, v + d, v)
    return out.reshape(cover.shape).astype(np.uint8)

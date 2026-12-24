#!/usr/bin/env python3
"""steganalysis.py - detection experiments of Section 7.3.

    python src/steganalysis.py --images DIR     (BOSSBase images 1-1000)

Two detectors:
  chi2  pairs-of-values statistic on the eligible pixels. An adversary who
        knows the algorithm can compute this set, because eligibility is
        public. Lower statistic = more stego-like; AUC is reported.
  SPAM  686-dimensional second-order SPAM features (T = 3) with an ensemble
        of Fisher linear discriminants on random subspaces, retrained for
        each method and payload. P_E = min (P_FA + P_MD)/2 on held-out images,
        mean and sd over ten random 500/500 splits; cover and stego versions
        of an image always fall in the same half.

Every image uses its own random 32-bit key. Baselines receive exactly the
number of bits that ESVCP embeds in the same image.
"""
import argparse, csv, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esvcp as E, baselines as B
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
T, K = 3, 7


def spam(x):
    x = x.astype(np.int16); out = []
    for dirs in ([(0, 1), (0, -1), (1, 0), (-1, 0)], [(1, 1), (-1, -1), (1, -1), (-1, 1)]):
        acc = np.zeros(K ** 3)
        for dy, dx in dirs:
            y = x[::dy or 1, ::dx or 1]          # reversal turns -1 steps into +1
            a, b = abs(dy), abs(dx)
            h, w = y.shape
            d = np.clip(y[:h - a, :w - b] - y[a:, b:], -T - 1, T + 1)
            h, w = d.shape
            u, v, t = d[:h - 2*a, :w - 2*b], d[a:h - a, b:w - b], d[2*a:, 2*b:]
            ok = (abs(u) <= T) & (abs(v) <= T)
            uv = (u[ok] + T) * K + v[ok] + T
            tt = t[ok]; m = abs(tt) <= T
            n = np.bincount(uv, minlength=K * K).astype(float)
            c = np.bincount(uv[m] * K + tt[m] + T, minlength=K ** 3).reshape(K * K, K)
            acc += (c / np.maximum(n, 1)[:, None]).ravel()
        out.append(acc / 4)
    return np.concatenate(out).astype(np.float32)


def chi2(img, valid):
    h = np.bincount(img[valid], minlength=256).astype(float)
    a, b = h[::2], h[1::2]; k = (a + b) > 8
    return float(np.sum((a[k] - b[k]) ** 2 / (a[k] + b[k])) / max(k.sum(), 1))


def one(a):
    d, i = a
    cov = np.array(Image.open(f"{d}/{i}.pgm")); r = np.random.default_rng([2026, i])
    k1 = int(r.integers(1, 2 ** 32)); bits = r.integers(0, 2, cov.size // 2).astype(np.uint8)
    valid, _ = E.eligibility(cov)
    if valid.sum() < 1000:
        return i, None
    F = {("cover", 0.0): (spam(cov), chi2(cov, valid), 0.0)}
    def add(m, p, y, L): F[(m, p)] = (spam(y), chi2(y, valid), L / cov.size)
    for p in (0.1, 0.2, 0.3, 0.4, 0.5):
        st, f = E.frame_embed(cov, bits[:int(round(p * cov.size))], k1); L = f["n_embedded"]
        add("ESVCP", p, st, L)
        if p in (0.1, 0.5):
            b = bits[:L]
            add("ESVCP, B0 only", p, E.frame_embed(cov, b, k1, "B0")[0], L)
            add("LSB replacement", p, B.lsbr(cov, b, r), L)
            add("LSB matching", p, B.lsbm(cov, b, r), L)
            add("WOW", p, B.adaptive(cov, L, "wow", r), L)
            add("S-UNIWARD", p, B.adaptive(cov, L, "suniward", r), L)
    return i, F


def pe(sc, ss):
    t = np.concatenate([sc, ss]); y = np.r_[np.zeros(len(sc)), np.ones(len(ss))]
    y = y[np.argsort(t, kind="stable")]
    fa = 1 - np.cumsum(1 - y) / len(sc); md = np.cumsum(y) / len(ss)
    return float(min(0.5, np.min((fa + md) / 2)))


def auc(sc, ss):
    from scipy.stats import rankdata
    r = rankdata(np.r_[sc, ss]); n = len(ss)
    return float((r[len(sc):].sum() - n * (n + 1) / 2) / (n * len(sc)))


def classify(a):
    key, C, S = a; n = len(C); res = []; aucs = []
    for sp in range(10):
        r = np.random.default_rng([7, sp]); q = r.permutation(n); tr, te = q[:n // 2], q[n // 2:]
        mu, sd = C[tr].mean(0), C[tr].std(0) + 1e-9
        c, s = (C - mu) / sd, (S - mu) / sd
        vc, vs = np.zeros(len(te)), np.zeros(len(te))
        for _ in range(51):
            j = r.choice(C.shape[1], 200, replace=False); bs = r.choice(tr, len(tr))
            a0, a1 = c[np.ix_(bs, j)], s[np.ix_(bs, j)]
            m0, m1 = a0.mean(0), a1.mean(0)
            Sw = np.cov(a0.T) + np.cov(a1.T); Sw[np.diag_indices(200)] += 1e-3 * np.trace(Sw) / 200
            w = np.linalg.solve(Sw, m1 - m0); sc = np.std(np.r_[a0 @ w, a1 @ w]) + 1e-12
            mid = (m0 + m1) @ w / 2
            vc += np.tanh((c[np.ix_(te, j)] @ w - mid) / sc); vs += np.tanh((s[np.ix_(te, j)] @ w - mid) / sc)
        res.append(pe(vc, vs)); aucs.append(auc(vc, vs))
    return key, np.mean(res), np.std(res, ddof=1), np.mean(aucs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        out = [f for _, f in ex.map(one, [(a.images, i) for i in range(1, a.n + 1)], chunksize=4) if f]
        print("images used", len(out), flush=True)
        g = lambda k, z: np.array([o[k][z] for o in out])
        C, cc = g(("cover", 0.0), 0), g(("cover", 0.0), 1)
        keys = [k for k in out[0] if k[0] != "cover"]
        rows = [dict(method="control: cover vs cover", target_bpp=0.0, mean_actual_bpp=0.0, spam_pe=None, spam_pe_sd=None, spam_auc=None, chi2_auc=None, n_images=len(out))]
        h = len(out) // 2                       # sanity control: two disjoint sets of covers
        _, p, sd, u = classify(("ctl", C[:h], C[h:2 * h]))
        rows[0].update(spam_pe=p, spam_pe_sd=sd, spam_auc=u, chi2_auc=1 - auc(cc[:h], cc[h:]))
        for k, p, sd, u in ex.map(classify, [(k, C, g(k, 0)) for k in keys]):
            rows.append(dict(method=k[0], target_bpp=k[1], mean_actual_bpp=float(g(k, 2).mean()), spam_pe=p, spam_pe_sd=sd,
                             spam_auc=u, chi2_auc=1 - auc(cc, g(k, 1)), n_images=len(out)))
    with open(f"{RES}/detection.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
        w.writerows({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)

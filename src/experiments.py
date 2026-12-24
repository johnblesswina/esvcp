#!/usr/bin/env python3
"""experiments.py - every measured value in Sections 6 and 7 except detection.

    python src/experiments.py --images DIR_WITH_BOSSBASE_PGM

Test set: BOSSBase v1.01 images 51-100. One CSV per experiment in results/.
"""
import argparse, csv, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esvcp as E, baselines as B

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
K1 = 1961521564                      # published test key; x0 = K1 / 2^32
RATES = [0.1, 0.2, 0.3, 0.4, 0.5]
THR = [0.08, 0.16, 0.24, 0.32, 0.40, 0.48]


def one(a):
    d, i = a
    cov = np.array(Image.open(f"{d}/{i}.pgm"))
    N = cov.size
    r = lambda t: np.random.default_rng([99, i, t])
    bits = r(0).integers(0, 2, N // 2).astype(np.uint8)
    rows = {k: [] for k in ("sweep", "matched", "ablation", "threshold", "shares")}
    for p in RATES:
        st, f = E.frame_embed(cov, bits[:int(round(p * N))], K1)
        rec = E.frame_extract(st, K1)
        L = f["n_embedded"]
        ps, ss = E.metrics(cov, st)
        ber = float(np.mean(rec != bits[:L])) if len(rec) == L else 1.0
        rows["sweep"].append(dict(image=i, target_bpp=p, eligible=f["n_eligible"],
            net_capacity_bpp=f["net_capacity"] / N, embedded_bits=L, actual_bpp=L / N,
            truncated=int(f["truncated"]), psnr=ps, ssim=ss, ber=ber,
            psnr_theory=10 * np.log10(255 ** 2 / (1.7 * L / N))))
        if p not in (0.1, 0.5):
            continue
        b = bits[:L]
        for m, y in [("ESVCP", st), ("LSB replacement", B.lsbr(cov, b, r(1))),
                     ("LSB matching", B.lsbm(cov, b, r(2))),
                     ("WOW", B.adaptive(cov, L, "wow", r(3))),
                     ("S-UNIWARD", B.adaptive(cov, L, "suniward", r(4)))]:
            ps, ss = E.metrics(cov, y)
            rows["matched"].append(dict(image=i, target_bpp=p, actual_bpp=L / N,
                method=m, psnr=ps, ssim=ss, change_rate=float(np.mean(y != cov))))
    # ablation at 0.5 bpp; every variant carries the payload of full ESVCP
    seq = E._keyed_eligible(cov, K1)
    ras = np.sort(seq)
    perm = E.logistic_map_perm(E.seed_from_key(K1), E.MU, N)
    for m, q, multi in [("Full ESVCP", seq, 1), ("without AEDQ", perm, 1),
                        ("without MLCI (raster order, B0 only)", ras, 0),
                        ("keyed permutation, B0 only", seq, 0),
                        ("raster order, 60/30/10 planes", ras, 1)]:
        o, ix = cov.ravel().copy(), q[32:32 + L]
        n0, n1, _ = E._slices(L) if multi else (L, 0, 0)
        E._put(o, q[:32], 0, np.unpackbits(np.array([L], ">u4").view(np.uint8)))
        E._put(o, ix[:n0], 0, b[:n0]); E._put(o, ix[n0:n0+n1], 1, b[n0:n0+n1])
        E._put(o, ix[n0+n1:], 2, b[n0+n1:])
        ps, ss = E.metrics(cov, o.reshape(cov.shape))
        rows["ablation"].append(dict(image=i, configuration=m, psnr=ps, ssim=ss,
                                     ceiling_bpp=(len(q) - 32) / N))
    H = E.eligibility(cov)[1]
    for t in THR:
        E.H_THRESH = t
        st, f = E.frame_embed(cov, bits, K1)
        ps, ss = E.metrics(cov, st)
        rows["threshold"].append(dict(image=i, threshold=t, psnr=ps, ssim=ss,
            net_capacity_bpp=f["net_capacity"] / N, actual_bpp=f["n_embedded"] / N))
    E.H_THRESH = 0.32
    idx, sal, tau = E.free_set(cov)
    sec = r(5).integers(0, 2, len(idx)).astype(np.uint8)
    c1, c2, _, _ = E.share_embed(cov, sec, r(6))
    rec = E.share_recover(c1, c2)
    old = E.saliency_mask(cov)[0]; oldc = E.saliency_mask(c1)[0]
    ps, ss = E.metrics(cov, c1); ps2, ss2 = E.metrics(cov, c2)
    cl = E.metrics(cov, (r(7).integers(0, 2, cov.shape) * 255).astype(np.uint8))
    rows["shares"].append(dict(image=i, psnr_c1=ps, ssim_c1=ss, psnr_c2=ps2, ssim_c2=ss2,
        classical_psnr=cl[0], classical_ssim=cl[1], salient_pct=100 * sal.mean(),
        capacity_bpp=len(idx) / N, otsu_tau=tau,
        recovery_error=float(np.mean(rec != sec)) if len(rec) == len(sec) else 1.0,
        unmasked_partition_mismatch_px=int((old != oldc).sum())))
    return rows


def runtime(d):
    t = {}
    for i in range(51, 71):
        cov = np.array(Image.open(f"{d}/{i}.pgm")); b = np.random.default_rng(i).integers(0, 2, cov.size // 2).astype(np.uint8)
        def tm(k, f):
            s = time.perf_counter(); o = f(); t.setdefault(k, []).append(1e3 * (time.perf_counter() - s)); return o
        tm("AEDQ entropy and eligibility", lambda: E.eligibility(cov))
        tm("MLCI permutation", lambda: E.logistic_map_perm(E.seed_from_key(K1), E.MU, cov.size))
        tm("SASG saliency and partition", lambda: E.free_set(cov))
        st = tm("Full embedding", lambda: E.frame_embed(cov, b, K1)[0])
        tm("Full extraction", lambda: E.frame_extract(st, K1))
        c = tm("Share-carrier generation", lambda: E.share_embed(cov, b[:1000], np.random.default_rng(0)))
        tm("Share recovery", lambda: E.share_recover(c[0], c[1]))
    write("runtime", [dict(stage=k, mean_ms=np.mean(v), sd_ms=np.std(v, ddof=1), n=len(v)) for k, v in t.items()])


def write(n, rows):
    with open(f"{RES}/{n}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
        w.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--runtime-only", action="store_true")
    a = ap.parse_args()
    if not a.runtime_only:
        with ProcessPoolExecutor(a.workers) as ex:
            out = list(ex.map(one, [(a.images, i) for i in range(51, 101)]))
        for k in out[0]:
            write({"sweep": "payload_per_image", "matched": "matched_baselines", "ablation": "ablation",
                   "threshold": "threshold_sweep", "shares": "shares"}[k], [x for o in out for x in o[k]])
    runtime(a.images)

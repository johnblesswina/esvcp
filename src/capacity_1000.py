#!/usr/bin/env python3
"""capacity_1000.py - net capacity of BOSSBase images 1-1000 (Section 6.2)."""
import argparse, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esvcp as E
def one(a):
    v, _ = E.eligibility(np.array(Image.open(f"{a[0]}/{a[1]}.pgm"))); return max(int(v.sum()) - E.HEADER_BITS, 0) / v.size
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); d = ap.parse_args().images
    with ProcessPoolExecutor(6) as ex: c = np.array(list(ex.map(one, [(d, i) for i in range(1, 1001)], chunksize=20)))
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "capacity_1000.csv")
    open(out, "w").write("image,net_capacity_bpp\n" + "".join(f"{i},{x:.6f}\n" for i, x in enumerate(c, 1)))
    print(f"mean {c.mean():.3f} sd {c.std(ddof=1):.3f} median {np.median(c):.3f} min {c.min():.3f} max {c.max():.3f}; below 0.5: {(c<.5).sum()}; below 0.1: {(c<.1).sum()}")

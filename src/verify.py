#!/usr/bin/env python3
"""verify.py - exact-recovery check on the four deposited stego-images.

    python src/verify.py

Extraction reads the stego-image and the key only; the payload length comes
from the embedded header. Covers are opened afterwards, for PSNR and SSIM.
"""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esvcp as E
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K1, bad = 1961521564, 0
sent = np.random.default_rng(12345).integers(0, 2, 131072).astype(np.uint8)
print(f"{'BOSSBase':>9}{'bits':>9}{'bpp':>8}{'BER':>10}{'PSNR':>8}{'SSIM':>9}")
for i in (1, 11, 20, 34):
    st = np.array(Image.open(f"{ROOT}/data/stego/{i}_stego.pgm"))
    got = E.frame_extract(st, K1)
    ber = float(np.mean(got != sent[:len(got)])); bad += ber != 0
    p, s = E.metrics(np.array(Image.open(f"{ROOT}/data/covers/{i}.pgm")), st)
    print(f"{i:>9}{len(got):>9}{len(got)/st.size:>8.3f}{ber:>10.6f}{p:>8.2f}{s:>9.4f}")
    c1, c2, _, _ = E.share_embed(st, sent[:65536], np.random.default_rng(1))
    bad += not np.array_equal(E.share_recover(c1, c2)[:65536], sent[:65536])
print("PASS: messages and shares recovered exactly" if not bad else "FAIL")
sys.exit(bool(bad))

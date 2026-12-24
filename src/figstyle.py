import os, sys, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esvcp as E
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K1 = 1961521564
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 8, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False})
C = ["#0072B2", "#D55E00", "#009E73", "#777777", "#CC79A7"]
def read(n): return list(csv.DictReader(open(f"{ROOT}/results/{n}.csv")))
def save(fig, n):
    fig.savefig(f"{ROOT}/figures/{n}.png", dpi=300, facecolor="white")
    Image.open(f"{ROOT}/figures/{n}.png").convert("RGB").save(f"{ROOT}/figures/{n}.tif", compression="tiff_lzw", dpi=(300, 300))
class Flow:
    def __init__(s, w, h):
        s.fig = plt.figure(figsize=(w, h)); s.ax = s.fig.add_axes([0, 0, 1, 1]); s.ax.set_xlim(0, w); s.ax.set_ylim(0, h); s.ax.axis("off")
    def box(s, x, y, w, h, t, io=False, bold=False, fs=8):
        k = 0.10 if io else 0
        s.ax.add_patch(plt.Polygon([(x + k, y), (x + w + k, y), (x + w - k, y + h), (x - k, y + h)] if io else [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
            closed=True, fc="#F2F2F2" if io else "white", ec="black", lw=0.9))
        s.ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None, linespacing=1.35)
    def line(s, *p, ls="-"):
        for a, b in zip(p[:-2], p[1:-1]): s.ax.plot([a[0], b[0]], [a[1], b[1]], "k", lw=0.9, ls=ls, solid_capstyle="butt")
        s.ax.annotate("", xy=p[-1], xytext=p[-2], arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black", ls=ls, shrinkA=0, shrinkB=0, mutation_scale=9))
    def group(s, x, y, w, h, t):
        s.ax.add_patch(plt.Rectangle((x, y), w, h, fc="none", ec="#666666", lw=0.8, ls=(0, (4, 3)))); s.ax.text(x + 0.07, y + h - 0.07, t, ha="left", va="top", fontsize=8, fontweight="bold")

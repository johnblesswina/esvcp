"""Figure 3 - bit-planes, eligible set and payload allocation (image 1)."""
from figstyle import *
cov = np.array(Image.open(f"{ROOT}/data/covers/1.pgm")); valid, _ = E.eligibility(cov)
fig = plt.figure(figsize=(7.09, 3.75))
fig.text(0.02, 0.965, "(a) Bit-planes of the cover", fontsize=9, fontweight="bold", va="center")
for k in range(8):
    ax = fig.add_axes([0.02 + k * 0.1215, 0.625, 0.112, 0.112 * 7.09 / 3.75]); ax.imshow((cov >> k) & 1, cmap="gray", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"$B_{k}$", fontsize=8.5, pad=2)
    ax.set_xlabel({0: "header + 60%", 1: "30%", 2: "10%"}.get(k, "unchanged"), fontsize=7.5, labelpad=2)
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(1.6 if k < 3 else 0.5); s.set_color(C[0] if k < 3 else "#888888")
ax = fig.add_axes([0.02, 0.07, 0.225, 0.225 * 7.09 / 3.75]); ax.imshow(valid, cmap="gray", interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
fig.text(0.02, 0.525, "(b) Eligible set", fontsize=9, fontweight="bold", va="center"); ax.set_xlabel(f"white: $\\tilde{{H}} \\geq 0.32$ ({100*valid.mean():.1f}% of pixels)", fontsize=7.5, labelpad=3)
ax = fig.add_axes([0.32, 0.07, 0.66, 0.42]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
fig.text(0.32, 0.525, "(c) Order of bits along the keyed eligible sequence", fontsize=9, fontweight="bold", va="center")
x = 0
for w, t, c, u in [(0.13, "Header", "#444444", "32 bits, $B_0$"), (0.42, "Message, first 60%", C[0], "$B_0$"), (0.21, "next 30%", "#4C9BC9", "$B_1$"), (0.09, "10%", "#A6CEE3", "$B_2$"), (0.15, "unused", "white", "not modified")]:
    ax.add_patch(plt.Rectangle((x, 0.52), w, 0.24, fc=c, ec="black", lw=0.8)); ax.text(x + w / 2, 0.64, t, ha="center", va="center", fontsize=7.5, color="black" if c in ("white", "#A6CEE3") else "white"); ax.text(x + w / 2, 0.42, u, ha="center", va="center", fontsize=7.5); x += w
ax.annotate("", xy=(1, 0.86), xytext=(0, 0.86), arrowprops=dict(arrowstyle="-|>", lw=0.8)); ax.text(0.5, 0.93, "position in $\\pi$ restricted to $\\Omega_{elig}$", ha="center", fontsize=7.5)
ax.text(0.5, 0.13, "One bit per eligible pixel.  Net capacity = ($|\\Omega_{elig}|$ − 32) / ($M \\cdot N$)", ha="center", fontsize=8.5)
save(fig, "Figure3")

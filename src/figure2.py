"""Figure 2 - operational flow of the three modules."""
from figstyle import *
f = Flow(7.09, 4.15)
cols = [("(a) AEDQ", [("Image $I$ (cover or stego)", 1), ("Keep planes $B_3$–$B_7$\n$I \\wedge$ 0xF8", 0), ("Local entropy $H$\n7 × 7 window", 0), ("Normalise\n$\\tilde{H} = H/\\log_2 32$", 0), ("$\\Omega_{elig}$: $\\tilde{H} \\geq 0.32$", 1)]),
 ("(b) MLCI", [("Key $k_1$, message $S$, $\\Omega_{elig}$", 1), ("Logistic map, $x_0 = k_1/2^{32}$\n$\\pi$ = argsort, keep $\\Omega_{elig}$", 0), ("First 32 positions:\nlength header in $B_0$", 0), ("Next $L$ positions: message\n60 / 30 / 10% in $B_0$ / $B_1$ / $B_2$", 0), ("Stego-image $I_s$", 1)]),
 ("(c) SASG", [("Cover $I_c$, secret image $S'$", 1), ("Saliency of $I_c \\wedge$ 0xFE\nspectral residual", 0), ("Otsu threshold\n$\\Omega_{sal}$ / $\\Omega_{free}$", 0), ("$V_1$ random, $V_2 = V_1 \\oplus S'$\non $\\Omega_{free}$", 0), ("Carriers $C_1$, $C_2$\n($V_1$, $V_2$ in $B_0$)", 1)])]
W, H = 1.95, 0.50
for c, (t, bs) in enumerate(cols):
    x = 0.22 + c * 2.35
    f.ax.text(x + W / 2, 3.98, t, ha="center", va="center", fontsize=9, fontweight="bold")
    for r, (s, io) in enumerate(bs):
        y = 3.28 - r * 0.77
        f.box(x, y, W, H, s, io=bool(io), fs=7.6)
        if r < 4: f.line((x + W / 2, y), (x + W / 2, y - 0.27))
y = 3.28 - 4 * 0.77 + H / 2
f.line((2.17, y), (2.37, y), (2.37, 3.53), (2.52, 3.53))
save(f.fig, "Figure2")

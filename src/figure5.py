"""Figure 5 - results; every value is read from results/*.csv."""
from figstyle import *
col = lambda R, k, **w: np.array([float(r[k]) for r in R if all((float(r[a]) == b if isinstance(b, float) else r[a] == b) for a, b in w.items())])
fig, ax = plt.subplots(2, 3, figsize=(7.09, 4.7)); ax = ax.ravel()
M, P, A, D, SH, RT = map(read, ("matched_baselines", "payload_per_image", "ablation", "detection", "shares", "runtime"))
N = ["ESVCP", "LSB replacement", "LSB matching", "WOW", "S-UNIWARD"]; SN = ["ESVCP", "LSB-R", "LSB-M", "WOW", "S-UNI."]
for j, (p, c) in enumerate([(0.1, "#9ecae1"), (0.5, C[0])]):
    v = [col(M, "psnr", method=n, target_bpp=p) for n in N]; ax[0].bar(np.arange(5) + (j - .5) * .38, [x.mean() for x in v], .38, yerr=[x.std(ddof=1) for x in v], color=c, capsize=1.5, error_kw=dict(lw=.7), label=f"{p} bpp target")
ax[0].set_xticks(range(5), SN, rotation=35, ha="right"); ax[0].set_ylim(40, 74); ax[0].set_ylabel("PSNR (dB)"); ax[0].legend(fontsize=6.5, frameon=False, loc="upper left", ncol=1); ax[0].set_title("(a) Matched payload")
ax[1].plot(np.sort(col(P, "net_capacity_bpp", target_bpp=.5)), "o", mfc="none", mew=.6, color=C[3], ms=4.5, label="net capacity"); ax[1].plot(np.sort(col(P, "actual_bpp", target_bpp=.5)), ".", color=C[1], ms=4, label="embedded, 0.5 target"); ax[1].set_xlabel("Images, sorted"); ax[1].set_ylabel("bpp"); ax[1].legend(fontsize=6.5, frameon=False); ax[1].set_title("(b) Payload per image")
K = list(dict.fromkeys(r["configuration"] for r in A)); v = [col(A, "psnr", configuration=k) for k in K]
ax[2].barh(range(5), [x.mean() for x in v], xerr=[x.std(ddof=1) for x in v], color=[C[0]] + ["#BBBBBB"] * 4, capsize=1.5, error_kw=dict(lw=.7)); ax[2].set_yticks(range(5), ["Full", "No AEDQ", "No MLCI", "Keyed, $B_0$", "Raster, 3 planes"], fontsize=7); ax[2].invert_yaxis(); ax[2].set_xlim(44, 58); ax[2].set_xlabel("PSNR (dB)"); ax[2].set_title("(c) Ablation")
q = [.1, .2, .3, .4, .5]; ax[3].errorbar(q, [col(D, "spam_pe", method="ESVCP", target_bpp=p)[0] for p in q], [col(D, "spam_pe_sd", method="ESVCP", target_bpp=p)[0] for p in q], color=C[0], marker="o", ms=3.5, lw=1.2, label="ESVCP")
for n, c, m in [("LSB replacement", C[1], "s"), ("LSB matching", C[4], "v"), ("WOW", C[3], "^"), ("S-UNIWARD", C[2], "D")]: ax[3].plot([.1, .5], [col(D, "spam_pe", method=n, target_bpp=p)[0] for p in (.1, .5)], "--", color=c, marker=m, ms=3.5, lw=.9, label=n)
ax[3].axhline(.5, color="k", lw=.6, ls=":"); ax[3].set_ylim(0, .86); ax[3].set_yticks([0, .1, .2, .3, .4, .5]); ax[3].set_xlabel("Target payload (bpp)"); ax[3].set_ylabel("$P_E$ (0.5 = undetected)"); ax[3].legend(fontsize=5.8, frameon=False, loc="upper center", ncol=2, columnspacing=.8); ax[3].set_title("(d) SPAM detection error")
v = [col(SH, "classical_psnr"), col(SH, "psnr_c1"), col(SH, "psnr_c2")]; ax[4].bar(range(3), [x.mean() for x in v], yerr=[x.std(ddof=1) for x in v], color=["#BBBBBB", C[2], C[2]], capsize=2, error_kw=dict(lw=.7)); ax[4].set_xticks(range(3), ["Random\nbitmap", "$C_1$", "$C_2$"]); ax[4].set_ylabel("PSNR to cover (dB)"); ax[4].set_title("(e) Shares")
R5 = RT[:5]; ax[5].barh(range(5), [float(r["mean_ms"]) for r in R5], xerr=[float(r["sd_ms"]) for r in R5], color=C[0], capsize=1.5, error_kw=dict(lw=.7)); ax[5].set_yticks(range(5), ["AEDQ", "Permutation", "Saliency", "Embedding", "Extraction"], fontsize=7); ax[5].invert_yaxis(); ax[5].set_xlabel("Time (ms)"); ax[5].set_title("(f) Runtime")
for a in ax: a.title.set_fontsize(8.5); a.title.set_fontweight("bold"); a.tick_params(labelsize=7); a.xaxis.label.set_size(7.5); a.yaxis.label.set_size(7.5)
fig.tight_layout(w_pad=1.2, h_pad=1.4); save(fig, "Figure5")

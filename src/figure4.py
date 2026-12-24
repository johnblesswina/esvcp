"""Figure 4 - visual quality; also deposits stego-images and Table S2."""
from figstyle import *
rows, IDS = [], [1, 20, 11, 34]
fig, ax = plt.subplots(5, 4, figsize=(7.09, 9.6)); fig.subplots_adjust(left=0.01, right=0.99, top=0.965, bottom=0.03, hspace=0.42, wspace=0.05)
for c, i in enumerate(IDS):
    cov = np.array(Image.open(f"{ROOT}/data/covers/{i}.pgm")); bits = np.random.default_rng(12345).integers(0, 2, cov.size // 2).astype(np.uint8)
    st, f = E.frame_embed(cov, bits, K1); rec = E.frame_extract(st, K1); L = f["n_embedded"]; ber = float(np.mean(rec != bits[:L])); assert len(rec) == L
    Image.fromarray(st).save(f"{ROOT}/data/stego/{i}_stego.pgm"); p, s = E.metrics(cov, st); H = E.eligibility(st)[1]; sal = E.free_set(cov)[1]
    d = np.abs(cov.astype(int) - st); rows.append(dict(image=i, psnr_db=p, ssim=s, mean_abs_error=d.mean(), mean_entropy=H.mean(), salient_pct=100 * sal.mean(), embedded_bits=L, actual_bpp=L / cov.size, net_capacity_bpp=f["net_capacity"] / cov.size, ber=ber))
    for r, (im, kw, t) in enumerate([(cov, dict(vmin=0, vmax=255), f"BOSSBase {i}"), (st, dict(vmin=0, vmax=255), f"{p:.2f} dB, SSIM {s:.4f}\n{L/cov.size:.3f} bpp, BER {ber:.0f}"),
        (np.clip(d * 40, 0, 255), dict(vmin=0, vmax=255), f"mean |error| {d.mean():.3f}"), (H, dict(vmin=0, vmax=1, cmap="viridis"), f"mean $\\tilde{{H}}$ {H.mean():.2f}"), (sal, {}, f"salient {100*sal.mean():.1f}%")]):
        a = ax[r, c]; a.imshow(im, **{"cmap": "gray", **kw}); a.set_xticks([]); a.set_yticks([]); a.set_xlabel(t, fontsize=7.5, labelpad=3)
for r, t in enumerate(["(a) Cover images", "(b) Stego-images", "(c) Absolute difference × 40", "(d) Normalised local entropy", "(e) Saliency masks (white = unchanged in the share carriers)"]): ax[r, 0].set_title(t, loc="left", fontsize=9, fontweight="bold", pad=4)
with open(f"{ROOT}/results/figure4_values.csv", "w", newline="") as h:
    w = csv.DictWriter(h, rows[0].keys()); w.writeheader(); w.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
save(fig, "Figure4")

# ESVCP — Entropy-Adaptive Multilayer LSB Embedding for Saliency-Aware Visual Cryptography

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22799609.svg)](https://doi.org/10.5281/zenodo.22799609)

Reference implementation and reproduction package for the manuscript
*"Entropy-Adaptive Multilayer LSB Embedding for Saliency-Aware Visual Cryptography with
Exact Payload Recovery."*

Every numerical value reported in the paper is produced by the scripts in `src/`
and written to `results/` as CSV. Nothing in the paper is hard-coded.

---

## Quick verification

```bash
pip install -r requirements.txt
python src/verify.py
```

Recovers the message from the four deposited stego-images using only the
stego-image and the key, and checks share recovery from the two carriers.

## Reproducing the results

Download BOSSBase v1.01 and point the scripts at the folder of `.pgm` files.

| Command | Writes | Used in |
|---|---|---|
| `python src/experiments.py --images DIR` | `payload_per_image.csv`, `matched_baselines.csv`, `ablation.csv`, `threshold_sweep.csv`, `shares.csv`, `runtime.csv` | Tables 6-12, Fig. 5 |
| `python src/steganalysis.py --images DIR` | `detection.csv` | Table 13, Fig. 5(d) |
| `python src/capacity_1000.py --images DIR` | `capacity_1000.csv` | Section 6.2 |
| `python src/keyspace.py` | `keyspace.txt`, `worked_example.txt` | Sections 4.2.3, 7.3 |
| `python src/figure1.py` ... `figure5.py` | `figures/` | Figs. 1-5 |

Test set: BOSSBase images 51-100. Detection: images 1-1000. Runtimes depend on
the machine; the published ones are from an Apple M4, one process.

## Parameters

| Parameter | Value |
|---|---|
| Key `k1` used in the experiments | 1961521564 (`x0 = k1 / 2^32`) |
| Logistic map | mu = 3.9999, 100 warm-up iterations |
| Entropy window / threshold | 7 x 7 / 0.32 of log2(32) bits |
| Header | 32-bit big-endian length, B0, first 32 keyed eligible positions |
| Plane allocation | 60 / 30 / 10 % in B0 / B1 / B2 |
| Saliency threshold | Otsu, on the cover with B0 cleared |

## Changes in the third release

1. The 32-bit length header described in the paper is now implemented.
2. The seed is derived from a 32-bit integer key.
3. Entropy is normalised by log2(32) = 5 bits. Threshold 0.32 selects exactly
   the same pixels as 0.20 did under division by 8.
4. The saliency partition is computed with B0 cleared. Before, the partition
   recomputed from a carrier differed from the sender's (mean 629 pixels per
   image), so exact share recovery needed the cover.
5. WOW, S-UNIWARD, LSB replacement and LSB matching are executed on the same
   covers and bit counts.
6. Detection experiments added.
7. The cover previously labelled BOSSBase 3 is BOSSBase 11.

## Data

Covers are from BOSSBase v1.01 (Bas, Filler and Pevny, *Break Our Steganographic
System: The Ins and Outs of Organizing BOSS*, Information Hiding 2011), created
and publicly released as a benchmark for the steganography and steganalysis
research community. The four images used in Figure 4 are IDs 1, 11, 20 and 34.
None contains an identifiable person.

`data/test_images/` holds BOSSBase images 51-100, the test set, so
`python src/experiments.py --images data/test_images` runs without the full download.
`data/secret_images/` holds BOSSBase images 1-50 from the earlier release; the current
scripts do not use them, because the messages and secrets are random bits.

Full dataset: https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip

---

## Citation

See `CITATION.cff`. Archived at Zenodo: [10.5281/zenodo.22799609](https://doi.org/10.5281/zenodo.22799609)

## License

MIT — see `LICENSE`.

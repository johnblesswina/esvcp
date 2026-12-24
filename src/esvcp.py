"""
esvcp.py - reference implementation of ESVCP (third release).

Changes relative to the second release:

  * Framed payload: a 32-bit unsigned big-endian length header is written to
    B0 at the first 32 keyed eligible positions, so the receiver needs only
    the stego-image and the key (frame_embed / frame_extract).
  * Seed: x0 = k1 / 2^32 with k1 a 32-bit integer key (seed_from_key).
  * Entropy is normalised by log2(32) = 5 bits, the maximum for an image
    restricted to planes B3..B7. The threshold 0.32 is the same cut-off
    (1.6 bits) as 0.20 under the former division by 8, so the eligible sets
    are unchanged.
  * Share carriers: saliency is computed on the cover with B0 cleared. Carrier
    embedding writes only B0, so the holders of the carriers rebuild the same
    partition without the cover.
"""
import numpy as np
from skimage.filters import threshold_otsu
from skimage.filters.rank import entropy as rank_entropy
from skimage.morphology import footprint_rectangle
from skimage.metrics import structural_similarity as ssim_fn
from scipy.ndimage import uniform_filter, gaussian_filter

MU = 3.9999
H_MAX = 5.0                               # log2(32): five planes B3..B7
H_THRESH = 0.32                           # 1.6 bits of local entropy
HEADER_BITS = 32
HIGH_PLANE_MASK = np.uint8(0xF8)          # keeps B3..B7, clears B0..B2


def seed_from_key(k1):
    """32-bit integer key -> logistic-map seed in (0,1)."""
    k1 = int(k1)
    if not 0 < k1 < 2 ** 32:
        raise ValueError("k1 must be in 1 .. 2^32-1")
    return k1 / 2.0 ** 32


def logistic_map_perm(x0, mu, N):
    if not (0 < x0 < 1):
        raise ValueError(f"seed must be in (0,1); got {x0}")
    x = x0
    for _ in range(100):
        x = mu * x * (1 - x)
    seq = np.empty(N)
    for i in range(N):
        x = mu * x * (1 - x)
        seq[i] = x
    return np.argsort(seq, kind="stable")


def entropy_map(img, win=7):
    return np.clip(rank_entropy(img, footprint_rectangle((win, win))) / H_MAX, 0, 1)


def eligibility(img, win=7):
    """FIX-2: derived from the planes MLCI never touches."""
    H = entropy_map(img & HIGH_PLANE_MASK, win)
    return H >= H_THRESH, H


def spectral_residual_saliency(img):
    im = img.astype(float) / 255.0
    F = np.fft.fft2(im)
    logA = np.log(np.abs(F) + 1)
    SR = logA - uniform_filter(logA, size=3)
    sal = np.abs(np.fft.ifft2(np.exp(SR + 1j * np.angle(F)))) ** 2
    return gaussian_filter(sal, 3)


def saliency_mask(cover):
    sal = spectral_residual_saliency(cover)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-10)
    tau = threshold_otsu(sal)
    return sal >= tau, sal, float(tau)


def _slices(L):
    n0, n1 = round(0.60 * L), round(0.30 * L)
    return n0, n1, L - n0 - n1


def embed(cover, secret_bits, key):
    M, N = cover.shape
    valid, H = eligibility(cover)
    perm = logistic_map_perm(key["mlci"], MU, M * N)
    flat_valid = valid.ravel()
    perm_valid = perm[flat_valid[perm]]
    n_eligible = len(perm_valid)

    L = min(len(secret_bits), n_eligible)
    truncated = L < len(secret_bits)
    bits = secret_bits[:L]
    idx = perm_valid[:L]
    n0, n1, n2 = _slices(L)

    out = cover.ravel().copy()

    def setbit(v, pos, b):
        m = np.uint8(1 << pos)
        return (v & ~m) | (b.astype(np.uint8) << pos)

    out[idx[:n0]] = setbit(out[idx[:n0]], 0, bits[:n0])
    out[idx[n0:n0 + n1]] = setbit(out[idx[n0:n0 + n1]], 1, bits[n0:n0 + n1])
    out[idx[n0 + n1:]] = setbit(out[idx[n0 + n1:]], 2, bits[n0 + n1:])

    return out.reshape(M, N), dict(n_eligible=n_eligible, n_embedded=L,
                                   truncated=truncated, H=H, valid=valid)


def extract(stego, key, n_bits):
    """FIX-1 + FIX-2: index rebuilt from the stego alone, no cover needed."""
    M, N = stego.shape
    valid, _ = eligibility(stego)
    perm = logistic_map_perm(key["mlci"], MU, M * N)
    flat_valid = valid.ravel()
    perm_valid = perm[flat_valid[perm]]

    L = min(n_bits, len(perm_valid))
    idx = perm_valid[:L]
    n0, n1, _ = _slices(L)
    f = stego.ravel()
    out = np.empty(L, np.uint8)
    out[:n0] = (f[idx[:n0]] >> 0) & 1
    out[n0:n0 + n1] = (f[idx[n0:n0 + n1]] >> 1) & 1
    out[n0 + n1:] = (f[idx[n0 + n1:]] >> 2) & 1
    return out


def _keyed_eligible(img, k1):
    valid, _ = eligibility(img)
    perm = logistic_map_perm(seed_from_key(k1), MU, img.size)
    return perm[valid.ravel()[perm]]


def _put(flat, idx, plane, bits):
    m = np.uint8(1 << plane)
    flat[idx] = (flat[idx] & ~m) | (bits.astype(np.uint8) << plane)


def frame_embed(cover, bits, k1, planes="60/30/10"):
    """[32-bit header L][L payload bits]; payload cut to the net capacity."""
    seq = _keyed_eligible(cover, k1)
    if len(seq) <= HEADER_BITS:
        raise ValueError("cover has no net capacity")
    L = min(len(bits), len(seq) - HEADER_BITS)
    head = np.unpackbits(np.array([L], ">u4").view(np.uint8))
    out = cover.ravel().copy()
    _put(out, seq[:HEADER_BITS], 0, head)
    idx, b = seq[HEADER_BITS:HEADER_BITS + L], np.asarray(bits[:L])
    n0, n1, _ = _slices(L) if planes == "60/30/10" else (L, 0, 0)
    _put(out, idx[:n0], 0, b[:n0])
    _put(out, idx[n0:n0 + n1], 1, b[n0:n0 + n1])
    _put(out, idx[n0 + n1:], 2, b[n0 + n1:])
    return out.reshape(cover.shape), dict(
        n_eligible=len(seq), net_capacity=len(seq) - HEADER_BITS,
        n_embedded=L, truncated=L < len(bits))


def frame_extract(stego, k1):
    """Uses the stego-image and k1 only."""
    seq, f = _keyed_eligible(stego, k1), stego.ravel()
    L = int(np.packbits(f[seq[:HEADER_BITS]] & 1).view(">u4")[0])
    if L > len(seq) - HEADER_BITS:
        raise ValueError("invalid header: wrong key or altered image")
    idx = seq[HEADER_BITS:HEADER_BITS + L]
    n0, n1, _ = _slices(L)
    return np.concatenate([f[idx[:n0]] & 1, (f[idx[n0:n0 + n1]] >> 1) & 1,
                           (f[idx[n0 + n1:]] >> 2) & 1]).astype(np.uint8)


def free_set(img):
    """Raster indices of the non-salient pixels; invariant to changes in B0."""
    sal, _, tau = saliency_mask(img & np.uint8(0xFE))
    return np.flatnonzero(~sal.ravel()), sal, tau


def share_embed(cover, secret_bits, rng):
    """secret_bits fills the free set in raster order; zero-padded if short.
    rng must be a cryptographic generator in deployment; experiments pass a
    seeded generator so that results can be reproduced."""
    idx, sal, tau = free_set(cover)
    if len(secret_bits) > len(idx):
        raise ValueError("secret exceeds share capacity")
    s = np.zeros(len(idx), np.uint8)
    s[:len(secret_bits)] = secret_bits
    v1 = rng.integers(0, 2, len(idx)).astype(np.uint8)
    out = []
    for v in (v1, v1 ^ s):
        c = cover.ravel().copy()
        _put(c, idx, 0, v)
        out.append(c.reshape(cover.shape))
    return out[0], out[1], sal, tau


def share_recover(c1, c2):
    """Uses the two carriers only."""
    idx, _, _ = free_set(c1)
    return (c1.ravel()[idx] ^ c2.ravel()[idx]) & 1


def metrics(a, b):
    a, b = a.astype(float), b.astype(float)
    mse = np.mean((a - b) ** 2)
    psnr = np.inf if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    return psnr, ssim_fn(a.astype(np.uint8), b.astype(np.uint8), data_range=255)

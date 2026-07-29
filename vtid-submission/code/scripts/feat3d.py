"""
3D extensions of the five texture features used in the article.

For each 2D method we keep the same mathematical core but replace the 2D
neighbourhood by its volumetric counterpart:

  fos3d_energy       — local energy in a (w,w,w) box (uniform_filter on x^2)
  lte3d_ll           — convolution with the 3D Laws kernel L⊗L⊗L (k=7)
  autocorr3d_b3      — block-based 3D spatial autocorrelation (b=3)
  kmeans3d_k3        — k-means k=3 on voxel intensities (global, not per-layer)
  gmm3d_ink          — GMM-3 on voxel intensities, posterior of highest-mean
                       Gaussian = ink probability
  mrf3d_icm          — GMM data + Potts prior with 6-connectivity (3D ICM)
  ngtdm3d_busyness   — per-voxel |I − A| busyness map, A = mean of
                       (2d+1)³ neighbours excluding the centre voxel
                       (Amadasun & King, 3D extension)

All functions take and return float volumes (D, H, W).  The caller is
responsible for normalising / saving to uint8.

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
import numpy as np
from scipy import ndimage, signal
from sklearn.mixture import GaussianMixture


# ── helpers ────────────────────────────────────────────────────────────
def _outer3(a, b, c):
    """Three-way outer product → (len(a), len(b), len(c)) tensor."""
    return np.einsum("i,j,k->ijk", a, b, c)


# ── 1. FOS 3D energy ──────────────────────────────────────────────────
def fos3d_energy(volume, window_size=5):
    """Local energy E[x^2] inside a (w,w,w) box."""
    v = volume.astype(np.float64) / 255.0
    return ndimage.uniform_filter(v ** 2, size=window_size, mode="reflect")


# ── 2. Laws 3D LL (kernel k=7) ────────────────────────────────────────
def _laws_L7():
    return np.array([1, 6, 15, 20, 15, 6, 1], dtype=np.float64)


def lte3d_ll(volume, kernel_size=7):
    """Convolve volume with the 3D Laws kernel L⊗L⊗L; absolute response."""
    if kernel_size != 7:
        raise NotImplementedError("only k=7 is wired here")
    L = _laws_L7()
    K = _outer3(L, L, L)
    v = volume.astype(np.float64) / 255.0
    return np.abs(ndimage.convolve(v, K, mode="reflect"))


# ── 3. Block-based 3D autocorrelation ─────────────────────────────────
def autocorr3d(volume, block_size=3):
    """3D extension of the UTIA-FIT14 block-based ACF (default b=3).

    For every (b,b,b) block we sum element-wise products of the block with
    its (k,l,m)-circularly shifted copy for every (k,l,m) in [0,b)^3 and
    place the result back at offset (k,l,m) inside the block.
    """
    D, H, W = volume.shape
    b = block_size
    vol = volume.astype(np.float64)
    norm_factor = 1.0 / (b ** 3)  # per-block mean, literature standard

    gD = (D // b) * b
    gH = (H // b) * b
    gW = (W // b) * b
    vol_c = vol[:gD, :gH, :gW]

    feat = np.zeros((D, H, W), dtype=np.float32)
    nD, nH, nW = gD // b, gH // b, gW // b
    blocks = vol_c.reshape(nD, b, nH, b, nW, b).transpose(0, 2, 4, 1, 3, 5)

    for k in range(b):
        for l in range(b):
            for m in range(b):
                shifted = np.roll(np.roll(np.roll(blocks, -k, axis=3),
                                          -l, axis=4), -m, axis=5)
                acf = np.sum(blocks * shifted, axis=(3, 4, 5)) * norm_factor
                feat[k:gD:b, l:gH:b, m:gW:b] = acf
    return feat


# ── 4. K-means k=3 on voxel intensities (global) ──────────────────────
def kmeans3d_ink(volume, k=3, max_iter=50, sample=200_000, seed=42):
    """Global k-means on voxel intensities; output binary volume = 1 where
    voxel belongs to the highest-mean cluster (= ink in CT)."""
    import cv2
    rng = np.random.default_rng(seed)
    flat = volume.astype(np.float32).ravel()
    if flat.size > sample:
        idx = rng.choice(flat.size, sample, replace=False)
        sub = flat[idx].reshape(-1, 1)
    else:
        sub = flat.reshape(-1, 1)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, max_iter, 1.0)
    _, _, centers = cv2.kmeans(sub, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    centers = centers.ravel()
    ink_idx = int(np.argmax(centers))
    # Assign every voxel to nearest centre.
    full = volume.astype(np.float32).reshape(-1, 1)
    dist = np.abs(full - centers[None, :])
    labels = np.argmin(dist, axis=1).reshape(volume.shape)
    return (labels == ink_idx).astype(np.float32)


# ── 5. GMM-3 on voxel intensities (global) → ink posterior ────────────
def gmm3d_ink(volume, n_components=3, sample=200_000, seed=42):
    """Fit a 3-component GMM on voxel intensities (sub-sampled); return the
    posterior probability of the highest-mean Gaussian for every voxel."""
    rng = np.random.default_rng(seed)
    flat = volume.astype(np.float64).ravel()
    if flat.size > sample:
        idx = rng.choice(flat.size, sample, replace=False)
        sub = flat[idx].reshape(-1, 1)
    else:
        sub = flat.reshape(-1, 1)
    gmm = GaussianMixture(n_components=n_components, covariance_type="full",
                          max_iter=200, random_state=seed)
    gmm.fit(sub)
    means = gmm.means_.ravel()
    ink = int(np.argmax(means))
    posteriors = gmm.predict_proba(flat.reshape(-1, 1))[:, ink]
    return posteriors.reshape(volume.shape).astype(np.float32)


# ── 6. 3D MRF-ICM with 6-connectivity ─────────────────────────────────
def mrf3d_icm(volume, beta=5.0, n_iter=10, n_components=3, seed=42):
    """3D Markov-random-field MAP estimate with Potts prior (6-connectivity).

    Data term: log-posterior of a 3-component GMM fitted on voxel intensities
    (same as gmm3d_ink).  Smoothness term: −β × #(disagreeing 6-neighbours).
    The ink class is the highest-mean Gaussian.  Output: binary volume,
    1 = ink under the MAP labelling.
    """
    rng = np.random.default_rng(seed)
    flat = volume.astype(np.float64).ravel()
    sample = min(200_000, flat.size)
    idx = rng.choice(flat.size, sample, replace=False)
    sub = flat[idx].reshape(-1, 1)
    gmm = GaussianMixture(n_components=n_components, covariance_type="full",
                          max_iter=200, random_state=seed)
    gmm.fit(sub)
    means = gmm.means_.ravel()
    ink_idx = int(np.argmax(means))

    # Per-voxel data energies = -log p(x | k) - log π_k  (drop constants)
    log_post = gmm._estimate_weighted_log_prob(flat.reshape(-1, 1))  # (N, K)
    data_energy = (-log_post).reshape(*volume.shape, n_components)
    labels = np.argmin(data_energy, axis=-1).astype(np.int32)

    offsets = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0),
               (0, 0, -1), (0, 0, 1)]
    for _ in range(n_iter):
        # For each label k, count how many 6-neighbours equal k.
        same_count = np.zeros((*volume.shape, n_components), dtype=np.float32)
        for k in range(n_components):
            mask = (labels == k).astype(np.float32)
            n_same = np.zeros_like(mask)
            for dz, dy, dx in offsets:
                n_same += np.roll(np.roll(np.roll(mask, dz, axis=0),
                                          dy, axis=1), dx, axis=2)
            same_count[..., k] = n_same
        # Energy per label = data − β × same
        energy = data_energy - beta * same_count
        new_labels = np.argmin(energy, axis=-1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

    return (labels == ink_idx).astype(np.float32)


# ── 7. NGTDM (Neighbourhood Gray Tone Difference) 3D busyness ─────────
def ngtdm3d_busyness(volume, distance=1):
    """Per-voxel NGTDM difference map |I(x) − A(x)| in 3D.

    A(x) is the mean of (2d+1)³ neighbours excluding the centre voxel.
    Output highlights voxels that deviate from their local 3D mean: the
    direct volumetric analogue of the 2D NGTDM busyness map of
    Amadasun & King (1989).
    """
    v = volume.astype(np.float64)
    ks = 2 * distance + 1
    kernel = np.ones((ks, ks, ks), dtype=np.float64)
    kernel[distance, distance, distance] = 0.0
    kernel /= kernel.sum()
    A = ndimage.convolve(v, kernel, mode="reflect")
    return np.abs(v - A).astype(np.float32)

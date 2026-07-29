"""
Detect candidate papyrus-surface depths from a per-layer profile.

A volume often contains 2-3 overlapping papyrus sheets; each sheet appears
as a local maximum in the per-layer mean (or coherence) profile.  This
module extracts those peaks and returns per-surface Gaussian weights that
can be plugged into either the 2-D depth-weighted PCA (replacing the fixed
σ=10, ℓ₀=33 prior) or the 3-D z-projection.

Public API:
    detect_surfaces(volume, ...)
        → list of dicts: {l0, sigL, sigR, weights, score}

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks, peak_widths


def _profile_mean(volume, fg_mask=None):
    D = volume.shape[0]
    if fg_mask is not None and fg_mask.any():
        return np.array([volume[z][fg_mask].mean() for z in range(D)],
                        dtype=np.float64)
    return np.array([volume[z].mean() for z in range(D)], dtype=np.float64)


def _layer_coherence(layer, fg_mask=None):
    if fg_mask is not None and fg_mask.any():
        vals = layer[fg_mask]
        p75 = int(np.quantile(vals, 0.75))
    else:
        p75 = int(np.quantile(layer, 0.75))
    above = layer > p75
    if fg_mask is not None:
        above = above & fg_mask
    n = above.sum()
    if n == 0:
        return 0.0
    nh = (above[:, 1:] & above[:, :-1]).sum() * 2
    nv = (above[1:, :] & above[:-1, :]).sum() * 2
    return float(nh + nv) / (4.0 * n)


def _profile_quality(volume, fg_mask=None):
    """Smart-Gaussian-style quality: norm(mean) × coherence per layer."""
    D = volume.shape[0]
    means = _profile_mean(volume, fg_mask)
    coh = np.array([_layer_coherence(volume[z], fg_mask) for z in range(D)],
                   dtype=np.float64)
    s_max, s_min = means.max(), means.min()
    norm = (means - s_min) / max(s_max - s_min, 1e-12)
    return norm * coh


def _asymmetric_sigma(profile, l0):
    """Intensity-weighted std-dev of layer positions on each side of l0
    (matches the viewer's auto-σ logic)."""
    D = len(profile)
    z = np.arange(D, dtype=np.float64)
    dz = z - l0
    w = np.maximum(profile, 0.0)
    L = z <= l0
    R = z >= l0
    sumL, sumR = w[L].sum(), w[R].sum()
    sigL = (np.sqrt(max(0.0, (w[L] * dz[L] ** 2).sum() / sumL
                        - ((w[L] * dz[L]).sum() / sumL) ** 2))) if sumL > 0 else 5.0
    sigR = (np.sqrt(max(0.0, (w[R] * dz[R] ** 2).sum() / sumR
                        - ((w[R] * dz[R]).sum() / sumR) ** 2))) if sumR > 0 else 5.0
    return max(2.0, sigL), max(2.0, sigR)


def detect_surfaces(volume, fg_mask=None, max_surfaces=None,
                    min_distance=5, prominence_frac=0.03,
                    ratio_to_max=0.10, edge_margin=2,
                    fwhm_min=3.0, fwhm_max=25.0,
                    profile_kind="quality"):
    """Locate papyrus-surface peaks in a per-layer profile.

    The number of surfaces is determined adaptively: every peak with
    prominence ≥ ``ratio_to_max`` × the strongest peak's prominence is
    kept, subject to an absolute floor of ``prominence_frac`` × profile
    range and an ``edge_margin`` rejection of peaks that hug the profile
    boundary.

    Parameters
    ----------
    volume : (D, H, W) uint8
    fg_mask : optional (H, W) bool
    max_surfaces : optional hard cap (None ⇒ no cap)
    min_distance : minimum z-separation between accepted peaks (layers)
    prominence_frac : absolute prominence floor as fraction of profile range
    ratio_to_max : adaptive cutoff: keep peaks whose prominence is at
                   least this fraction of the strongest peak's prominence
    edge_margin : drop peaks within `edge_margin` layers of either end
    profile_kind : "quality" | "mean" | "coherence"

    Returns
    -------
    surfaces : list[dict] sorted shallowest → deepest
        l0, sigL, sigR, weights, score
    """
    D = volume.shape[0]
    if profile_kind == "mean":
        profile = _profile_mean(volume, fg_mask)
    elif profile_kind == "coherence":
        profile = np.array([_layer_coherence(volume[z], fg_mask)
                            for z in range(D)])
    else:
        profile = _profile_quality(volume, fg_mask)

    p_range = profile.max() - profile.min()
    if p_range <= 0:
        return []

    peaks, props = find_peaks(profile,
                              distance=min_distance,
                              prominence=prominence_frac * p_range)
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(profile))])
        props = {"prominences": np.array([profile[peaks[0]] - profile.min()])}

    proms = props["prominences"]

    # 1. Edge filter
    keep = (peaks >= edge_margin) & (peaks < D - edge_margin)
    peaks, proms = peaks[keep], proms[keep]
    if len(peaks) == 0:
        return []

    # 2. FWHM filter: drop sliver-thin or drift-wide peaks
    fwhms = peak_widths(profile, peaks, rel_height=0.5)[0]
    keep = (fwhms >= fwhm_min) & (fwhms <= fwhm_max)
    peaks, proms, fwhms = peaks[keep], proms[keep], fwhms[keep]
    if len(peaks) == 0:
        return []

    # 3. Adaptive ratio gate against the strongest peak
    p_max = proms.max()
    keep = proms >= ratio_to_max * p_max
    peaks, proms, fwhms = peaks[keep], proms[keep], fwhms[keep]

    # 4. Optional hard cap
    if max_surfaces is not None and len(peaks) > max_surfaces:
        order = np.argsort(proms)[::-1][:max_surfaces]
        peaks, proms, fwhms = peaks[order], proms[order], fwhms[order]

    # Sort shallowest → deepest
    sort_idx = np.argsort(peaks)
    peaks = peaks[sort_idx]
    proms = proms[sort_idx]
    fwhms = fwhms[sort_idx]

    z = np.arange(D, dtype=np.float64)
    surfaces = []
    for l0, score, fwhm in zip(peaks, proms, fwhms):
        sigL, sigR = _asymmetric_sigma(profile, int(l0))
        dz = z - l0
        w = np.where(z <= l0,
                     np.exp(-(dz ** 2) / (2 * sigL ** 2)),
                     np.exp(-(dz ** 2) / (2 * sigR ** 2)))
        surfaces.append({
            "l0": int(l0),
            "sigL": float(sigL),
            "sigR": float(sigR),
            "fwhm": float(fwhm),
            "weights": w.astype(np.float32),
            "score": float(score),
        })
    return surfaces

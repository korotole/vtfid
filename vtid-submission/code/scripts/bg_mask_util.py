"""Shared CT-background masking helper for the 2-D ablation scripts.

The segment's flat_mask.png is the authoritative segment footprint:
non-zero where papyrus, zero outside.  This helper loads it, crops to
an arbitrary (top, left, height, width) region and returns a boolean
mask (True = papyrus).

Also provides `substrate_mask_fine` — a void detector whose
minimum-component size is given as an absolute pixel count rather
than a fraction of the image area, so the same parameters work on
both letter crops and the full segment.

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from pathlib import Path
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SEG_ID = "20241108120732"
MASK_PATH = REPO / "data" / "full_segment" / f"{SEG_ID}_flat_mask.png"


def load_segment_mask(top=0, left=0, height=None, width=None):
    if not MASK_PATH.exists():
        raise FileNotFoundError(
            f"Full-segment mask not found at {MASK_PATH}.  Download "
            f"the segment {SEG_ID} files into data/full_segment/ "
            f"(see data_layout.md)."
        )
    m = np.array(Image.open(MASK_PATH).convert("L"))
    H, W = m.shape
    if height is None: height = H - top
    if width is None: width = W - left
    return (m[top:top + height, left:left + width] > 0)


def substrate_mask_fine(pred, tau_strict=3.5, tau_loose=4.0,
                        min_pixels=512, close_radius=5, disk_radius=5,
                        roi_mask=None):
    """Hysteresis-thresholded local-entropy void detector.

    Same algorithm as _regen_headline_collages.substrate_mask, but
    `min_pixels` is an absolute pixel count and an optional `roi_mask`
    confines the entropy computation / connected-component cleanup to
    the segment footprint (entropy outside the segment would otherwise
    leak across the segment boundary and inject spurious void seeds).
    """
    from skimage.filters.rank import entropy as sk_entropy
    from skimage.morphology import disk, remove_small_objects, closing, reconstruction
    pred_in = pred.copy()
    if roi_mask is not None:
        pred_in[~roi_mask] = 0
    ent = sk_entropy(pred_in, disk(disk_radius)).astype(np.float64)
    if roi_mask is not None:
        ent[~roi_mask] = tau_loose + 1.0   # mark bg as definitely non-void
    strict = ent < tau_strict
    seed = remove_small_objects(strict, min_size=min_pixels)
    if not seed.any():
        return np.ones_like(pred, dtype=bool)
    loose = ent < tau_loose
    void = reconstruction(seed.astype(np.uint8),
                          loose.astype(np.uint8),
                          method="dilation").astype(bool)
    void = closing(void, disk(close_radius))
    return ~void


def paint_jet_clean(pred, T_s, seg_mask):
    """Jet panel with no void/RX overlays: pred above T_s coloured by
    the jet colormap, everything else (pred < T_s, plus segment
    background) black."""
    import cv2
    jet = cv2.applyColorMap(pred, cv2.COLORMAP_JET)
    jet[pred < T_s] = 0
    jet[~seg_mask] = 0
    return jet


def paint_outputs(pred, T_s, sub, rx_mask, seg_mask):
    """Build the three output panels with CT-background painted out.

    Returns (gray_out, jet_out, binary_out).
      - gray_out: pred where seg_mask, else 255 (white) — matches the
        article's left/centre data panels.
      - jet_out:  jet of pred above T_s where seg_mask; void = cyan,
        RX = magenta; outside-segment pixels remain black.
      - binary_out: (pred >= T_s) & seg_mask, scaled to 0/255.
    """
    import cv2

    gray_out = pred.copy()
    gray_out[~seg_mask] = 255

    jet_out = cv2.applyColorMap(pred, cv2.COLORMAP_JET)
    jet_out[pred < T_s] = 0
    void_in_seg = (~sub) & seg_mask
    rx_in_seg = rx_mask & seg_mask
    if void_in_seg.any():
        jet_out[void_in_seg] = (255, 255, 0)
    if rx_in_seg.any():
        jet_out[rx_in_seg] = (255, 0, 255)
    jet_out[~seg_mask] = 0

    binary_out = (((pred >= T_s) & seg_mask).astype(np.uint8)) * 255
    return gray_out, jet_out, binary_out

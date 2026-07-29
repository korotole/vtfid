#!/usr/bin/env python3
"""ACF3D b=2 ONLY variant of _run_wide_band_3d_l0_21.py.

3573x736 wide-band crop on the full segment at (LEFT_X=1198,
TOP_Y=1423), layers z=0..21, uniform per-column max projection,
soft MRF-ICM, adaptive T_s = mu + 0.5 * sigma on the full
prediction after RX-1%.

Output: out/wide_band_3d_l0_21_acf2/

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from pathlib import Path
import sys, time, json
import numpy as np
import cv2
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO))

import bg_mask_util as bgu
from feat3d import autocorr3d

SEG_ID = "20241108120732"
LAYERS_DIR = REPO / "data" / "full_segment" / "layers"

LEFT_X = 1198
TOP_Y  = 1423
SEG_W  = 4771
WIDTH  = SEG_W - LEFT_X   # 3573
HEIGHT = 736
Z_RANGE = range(0, 22)
N_USED  = len(Z_RANGE)
T_K = 0.5
RX_CUT = 0.01

OUT_DIR = REPO / "out" / "wide_band_3d_l0_21_acf2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def norm8(x):
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-12:
        return np.zeros_like(x, dtype=np.uint8)
    return ((x - mn) / (mx - mn) * 255).astype(np.uint8)


def adaptive_T(pred_u8, seg_mask):
    pred = pred_u8[seg_mask].astype(np.float64).ravel()
    if pred.size == 0:
        return 128
    mu, sd = pred.mean(), max(pred.std(), 1e-9)
    z = np.abs(pred - mu) / sd
    thr_z = float(np.quantile(z, 1.0 - RX_CUT))
    kept = pred[z <= thr_z]
    return int(np.clip(round(kept.mean() + T_K * kept.std()), 0, 255))


def main():
    t0 = time.time()
    print(f"region: {WIDTH}x{HEIGHT}+{LEFT_X}+{TOP_Y}  layers z=0..21  ACF2 only")

    t = time.time()
    vol = np.zeros((N_USED, HEIGHT, WIDTH), dtype=np.uint8)
    for i, z in enumerate(Z_RANGE):
        im = np.array(Image.open(LAYERS_DIR / f"{z:02d}.jpg").convert("L"))
        vol[i] = im[TOP_Y:TOP_Y + HEIGHT, LEFT_X:LEFT_X + WIDTH]
    print(f"  loaded sub-volume {vol.shape} in {time.time()-t:.1f}s")

    t = time.time()
    feat = norm8(autocorr3d(vol, block_size=2)).astype(np.float32)
    print(f"  autocorr3d_b2  {time.time()-t:.1f}s")
    del vol

    t = time.time()
    proj = feat.max(axis=0)
    del feat
    p01 = np.clip(proj, 0, 255) / 255.0
    del proj
    from per_peak_fusion import mrf_smooth_soft
    p01 = mrf_smooth_soft(p01)
    pred = np.clip(p01 * 255.0, 0, 255).astype(np.uint8)
    print(f"  projection + MRF  {time.time()-t:.1f}s")

    seg_mask = bgu.load_segment_mask(top=TOP_Y, left=LEFT_X,
                                     height=HEIGHT, width=WIDTH)
    T_s = adaptive_T(pred, seg_mask)
    print(f"  T_s={T_s}  seg={100*seg_mask.mean():.1f}%")

    gray_out  = pred.copy(); gray_out[~seg_mask] = 255
    jet_clean = bgu.paint_jet_clean(pred, T_s, seg_mask)
    binary    = (((pred >= T_s) & seg_mask).astype(np.uint8) * 255)
    cv2.imwrite(str(OUT_DIR / "acf2_band_gray.png"), gray_out)
    cv2.imwrite(str(OUT_DIR / f"acf2_band_jet_T{T_s}.png"), jet_clean)
    cv2.imwrite(str(OUT_DIR / f"acf2_band_binary_T{T_s}.png"), binary)

    meta = {
        "region_geometry": f"{WIDTH}x{HEIGHT}+{LEFT_X}+{TOP_Y}",
        "layer_range": [0, 21],
        "features": ["autocorr3d_b2"],
        "z_aggregation": "per-column max (no depth prior)",
        "T_s": int(T_s),
    }
    with open(OUT_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"DONE in {time.time()-t0:.0f}s  outputs: {OUT_DIR}")


if __name__ == "__main__":
    main()

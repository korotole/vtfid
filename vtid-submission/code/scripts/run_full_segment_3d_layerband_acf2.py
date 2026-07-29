#!/usr/bin/env python3
"""ACF3D b=2 ONLY variant of _run_full_segment_3d_layerband.py.

No fusion: the single 3-D operator response is projected by per-column
max within [z0, z1], smoothed by soft MRF-ICM, then binarised at the
adaptive T_s = mu + 0.5 * sigma computed on the FULL prediction after
the Reed--Xiaoli 1% trim (no substrate / entropy gate — matches the
submission pipeline).

Outputs (exp/1/full-segment-3d-l<z0>-<z1>-acf2/):
  acf2_3d_gray.png
  acf2_3d_jet_T<N>.png        # clean jet (no cyan / magenta)
  acf2_3d_binary_T<N>.png
  meta.json

Usage: python ... 0 20   |   ... 21 43   |   ... 44 64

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

import per_peak_fusion as ppf
import bg_mask_util as bgu
from feat3d import autocorr3d

SEG_ID = "20241108120732"
LAYERS_DIR = REPO / "data" / "full_segment" / "layers"
SEG_W, SEG_H = 4771, 7414
T_K = 0.5
RX_CUT = 0.01


def autocorr3d_f32(volume_u8, b=2):
    return autocorr3d(volume_u8, block_size=b).astype(np.float32)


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


def paint_gray_clean(pred, seg_mask):
    out = pred.copy()
    out[~seg_mask] = 255
    return out


def paint_binary_clean(pred, T_s, seg_mask):
    return (((pred >= T_s) & seg_mask).astype(np.uint8) * 255)


def run(z0, z1):
    Z_RANGE = range(z0, z1 + 1)
    N_USED = len(Z_RANGE)
    OUT_DIR = REPO / "out" / f"full-segment-3d-l{z0}-{z1}-acf2"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"=== ACF2-only 3-D layer band z={z0}..{z1} ({N_USED} layers) ===")
    print(f"output: {OUT_DIR}")

    t = time.time()
    vol = np.zeros((N_USED, SEG_H, SEG_W), dtype=np.uint8)
    for i, z in enumerate(Z_RANGE):
        vol[i] = np.array(Image.open(LAYERS_DIR / f"{z:02d}.jpg").convert("L"))
    print(f"  loaded sub-volume {vol.shape} "
          f"({vol.nbytes/1e9:.2f} GB) in {time.time()-t:.1f}s")

    t = time.time()
    feat = autocorr3d_f32(vol, 2)
    u8 = norm8(feat)
    del feat
    accum = u8.astype(np.float32)
    del u8
    print(f"  autocorr3d_b2  {time.time()-t:.1f}s")
    del vol

    t = time.time()
    proj = accum.max(axis=0)
    del accum
    p01 = np.clip(proj, 0, 255) / 255.0
    del proj
    p01 = ppf.mrf_smooth_soft(p01)
    pred = np.clip(p01 * 255.0, 0, 255).astype(np.uint8)
    del p01
    print(f"  projection + MRF  {time.time()-t:.1f}s")

    seg_mask = bgu.load_segment_mask()
    T_s = adaptive_T(pred, seg_mask)
    print(f"  T_s={T_s}  seg={100*seg_mask.mean():.1f}%")

    gray_out   = paint_gray_clean(pred, seg_mask)
    jet_clean  = bgu.paint_jet_clean(pred, T_s, seg_mask)
    binary_out = paint_binary_clean(pred, T_s, seg_mask)
    cv2.imwrite(str(OUT_DIR / "acf2_3d_gray.png"), gray_out)
    cv2.imwrite(str(OUT_DIR / f"acf2_3d_jet_T{T_s}.png"), jet_clean)
    cv2.imwrite(str(OUT_DIR / f"acf2_3d_binary_T{T_s}.png"), binary_out)

    meta = {
        "region_geometry": f"{SEG_W}x{SEG_H}+0+0  (full segment)",
        "layer_range": [int(z0), int(z1)],
        "n_layers": int(N_USED),
        "features": ["autocorr3d_b2"],
        "z_aggregation": "per-column max (no depth prior)",
        "T_s": int(T_s),
    }
    with open(OUT_DIR / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"DONE in {time.time()-t0:.0f}s\n")


if __name__ == "__main__":
    z0 = int(sys.argv[1]); z1 = int(sys.argv[2])
    run(z0, z1)

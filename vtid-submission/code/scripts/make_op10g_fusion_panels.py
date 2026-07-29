#!/usr/bin/env python3
"""Generate fusion panels for journal Fig. 6 (specimen 10-gamma).

Outputs (articles/journal/img/):
  op10g_fos_jet.png       — FOS3D, bracket-gated Gaussian projection
  op10g_laws_jet.png      — LTE3D LL k=7
  op10g_acf2_jet.png      — ACF3D b=2
  op10g_fused_jet.png     — mean fusion of FOS+LTE+ACF_b2, jet
  op10g_fused_gray.png    — same fusion, greyscale
  op10g_thresh_gt.png     — binary fused > T_s, GT contour overlay

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
import feat3d
import detect_surfaces as DS

SPEC = "10-gamma"
LAYERS_DIR = REPO / "data" / "layers" / SPEC
MASK_PATH  = REPO / "data" / "masks" / f"{SPEC}_mask.png"
OUT_DIR    = REPO / "out"
N_LAYERS = 65
SIGMA = 15.0
T_K = 0.5
RX_CUT = 0.01


def load_volume() -> np.ndarray:
    vol = None
    for z in range(N_LAYERS):
        arr = np.array(Image.open(LAYERS_DIR / f"{z:02d}_{SPEC}.jpg").convert("L"))
        if vol is None:
            vol = np.zeros((N_LAYERS, *arr.shape), dtype=np.uint8)
        vol[z] = arr
    return vol


def bracket_gated_weights(vol: np.ndarray, l0: int) -> np.ndarray:
    mu = vol.astype(np.float32).mean(axis=(1, 2))
    zL = l0
    while zL > 0 and mu[zL - 1] <= mu[zL]:
        zL -= 1
    zR = l0
    while zR < N_LAYERS - 1 and mu[zR + 1] <= mu[zR]:
        zR += 1
    zs = np.arange(N_LAYERS)
    w = np.exp(-((zs - l0) ** 2) / (2 * SIGMA ** 2))
    w = w * ((zs >= zL) & (zs <= zR))
    return w, zL, zR


def project_per_peak(feat: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (feat.astype(np.float32) * w.astype(np.float32)[:, None, None]).max(axis=0)


def norm01(x: np.ndarray) -> np.ndarray:
    mn, mx = float(x.min()), float(x.max())
    return (x.astype(np.float32) - mn) / max(mx - mn, 1e-12)


def save_jet(arr: np.ndarray, path: Path) -> None:
    u8 = (norm01(arr) * 255).astype(np.uint8)
    cv2.imwrite(str(path), cv2.applyColorMap(u8, cv2.COLORMAP_JET))


def save_gray(arr: np.ndarray, path: Path) -> None:
    u8 = (norm01(arr) * 255).astype(np.uint8)
    cv2.imwrite(str(path), u8)


def adaptive_threshold(pred: np.ndarray, rx_cut: float = RX_CUT) -> float:
    mu, sd = float(pred.mean()), float(pred.std())
    z = np.abs(pred - mu) / max(sd, 1e-12)
    qcut = float(np.quantile(z, 1.0 - rx_cut))
    mask = z <= qcut
    mu_t = float(pred[mask].mean())
    sd_t = float(pred[mask].std())
    return mu_t + T_K * sd_t


def threshold_with_gt(pred: np.ndarray, mask: np.ndarray, T_s: float, path: Path) -> None:
    binary = (pred >= T_s).astype(np.uint8) * 255
    rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(mask.astype(np.uint8) * 255,
                                   cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, contours, -1, (0, 0, 255), 3)  # red — outer + holes
    cv2.imwrite(str(path), rgb)


def main() -> None:
    print(f"loading {SPEC} volume ...", flush=True)
    vol = load_volume()
    D, H, W = vol.shape
    print(f"  shape = {D}x{H}x{W}")

    print("3D operators ...", flush=True)
    t = time.time(); fos  = feat3d.fos3d_energy(vol, 5);     print(f"  fos   {time.time()-t:.1f}s")
    t = time.time(); laws = feat3d.lte3d_ll(vol, 7);         print(f"  laws  {time.time()-t:.1f}s")
    t = time.time(); acf2 = feat3d.autocorr3d(vol, 2);       print(f"  acf2  {time.time()-t:.1f}s")

    print("peak + bracket ...", flush=True)
    surfaces = DS.detect_surfaces(vol)
    best = max(surfaces, key=lambda s: s["score"])
    l0 = int(best["l0"])
    w, zL, zR = bracket_gated_weights(vol, l0)
    print(f"  l0={l0}  bracket=[{zL},{zR}]  weight_sum={w.sum():.3f}")

    print("project + fuse ...", flush=True)
    proj_fos  = project_per_peak(fos,  w)
    proj_laws = project_per_peak(laws, w)
    proj_acf2 = project_per_peak(acf2, w)
    fused_vol = (norm01(fos) + norm01(laws) + norm01(acf2)) / 3.0
    proj_fused = project_per_peak(fused_vol, w)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_jet(proj_fos,   OUT_DIR / "op10g_fos_jet.png")
    save_jet(proj_laws,  OUT_DIR / "op10g_laws_jet.png")
    save_jet(proj_acf2,  OUT_DIR / "op10g_acf2_jet.png")
    save_jet(proj_fused, OUT_DIR / "op10g_fused_jet.png")
    save_gray(proj_fused, OUT_DIR / "op10g_fused_gray.png")

    T_s = adaptive_threshold(norm01(proj_fused) * 255.0)
    print(f"  T_s = {T_s:.2f}")
    mask = np.array(Image.open(MASK_PATH)).astype(bool)
    threshold_with_gt((norm01(proj_fused) * 255.0).astype(np.float32),
                      mask, T_s, OUT_DIR / "op10g_thresh_gt.png")

    print("done.")
    for name in ("fos", "laws", "acf2", "fused_jet", "fused_gray", "thresh_gt"):
        fn = "op10g_" + (name if "_" in name else f"{name}_jet") + ".png"
        p = OUT_DIR / fn
        if p.exists():
            print(f"  {fn}  {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()

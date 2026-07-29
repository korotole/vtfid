#!/usr/bin/env python3
"""5x5 collage of all 25 specimens, sorted by descending Fusion MCC,
each tile = binarised headline prediction (>= T_s), GT mask contour in
red (1 px), boundary delta=4 band overlaid in orange (semi-transparent).

Pipeline identical to _bench_corpus_per_op.py: FOS+LTE+ACF_b2 fusion,
peak-anchored normal projection, MRF-ICM (beta=2.5, 10 iter),
adaptive T_s = mu + 0.5*sigma after RX-1% trim.

Output:
  articles/journal/img/best25_thresh_grid.png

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
import scipy.ndimage as nd

REPO = Path(__file__).resolve().parents[1]
import feat3d
import detect_surfaces as DS

SPECIMENS = [
    "1-pi", "2-kappa", "3-beta", "4-lambda", "5-alpha", "6-beta", "7-eta",
    "8-tau", "9-upsilon", "10-gamma", "11-chi", "12-lambda", "13-mu",
    "14-omega", "15-upsilon", "16-rho", "17-eta", "18-sigma", "19-sigma",
    "20-nu", "21-delta", "22-iota", "23-alpha", "24-delta", "25-pi",
]
MASKS_DIR = REPO / "data" / "masks"
OUT_PATH  = REPO / "out" / "best25_thresh_grid.png"
TILE_DIR  = REPO / "out" / "best25_tiles"
SUBCAP_TEX = REPO / "out" / "best25_subcap_order.tex"
N_LAYERS = 65
SIGMA = 15.0
T_K = 0.5
RX_CUT = 0.01
BD = 4
MRF_BETA = 2.5
MRF_ITER = 10

CONTOUR_BGR = (0, 0, 255)       # red 1 px
DELTA_BGR   = (0, 255, 255)     # bright yellow (BGR) overlay
DELTA_ALPHA = 0.55              # 0..1


def load_vol(spec):
    lay = REPO / "data" / "layers" / spec
    return np.stack([np.array(Image.open(lay / f"{z:02d}_{spec}.jpg").convert("L"))
                     for z in range(N_LAYERS)])


def bracket_w(vol, l0):
    mu = vol.astype(np.float32).mean(axis=(1, 2))
    zL = l0
    while zL > 0 and mu[zL - 1] <= mu[zL]:
        zL -= 1
    zR = l0
    while zR < N_LAYERS - 1 and mu[zR + 1] <= mu[zR]:
        zR += 1
    zs = np.arange(N_LAYERS)
    w = np.exp(-((zs - l0) ** 2) / (2 * SIGMA ** 2))
    return w * ((zs >= zL) & (zs <= zR))


def n01(x):
    mn, mx = float(x.min()), float(x.max())
    return (x.astype(np.float32) - mn) / max(mx - mn, 1e-12)


def adaptive_T(pred):
    mu, sd = float(pred.mean()), float(pred.std())
    z = np.abs(pred - mu) / max(sd, 1e-12)
    qcut = float(np.quantile(z, 1.0 - RX_CUT))
    keep = z <= qcut
    return float(pred[keep].mean()) + T_K * float(pred[keep].std())


def mrf(p):
    out = p.copy().astype(np.float32)
    for _ in range(MRF_ITER):
        nb = (np.roll(out, 1, 0) + np.roll(out, -1, 0)
              + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 4.0
        out = (out + MRF_BETA * nb) / (1.0 + MRF_BETA)
    return out


def boundary_band(gt, delta=BD):
    dt_in = nd.distance_transform_edt(gt)
    dt_out = nd.distance_transform_edt(~gt)
    return np.abs(dt_in - dt_out) <= delta


def mcc_score(pred, gt, excl):
    keep = ~excl
    p = pred & keep
    tp = float((p & gt).sum())
    tn = float((~pred & ~gt & keep).sum())
    fp = float((p & ~gt).sum())
    fn = float((~pred & gt & keep).sum())
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


OP_LABEL = {"fos": r"FOS", "lte": r"LTE", "acf": r"ACF", "fused": r"Fusion"}


def _pipeline(feat_vol_norm, w, gt, band):
    proj = (feat_vol_norm * w[:, None, None]).max(axis=0)
    pn = n01(proj) * 255.0
    pm = mrf(pn)
    Ts = adaptive_T(pm)
    binary = (pm >= Ts).astype(bool)
    m = mcc_score(binary, gt, band)
    return binary, m, Ts


def render_tile(spec: str) -> tuple[np.ndarray, float, str]:
    """Return (rendered binary tile, best MCC, best-op label)."""
    vol = load_vol(spec)
    fos  = n01(feat3d.fos3d_energy(vol, 5))
    laws = n01(feat3d.lte3d_ll(vol, 7))
    acf2 = n01(feat3d.autocorr3d(vol, 2))
    fused = (fos + laws + acf2) / 3.0
    best = max(DS.detect_surfaces(vol), key=lambda s: s["score"])
    l0 = int(best["l0"])
    w = bracket_w(vol, l0)
    gt = np.array(Image.open(MASKS_DIR / f"{spec}_mask.png")).astype(bool)
    band = boundary_band(gt, BD)

    runs = {}
    for key, fv in (("fos", fos), ("lte", laws), ("acf", acf2), ("fused", fused)):
        binary, m, Ts = _pipeline(fv, w, gt, band)
        runs[key] = (binary, m, Ts)
    best_key = max(runs, key=lambda k: runs[k][1])
    binary, m, _Ts = runs[best_key]

    # binary base: inverted — ink (positive) is black, background white
    rgb = np.full((*binary.shape, 3), 255, dtype=np.uint8)
    rgb[binary] = 0
    overlay = rgb.copy()
    overlay[band] = DELTA_BGR
    rgb = cv2.addWeighted(overlay, DELTA_ALPHA, rgb, 1.0 - DELTA_ALPHA, 0)
    contours, _ = cv2.findContours(gt.astype(np.uint8) * 255,
                                   cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, contours, -1, CONTOUR_BGR, 1)
    return rgb, m, best_key


def label_tile(rgb: np.ndarray, spec: str, mcc: float) -> np.ndarray:
    # No header — labels are now sub-captions in the article LaTeX.
    return rgb


def main():
    print("rendering 25 tiles ...", flush=True)
    tiles = []
    t0 = time.time()
    for spec in SPECIMENS:
        t = time.time()
        img, m, op = render_tile(spec)
        tiles.append((spec, m, op, img))
        print(f"  {spec:<14s} best={op:<6s} MCC={m:+.4f}  "
              f"({time.time()-t:.1f}s)", flush=True)
    print(f"all tiles in {time.time()-t0:.1f}s")

    # sort by descending best-MCC, save individual tiles + 5x5 grid
    tiles.sort(key=lambda x: x[1], reverse=True)
    TILE_DIR.mkdir(parents=True, exist_ok=True)
    for spec, m, op, img in tiles:
        cv2.imwrite(str(TILE_DIR / f"{spec}.png"), img)

    h, w = tiles[0][3].shape[:2]
    cols, rows = 5, 5
    gap = 6
    grid = np.full((rows * h + (rows - 1) * gap,
                    cols * w + (cols - 1) * gap, 3),
                   255, dtype=np.uint8)
    for i, (_spec, _m, _op, tile) in enumerate(tiles):
        r, c = divmod(i, cols)
        y = r * (h + gap); x = c * (w + gap)
        grid[y:y + h, x:x + w] = tile
    cv2.imwrite(str(OUT_PATH), grid)
    print(f"wrote {OUT_PATH} {grid.shape}")
    print(f"wrote {len(tiles)} individual tiles → {TILE_DIR}")

    # LaTeX subcaption layout — sub-caption shows spec + winning operator.
    GREEK = {"alpha": r"\alpha", "beta": r"\beta", "gamma": r"\gamma",
             "delta": r"\delta", "epsilon": r"\epsilon", "zeta": r"\zeta",
             "eta": r"\eta", "theta": r"\theta", "iota": r"\iota",
             "kappa": r"\kappa", "lambda": r"\lambda", "mu": r"\mu",
             "nu": r"\nu", "xi": r"\xi", "omicron": r"\omicron",
             "pi": r"\pi", "rho": r"\rho", "sigma": r"\sigma",
             "tau": r"\tau", "upsilon": r"\upsilon", "phi": r"\phi",
             "chi": r"\chi", "psi": r"\psi", "omega": r"\omega"}
    LETTERS = "abcdefghijklmnopqrstuvwxy"
    lines = [r"% Auto-generated by scripts/render_best25_thresh_grid.py"]
    cell_w = "0.19\\linewidth"
    for i, (spec, m, op, _img) in enumerate(tiles):
        num, name = spec.split("-", 1)
        greek = GREEK.get(name, f"\\mathrm{{{name}}}")
        sub = f"({LETTERS[i]}) ${num}$-${greek}$"
        sep = r"\hfill" if (i % 5) != 4 else r""
        end = r"" if (i % 5) != 4 else "\n  \\medskip\n"
        lines.append(
            f"  \\begin{{minipage}}[b]{{{cell_w}}}\\centering\n"
            f"    \\includegraphics[width=\\linewidth]"
            f"{{img/best25_tiles/{spec}.png}}\\\\[-0.1em]\n"
            f"    {{\\scriptsize {sub}}}\n"
            f"  \\end{{minipage}}{sep}{end}"
        )
    SUBCAP_TEX.write_text("\n".join(lines) + "\n")
    print(f"wrote subcap layout → {SUBCAP_TEX}")
    print("top 5:",
          ", ".join(f"{tiles[i][0]}/{tiles[i][2]} {tiles[i][1]:+.3f}"
                    for i in range(5)))


if __name__ == "__main__":
    main()

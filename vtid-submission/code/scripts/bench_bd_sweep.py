#!/usr/bin/env python3
"""Compare mean MCC with and without the boundary buffer zone
(delta=8 vs delta=0) on all 25 specimens, same pipeline as
_bench_corpus_acf_variants.py.  Cached feature volumes per spec.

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
OUT_DIR   = REPO / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_LAYERS = 65
SIGMA = 15.0
T_K = 0.5
RX_CUT = 0.01
MRF_BETA = 2.5
MRF_ITER = 10
DELTAS = [0, 2, 4, 8, 12]


def load_volume(spec: str) -> np.ndarray:
    lay = REPO / "data" / "layers" / spec
    arrs = [np.array(Image.open(lay / f"{z:02d}_{spec}.jpg").convert("L"))
            for z in range(N_LAYERS)]
    return np.stack(arrs)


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


def norm01(x):
    mn, mx = float(x.min()), float(x.max())
    return (x.astype(np.float32) - mn) / max(mx - mn, 1e-12)


def adaptive_T(p):
    mu, sd = float(p.mean()), float(p.std())
    z = np.abs(p - mu) / max(sd, 1e-12)
    qcut = float(np.quantile(z, 1.0 - RX_CUT))
    keep = z <= qcut
    return float(p[keep].mean()) + T_K * float(p[keep].std())


def mrf(p):
    out = p.copy().astype(np.float32)
    for _ in range(MRF_ITER):
        nb = (np.roll(out, 1, 0) + np.roll(out, -1, 0)
              + np.roll(out, 1, 1) + np.roll(out, -1, 1)) / 4.0
        out = (out + MRF_BETA * nb) / (1.0 + MRF_BETA)
    return out


def mcc(pred, gt, excl):
    keep = ~excl
    p = pred & keep
    tp = float((p & gt).sum())
    tn = float((~pred & ~gt & keep).sum())
    fp = float((p & ~gt).sum())
    fn = float((~pred & gt & keep).sum())
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def main():
    print(f"{'spec':<14s} " + "".join(f"{'d=':>2s}{d:<6d}" for d in DELTAS))
    rows = []
    per_delta = {d: [] for d in DELTAS}
    for spec in SPECIMENS:
        t = time.time()
        vol = load_volume(spec)
        fos  = norm01(feat3d.fos3d_energy(vol, 5))
        laws = norm01(feat3d.lte3d_ll(vol, 7))
        acf2 = norm01(feat3d.autocorr3d(vol, 2))
        fused = (fos + laws + acf2) / 3.0
        best = max(DS.detect_surfaces(vol), key=lambda s: s["score"])
        l0 = int(best["l0"])
        w = bracket_w(vol, l0)
        proj = (fused * w[:, None, None]).max(axis=0)
        pn = norm01(proj) * 255.0
        pm = mrf(pn)
        Ts = adaptive_T(pm)
        binM = pm >= Ts
        gt = np.array(Image.open(MASKS_DIR / f"{spec}_mask.png")).astype(bool)
        dt_in = nd.distance_transform_edt(gt)
        dt_out = nd.distance_transform_edt(~gt)
        sd = dt_in - dt_out
        row = [f"{spec:<14s}"]
        per_spec = {}
        for d in DELTAS:
            excl = np.abs(sd) <= d if d > 0 else np.zeros_like(gt, dtype=bool)
            m = mcc(binM, gt, excl)
            per_delta[d].append(m)
            per_spec[d] = m
            row.append(f"{m:>+8.4f}")
        rows.append((spec, per_spec))
        print(" ".join(row) + f"  ({time.time()-t:.1f}s)", flush=True)
    means   = {d: float(np.mean(per_delta[d]))   for d in DELTAS}
    medians = {d: float(np.median(per_delta[d])) for d in DELTAS}
    print(f"\n{'mean':<14s} "   + " ".join(f"{means[d]:>+8.4f}"   for d in DELTAS))
    print(f"{'median':<14s} " + " ".join(f"{medians[d]:>+8.4f}" for d in DELTAS))

    csv = ["spec," + ",".join(f"delta_{d}" for d in DELTAS)]
    for spec, per_spec in rows:
        csv.append(spec + "," + ",".join(f"{per_spec[d]:.4f}" for d in DELTAS))
    csv.append("mean,"   + ",".join(f"{means[d]:.4f}"   for d in DELTAS))
    csv.append("median," + ",".join(f"{medians[d]:.4f}" for d in DELTAS))
    (OUT_DIR / "bd_sweep.csv").write_text("\n".join(csv) + "\n")

    tex = [r"\begin{tabular}{lcc}",
           r"\toprule",
           r"$\delta$ (px) & Fusion mean MCC & Fusion median MCC \\",
           r"\midrule"]
    for d in DELTAS:
        mark = (r"\mathbf{", "}") if d == 4 else ("", "")
        tex.append(f"${mark[0]}{d}{mark[1]}$ & ${mark[0]}+{means[d]:.4f}{mark[1]}$ & ${mark[0]}+{medians[d]:.4f}{mark[1]}$ \\\\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    (OUT_DIR / "bd_sweep.tex").write_text("\n".join(tex) + "\n")
    print("wrote bd_sweep.{csv,tex}")


if __name__ == "__main__":
    main()

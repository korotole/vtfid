#!/usr/bin/env python3
"""Per-specimen MCC of each individual 3-D operator + the 3-op fusion
under the headline pipeline (peak-anchored normal projection,
MRF-ICM, adaptive T_s = mu + 0.5*sigma after RX-1% trim, delta=4).
Outputs:
  articles/journal/img/per_op_table.tex   LaTeX table fragment
  articles/journal/img/per_op_table.csv   raw CSV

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
BD = 4
MRF_BETA = 2.5
MRF_ITER = 10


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


def boundary_excl(gt):
    dt_in = nd.distance_transform_edt(gt)
    dt_out = nd.distance_transform_edt(~gt)
    return np.abs(dt_in - dt_out) <= BD


def mcc(pred, gt, excl):
    keep = ~excl
    p = pred & keep
    tp = float((p & gt).sum())
    tn = float((~pred & ~gt & keep).sum())
    fp = float((p & ~gt).sum())
    fn = float((~pred & gt & keep).sum())
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def run_pipeline_to_mcc(vol_feat_norm, w, gt, excl):
    proj = (vol_feat_norm * w[:, None, None]).max(axis=0)
    pn = n01(proj) * 255.0
    pm = mrf(pn)
    Ts = adaptive_T(pm)
    return mcc(pm >= Ts, gt, excl), Ts


def main():
    rows = []
    print(f"{'spec':<14s} {'FOS':>8s} {'LTE':>8s} {'ACF':>8s} {'FUSED':>8s}")
    for spec in SPECIMENS:
        t = time.time()
        vol = load_vol(spec)
        fos  = n01(feat3d.fos3d_energy(vol, 5))
        laws = n01(feat3d.lte3d_ll(vol, 7))
        acf2 = n01(feat3d.autocorr3d(vol, 2))
        fused = (fos + laws + acf2) / 3.0
        best = max(DS.detect_surfaces(vol), key=lambda s: s["score"])
        l0 = int(best["l0"])
        w = bracket_w(vol, l0)
        gt = np.array(Image.open(MASKS_DIR / f"{spec}_mask.png")).astype(bool)
        excl = boundary_excl(gt)
        m_fos,  T_fos  = run_pipeline_to_mcc(fos,   w, gt, excl)
        m_lte,  T_lte  = run_pipeline_to_mcc(laws,  w, gt, excl)
        m_acf,  T_acf  = run_pipeline_to_mcc(acf2,  w, gt, excl)
        m_fus,  T_fus  = run_pipeline_to_mcc(fused, w, gt, excl)
        rows.append({"spec": spec,
                     "fos": m_fos, "lte": m_lte,
                     "acf": m_acf, "fused": m_fus,
                     "T_fos": T_fos, "T_lte": T_lte,
                     "T_acf": T_acf, "T_fused": T_fus})
        print(f"{spec:<14s} {m_fos:>+8.4f} {m_lte:>+8.4f} "
              f"{m_acf:>+8.4f} {m_fus:>+8.4f}  ({time.time()-t:.1f}s)",
              flush=True)

    means = {k: np.mean([r[k] for r in rows]) for k in ("fos", "lte", "acf", "fused")}
    meds  = {k: np.median([r[k] for r in rows]) for k in ("fos", "lte", "acf", "fused")}
    print(f"\n{'mean':<14s} {means['fos']:>+8.4f} {means['lte']:>+8.4f} "
          f"{means['acf']:>+8.4f} {means['fused']:>+8.4f}")
    print(f"{'median':<14s} {meds['fos']:>+8.4f} {meds['lte']:>+8.4f} "
          f"{meds['acf']:>+8.4f} {meds['fused']:>+8.4f}")

    # CSV
    csv = ["spec,fos,lte,acf,fused,T_fos,T_lte,T_acf,T_fused"]
    for r in rows:
        csv.append(
            f"{r['spec']},{r['fos']:.4f},{r['lte']:.4f},"
            f"{r['acf']:.4f},{r['fused']:.4f},"
            f"{r['T_fos']:.2f},{r['T_lte']:.2f},"
            f"{r['T_acf']:.2f},{r['T_fused']:.2f}"
        )
    (OUT_DIR / "per_op_table.csv").write_text("\n".join(csv) + "\n")

    # LaTeX — MCC + T_s per operator, grouped under multicolumn headers,
    # vertical separators between every numeric column, horizontal hlines
    # between rows, headers in bold, per-row best MCC in italic+bold,
    # sorted by the per-row maximum across {FOS, LTE, ACF, Fusion}.
    def _row_max(r):
        return max(r["fos"], r["lte"], r["acf"], r["fused"])
    sorted_rows = sorted(rows, key=_row_max, reverse=True)
    tex = [
        r"% Auto-generated by scripts/bench_corpus_per_op.py",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{|l|r|r|r|r|r|r|r|r|}",
        r"\hline",
        r"\textbf{} "
        r"& \multicolumn{2}{c|}{\footnotesize\textbf{FOS$^{3\mathrm{D}}$}}"
        r" & \multicolumn{2}{c|}{\footnotesize\textbf{LTE$^{3\mathrm{D}}_{LL}$}}"
        r" & \multicolumn{2}{c|}{\footnotesize\textbf{ACF$^{3\mathrm{D}}_{b=2}$}}"
        r" & \multicolumn{2}{c|}{\footnotesize\textbf{Fusion}} \\",
        r"\hline",
        r"{\footnotesize\textbf{Specimen}}"
        r" & {\footnotesize\textbf{MCC}} & {\footnotesize\textbf{$T_s$}}"
        r" & {\footnotesize\textbf{MCC}} & {\footnotesize\textbf{$T_s$}}"
        r" & {\footnotesize\textbf{MCC}} & {\footnotesize\textbf{$T_s$}}"
        r" & {\footnotesize\textbf{MCC}} & {\footnotesize\textbf{$T_s$}} \\",
        r"\hline\hline",
    ]

    def _fmt(val, is_best):
        if is_best:
            return f"{{\\footnotesize \\textit{{\\textbf{{{val:+.3f}}}}}}}"
        return f"{{\\footnotesize {val:+.3f}}}"

    def _row(r):
        head, tail = r["spec"].split("-", 1)
        ops = [("fos", "T_fos"), ("lte", "T_lte"),
               ("acf", "T_acf"), ("fused", "T_fused")]
        best_key = max(ops, key=lambda kk: r[kk[0]])[0]
        cells = [f"${head}$-$\\{tail}$"]
        for k, tk in ops:
            cells.append(_fmt(r[k], k == best_key))
            cells.append(f"{{\\scriptsize {r[tk]:.1f}}}")
        return " & ".join(cells) + r" \\"

    for r in sorted_rows:
        tex.append(_row(r))
        tex.append(r"\hline")

    mean_Ts = {k: np.mean([r[f"T_{k}"] for r in rows]) for k in ("fos","lte","acf","fused")}
    med_Ts  = {k: np.median([r[f"T_{k}"] for r in rows]) for k in ("fos","lte","acf","fused")}

    def _summary_row(label, vals, Tvals):
        ops = ["fos", "lte", "acf", "fused"]
        best_key = max(ops, key=lambda k: vals[k])
        cells = [f"{{\\footnotesize \\textbf{{{label}}}}}"]
        for k in ops:
            cells.append(_fmt(vals[k], k == best_key))
            cells.append(f"{{\\scriptsize {Tvals[k]:.1f}}}")
        return " & ".join(cells) + r" \\"

    tex.append(r"\hline")
    tex.append(_summary_row("Mean", means, mean_Ts))
    tex.append(r"\hline")
    tex.append(_summary_row("Median", meds, med_Ts))
    tex.append(r"\hline")
    tex.append(r"\end{tabular}")
    (OUT_DIR / "per_op_table.tex").write_text("\n".join(tex) + "\n")
    print("wrote per_op_table.{tex,csv}")


if __name__ == "__main__":
    main()

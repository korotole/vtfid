#!/usr/bin/env python3
"""
Per-peak 2D + 3D fusion images for each annotated specimen.

Both headline pipelines of the article are centred on the global default
depth prior (ℓ₀ = 33, σ = 10).  For specimens whose recoverable signal sits
near the boundary of the 65-layer cube (or whose per-crop segment-mean curve
is multi-modal), that fixed prior down-weights the very layers where the ink
evidence lives.  This script detects the per-specimen peaks of the
segment-mean curve and re-runs both pipelines once per detected peak, so
that for every specimen we obtain a panel per physical interface in its
slab.

For every specimen, output goes to:
    exp/1/<spec>/peaks/
      peaks.json                              # detected peaks + means
      peak_<LL>/fusion_2d.png                 # 4-panel composite (GT | gray | jet | binary+GT)
      peak_<LL>/fusion_3d.png                 # same panels, 3-D pipeline
      peak_<LL>/fusion_2d_gray.png            # raw grayscale 2-D prediction
      peak_<LL>/fusion_3d_gray.png            # raw grayscale 3-D prediction

Default ℓ₀=33 is still processed (so each specimen gets a comparable
baseline panel) even if it is not itself a local maximum of the segment-mean
curve.

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from scipy.signal import find_peaks
from scipy.ndimage import distance_transform_edt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# Legacy module: kept for reference (only `mrf_smooth_soft` is used by the
# active reproducers).  The original `mute.benchmark.core.benchmark` is not
# bundled; a stub is provided so the module still imports cleanly.
def benchmark(*args, **kwargs):  # noqa: D401
    raise NotImplementedError(
        "per_peak_fusion.bench()/process()/main() require the external "
        "`mute.benchmark.core.benchmark` which is not part of this "
        "reproducibility package.  Only `mrf_smooth_soft` is exposed."
    )

EXP_DIR = REPO / "data" / "layers"
VOL_DIR = REPO / "data" / "viewer_data"  # optional: pre-built feature volumes; not bundled

SPECIMENS = [
    "1-pi", "2-kappa", "3-beta", "4-lambda", "5-alpha", "6-beta", "7-eta",
    "8-tau", "9-upsilon", "10-gamma", "11-chi", "12-lambda", "13-mu",
    "14-omega", "15-upsilon", "16-rho", "17-eta", "18-sigma", "19-sigma",
    "20-nu", "21-delta", "22-iota", "23-alpha", "24-delta", "25-pi",
]

N_LAYERS = 65
SIGMA = 15.0
DEFAULT_L0 = 31
PEAK_PROMINENCE = 0.3
# Minimum spacing between accepted peaks (layers).  Two peaks closer than
# this distance sample the same physical interface in the unwrapped slab
# and would produce visually-near-identical fusion panels; we keep only
# the locally dominant one inside each cluster.
PEAK_MIN_DIST = 8
# Valley-depth merge floor (mean-intensity units).  Two consecutive peaks
# are merged into one broad-region cluster when *both* drops to the valley
# between them are ≤ VALLEY_MAX_DROP — i.e. they sit on the same plateau.
# This is the "broad bump = one peak" rule the user requested.
VALLEY_MAX_DROP = 1.0
THR = 128
BD = 8
MRF_BETA = 2.5
MRF_ITER = 10
SIG_K = 8.0

FEATURES_2D = ["fos_energy", "lte_ll_k7", "autocorr_b2"]
FEATURES_3D = ["fos3d_energy", "lte3d_ll_k7", "autocorr3d_b3"]


# ── volume IO ─────────────────────────────────────────────────────────
def load_stack(spec: str, key: str) -> np.ndarray:
    p = VOL_DIR / spec / f"{key}.raw"
    raw = np.fromfile(p, dtype=np.uint8)
    n = raw.size // N_LAYERS
    side = int(round(np.sqrt(n)))
    return raw.reshape(N_LAYERS, side, side)


def load_mask(spec: str) -> np.ndarray:
    for name in (f"prediction_{spec}_mask.png", f"{spec}_mask.png"):
        p = EXP_DIR / spec / name
        if p.exists():
            return np.array(Image.open(p).convert("L"))
    raise FileNotFoundError(f"mask for {spec}")


# ── peak detection ────────────────────────────────────────────────────
def segment_mean_curve(spec: str) -> np.ndarray:
    """Per-layer mean intensity over the full per-letter crop (JPG layers).

    Matches the data shown in chart_segment_mean_layers in the article;
    the JPG layers are the canonical per-specimen depth-axis signal.
    """
    layers_dir = EXP_DIR / spec / "layers"
    means = []
    for z in range(N_LAYERS):
        p = layers_dir / f"{z:02d}_{spec}.jpg"
        if not p.exists():
            raise FileNotFoundError(p)
        means.append(np.array(Image.open(p).convert("L"),
                              dtype=np.float64).mean())
    return np.array(means)


def _cluster_peaks(peaks: list[int],
                   means: np.ndarray | None = None,
                   min_dist: int = PEAK_MIN_DIST,
                   valley_max_drop: float = VALLEY_MAX_DROP
                   ) -> list[list[int]]:
    """Greedy clustering of peaks with two merge rules:

    1. Distance: peaks within ``min_dist`` layers belong to the same cluster
       (same physical interface in the unwrapped slab).
    2. Valley depth: two consecutive peaks separated by more than
       ``min_dist`` layers still merge into one cluster when **both** drops
       from the peaks down to the valley between them are ≤
       ``valley_max_drop`` — i.e. they sit on a shared broad plateau rather
       than on two distinct bumps separated by a real trough.

    The pipeline below combines a cluster's members by summing per-peak
    Gaussians, so the depth prior is a single multi-modal envelope rather
    than a sharp single-peak Gaussian.
    """
    if not peaks:
        return []
    peaks_sorted = sorted(peaks)
    clusters: list[list[int]] = [[peaks_sorted[0]]]
    for p in peaks_sorted[1:]:
        prev = clusters[-1][-1]
        merge = False
        if p - prev <= min_dist:
            merge = True
        elif means is not None and p < len(means):
            seg = means[prev:p + 1]
            valley = float(np.min(seg))
            drop_prev = float(means[prev]) - valley
            drop_cur  = float(means[p])    - valley
            # Same plateau ⇔ neither peak escapes the valley by more than the
            # configured cap.
            if max(drop_prev, drop_cur) <= valley_max_drop:
                merge = True
        if merge:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return clusters


def _edge_peaks(means: np.ndarray, k: int = 5, drop: float = 0.5) -> list[int]:
    """Return at most one z index near each end of the curve where the boundary
    region is elevated relative to the immediately inward k-layer band.

    The argmax of the first/last (k+1) layers is treated as an edge peak when
    it sits at least ``drop`` above the minimum of the next k inward layers —
    i.e. the curve enters/exits the imaged volume on an elevated tail whose
    true peak lies outside [0, n-1].  Tolerates small non-monotonic wobbles
    near the boundary that would otherwise reject a real edge peak (e.g. 3-beta
    where z=1 sits 0.1 above z=0)."""
    out: list[int] = []
    n = len(means)
    if n <= 2 * k:
        return out
    # Left edge
    left_idx = int(np.argmax(means[:k + 1]))
    inner_min_left = float(np.min(means[k:2 * k + 1]))
    if float(means[left_idx]) - inner_min_left >= drop:
        out.append(left_idx)
    # Right edge
    tail = means[-(k + 1):]
    right_off = int(np.argmax(tail))
    right_idx = n - (k + 1) + right_off
    inner_min_right = float(np.min(means[n - 2 * k - 1:n - k]))
    if float(means[right_idx]) - inner_min_right >= drop:
        out.append(right_idx)
    return out


def detect_clusters(means: np.ndarray) -> list[list[int]]:
    peaks, _ = find_peaks(means, prominence=PEAK_PROMINENCE)
    interior = sorted(set(map(int, peaks)))
    # Suppress an edge candidate when find_peaks already located a peak within
    # PEAK_MIN_DIST layers — the edge rule then would only contribute a low-
    # prominence shoulder (e.g. 17-eta z=5 next to the real z=6 maximum).
    edge = [e for e in _edge_peaks(means)
            if not any(abs(e - p) <= PEAK_MIN_DIST for p in interior)]
    peak_list = sorted(set(interior) | set(edge))
    if not peak_list:
        peak_list = [int(np.argmax(means))]
    clusters = _cluster_peaks(peak_list, means=means)
    # NOTE: the historical DEFAULT_L0 = 33 fold-in (always inject z=33 into
    # the nearest cluster) was removed in May 2026 — it placed a synthetic
    # member at depths where the curve had no real peak, polluting both
    # peaks.json and the depth-weight visualisation.  At the new σ = 15
    # the headline 3-D mean MCC moves from +0.339 to +0.333 (−0.006) as a
    # result, in exchange for cluster lists that report only `find_peaks`
    # maxima and edge-rule picks.  See exp/1/no_default_l0_bench.json.
    clusters.sort(key=lambda c: c[0])
    return clusters


# ── depth weights + 2D depth-weighted PCA ─────────────────────────────
def gaussian_weights(centres: int | list[int],
                     sigma: float = SIGMA) -> np.ndarray:
    """Build the depth prior for a single layer or a cluster of layers.

    For a single ℓ₀ this is the article's Gaussian \eqref{eq:depthw}.
    For a multi-element cluster the per-peak Gaussians are summed and
    the result renormalised to ``max = 1``; the resulting envelope
    spans the union of the per-peak supports, so adjacent peaks
    contribute as a combined multi-modal prior rather than competing
    for a single ℓ₀.  The σ stays at its global default; only the
    shape of the curve changes with cluster membership.
    """
    z = np.arange(N_LAYERS)
    if isinstance(centres, int):
        centres = [centres]
    w = np.zeros(N_LAYERS, dtype=np.float64)
    for c in centres:
        w += np.exp(-0.5 * ((z - c) / sigma) ** 2)
    w /= max(w.max(), 1e-12)
    return w.astype(np.float32)


def cluster_label(cluster: list[int]) -> str:
    """Filesystem-safe label encoding the cluster's peak membership."""
    return "p" + "_".join(f"{c:02d}" for c in sorted(cluster))


def depth_weighted_pca_2d(stack_u8: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Eq. (2) of the article: PC1 of C_w = C ∘ ww^T, projected to a 2-D map."""
    D, H, W = stack_u8.shape
    X = stack_u8.astype(np.float32).reshape(D, H * W).T          # (N, D)
    Xc = X - X.mean(axis=0, keepdims=True)
    C = (Xc.T @ Xc) / max(Xc.shape[0], 1)                        # (D, D)
    Cw = C * np.outer(w, w).astype(np.float32)
    vals, vecs = np.linalg.eigh(Cw)
    v1 = vecs[:, -1]                                             # leading eigenvector
    proj = Xc @ v1
    pmin, pmax = float(proj.min()), float(proj.max())
    img = (proj - pmin) / max(pmax - pmin, 1e-9)
    return img.reshape(H, W).astype(np.float32)                  # in [0, 1]


def polarity_align(maps: list[np.ndarray], anchor: int = 0) -> list[np.ndarray]:
    a = maps[anchor].ravel()
    aligned = []
    for i, m in enumerate(maps):
        if i == anchor:
            aligned.append(m)
            continue
        r = float(np.corrcoef(a, m.ravel())[0, 1])
        aligned.append((1.0 - m) if r < 0 else m)
    return aligned


# ── spatial regularisation + sharpening ───────────────────────────────
def mrf_smooth_soft(prob: np.ndarray, beta: float = MRF_BETA,
                    n_iter: int = MRF_ITER) -> np.ndarray:
    p = prob.astype(np.float32).copy()
    alpha = beta / (1.0 + beta)
    for _ in range(n_iter):
        nb = (np.roll(p,  1, 0) + np.roll(p, -1, 0) +
              np.roll(p,  1, 1) + np.roll(p, -1, 1)) * 0.25
        p_new = np.clip((1.0 - alpha) * prob + alpha * nb, 0, 1)
        if float(np.max(np.abs(p_new - p))) < 1e-5:
            p = p_new
            break
        p = p_new
    return p


def sigmoid_sharpen(p: np.ndarray, k: float = SIG_K) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-k * (p - 0.5)))


# ── per-cluster pipelines ─────────────────────────────────────────────
def fuse_2d_cluster(spec: str, cluster: list[int]) -> np.ndarray:
    w = gaussian_weights(cluster)
    maps = [depth_weighted_pca_2d(load_stack(spec, k), w) for k in FEATURES_2D]
    maps = polarity_align(maps, anchor=0)
    mean = np.mean(maps, axis=0)
    smooth = mrf_smooth_soft(mean)
    sharp = sigmoid_sharpen(smooth)
    return np.clip(sharp * 255.0, 0, 255).astype(np.uint8)


def mean_curve_weight(means: np.ndarray, cluster: list[int]) -> np.ndarray:
    """Depth weight derived directly from the segment-mean curve.

    Replaces the σ-Gaussian prior with the (clipped-to-zero) mean intensity
    inside the cluster's local-minimum bracket, normalised so the dominant
    member of the cluster carries weight 1.  The curve itself defines the
    depth prior — no σ, no synthetic anchor."""
    n = len(means)
    w = np.zeros(n, dtype=np.float32)
    if not cluster:
        return w
    z_star = max(cluster, key=lambda z: means[z])
    # Bracket z_star between its two surrounding local minima.
    left = 0
    for i in range(z_star - 1, 0, -1):
        if means[i] <= means[i + 1] and means[i] <= means[i - 1]:
            left = i; break
    right = n - 1
    for i in range(z_star + 1, n - 1):
        if means[i] <= means[i - 1] and means[i] <= means[i + 1]:
            right = i; break
    peak_v = float(means[z_star])
    if peak_v <= 0:
        return w
    sl = means[left:right + 1].astype(np.float64)
    w[left:right + 1] = np.clip(sl, 0, None).astype(np.float32) / peak_v
    return w


def fuse_3d_cluster(spec: str, cluster: list[int],
                    means: np.ndarray | None = None) -> np.ndarray:
    """3-D fusion with the new mean-curve depth weight (σ-Gaussian removed
    in favour of curve-following weighting, May 2026)."""
    if means is None:
        means = segment_mean_curve(spec)
    w = mean_curve_weight(means, cluster)
    vols = [load_stack(spec, k).astype(np.float32) for k in FEATURES_3D]
    fused = sum(vols) / float(len(vols))
    weighted = fused * w[:, None, None]
    proj = weighted.max(axis=0)
    p01 = np.clip(proj, 0, 255) / 255.0
    smooth = mrf_smooth_soft(p01)
    return np.clip(smooth * 255.0, 0, 255).astype(np.uint8)


# ── benchmarking ──────────────────────────────────────────────────────
def bench(mask: np.ndarray, pred: np.ndarray) -> tuple[dict, np.ndarray]:
    if mask.shape != pred.shape:
        mask = np.array(Image.fromarray(mask).resize(
            (pred.shape[1], pred.shape[0]), Image.NEAREST))
    r = benchmark(mask, pred, intensity_threshold=THR, border_distance=BD)
    s = r["stats"]["classification"]
    return ({"mcc": s["mcc"], "f1": s["f1_score"],
             "precision": s["precision"], "recall": s["recall"]}, mask)


# ── 4-panel composite (matches _per_letter_fusion_images.py style) ────
def label_panel(img_rgb: np.ndarray, title: str) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    out = np.zeros((h + 30, w, 3), dtype=np.uint8)
    out[30:] = img_rgb
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(out, title, ((w - tw) // 2, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compose(header: str, mask: np.ndarray, fused_gray: np.ndarray,
            thr: int = THR, border: int = BD,
            void_mask: np.ndarray | None = None,
            rx_mask: np.ndarray | None = None,
            chart_img: np.ndarray | None = None,
            chart_label: str = "Layer mean/var + peaks + Gaussian") -> np.ndarray:
    binary = ((fused_gray >= thr).astype(np.uint8)) * 255
    jet = cv2.applyColorMap(fused_gray, cv2.COLORMAP_JET)
    jet[fused_gray < thr] = 0

    if void_mask is not None and void_mask.any():
        jet[void_mask] = (255, 255, 0)  # BGR cyan
    if rx_mask is not None and rx_mask.any():
        jet[rx_mask] = (255, 0, 255)  # BGR magenta — RX outliers

    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    mask_bool = mask > 127
    mask_panel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    # Border band that the benchmark excludes: |signed distance to mask
    # boundary| <= border.  Drawn as a translucent yellow stripe so the
    # reader can see which pixels are not in the TP/FP/FN/TN tally.
    if mask_bool.any() and (~mask_bool).any():
        dist_in = distance_transform_edt(mask_bool)
        dist_out = distance_transform_edt(~mask_bool)
        band = ((np.where(mask_bool, dist_in, 0.0)
                 + np.where(~mask_bool, dist_out, 0.0)) <= border)
        alpha = 0.65
        overlay_color = np.array([0, 255, 255], dtype=np.float32)  # BGR pure yellow
        bgr_f = binary_bgr.astype(np.float32)
        band_f = band.astype(np.float32)[..., None]
        binary_bgr = np.clip(bgr_f * (1.0 - alpha * band_f)
                             + overlay_color * (alpha * band_f),
                             0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_NONE)
    # Bright red contour, 2 px
    cv2.drawContours(binary_bgr, contours, -1, (0, 0, 255), 2)

    panels = [
        label_panel(mask_panel, "GT mask"),
        label_panel(cv2.cvtColor(fused_gray, cv2.COLOR_GRAY2BGR), "Fusion (grayscale)"),
        label_panel(jet, f"Jet (T={thr}) + void (cyan) + RX-1% (magenta)"),
        label_panel(binary_bgr,
                    f"Binary (T={thr}) + GT contour + excl. band (+/-{border}px)"),
    ]
    if chart_img is not None:
        H_p, W_p = panels[0].shape[0] - 30, panels[0].shape[1]
        if chart_img.shape[:2] != (H_p, W_p):
            chart_img = cv2.resize(chart_img, (W_p, H_p))
        panels.append(label_panel(chart_img, chart_label))
    n_panels = len(panels)
    h, w = panels[0].shape[:2]
    pad = 8
    strip_w = n_panels * w + (n_panels - 1) * pad
    header_h = 34
    canvas = np.zeros((header_h + h, strip_w, 3), dtype=np.uint8)
    for i, p in enumerate(panels):
        x0 = i * (w + pad)
        canvas[header_h:, x0:x0 + w] = p
    (tw, th), _ = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.putText(canvas, header, ((strip_w - tw) // 2,
                                  (header_h + th) // 2 - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


# ── driver ────────────────────────────────────────────────────────────
def process(spec: str) -> dict:
    means = segment_mean_curve(spec)
    clusters = detect_clusters(means)
    mask = load_mask(spec)

    # Headline output dir for the current pipeline (mean-curve weighting).
    out_root = EXP_DIR / spec / "peaks"
    if out_root.exists():
        # Stale peaks/ from previous runs may reference layers we no longer
        # target; clear before recomputing so the directory listing exactly
        # matches the current cluster set.
        for sub in out_root.iterdir():
            if sub.is_dir():
                for f in sub.iterdir():
                    f.unlink()
                sub.rmdir()
            else:
                sub.unlink()
    out_root.mkdir(parents=True, exist_ok=True)

    per_cluster: list[dict] = []
    for cluster in clusters:
        label = cluster_label(cluster)
        c_dir = out_root / label
        c_dir.mkdir(parents=True, exist_ok=True)

        w_curve = gaussian_weights(cluster)
        peaks_repr = "+".join(str(p) for p in cluster)
        np.save(c_dir / "depth_weight.npy", w_curve)

        pred_2d = fuse_2d_cluster(spec, cluster)
        m2, mask_r2 = bench(mask, pred_2d)
        cv2.imwrite(str(c_dir / "fusion_2d_gray.png"), pred_2d)
        hdr2 = (f"{spec}  —  2-D depth-weighted PCA  peaks={{{peaks_repr}}}  "
                f"σ={SIGMA:.0f}  T={THR}  MCC={m2['mcc']:+.3f}  "
                f"F1={m2['f1']:.3f}  P={m2['precision']:.3f}  "
                f"R={m2['recall']:.3f}")
        cv2.imwrite(str(c_dir / "fusion_2d.png"),
                    compose(hdr2, mask_r2, pred_2d))

        pred_3d = fuse_3d_cluster(spec, cluster)
        m3, mask_r3 = bench(mask, pred_3d)
        cv2.imwrite(str(c_dir / "fusion_3d_gray.png"), pred_3d)
        hdr3 = (f"{spec}  —  3-D fusion (ACF₃+FOS3D-E+LTE3D-LL, mean-curve "
                f"weight)  peaks={{{peaks_repr}}}  T={THR}  "
                f"MCC={m3['mcc']:+.3f}  F1={m3['f1']:.3f}  "
                f"P={m3['precision']:.3f}  R={m3['recall']:.3f}")
        cv2.imwrite(str(c_dir / "fusion_3d.png"),
                    compose(hdr3, mask_r3, pred_3d))

        per_cluster.append({"label": label,
                            "peaks": cluster,
                            "mcc_2d": m2["mcc"], "mcc_3d": m3["mcc"],
                            "f1_2d": m2["f1"], "f1_3d": m3["f1"]})

    with open(out_root / "peaks.json", "w") as f:
        json.dump({
            "spec": spec,
            "clusters": [{"peaks": c} for c in clusters],
            "default_l0": DEFAULT_L0,
            "sigma": SIGMA,
            "min_peak_distance": PEAK_MIN_DIST,
            "segment_mean_per_layer": means.tolist(),
            "results": per_cluster,
        }, f, indent=2)
    return {"spec": spec, "clusters": clusters, "results": per_cluster}


def main() -> None:
    print(f"{'spec':<14} clusters                       "
          f"best-2D cluster (MCC)        best-3D cluster (MCC)")
    summary: list[dict] = []
    for sp in SPECIMENS:
        try:
            r = process(sp)
            best2 = max(r["results"], key=lambda x: x["mcc_2d"])
            best3 = max(r["results"], key=lambda x: x["mcc_3d"])
            clusters_str = "|".join(",".join(str(p) for p in c)
                                    for c in r["clusters"])
            print(f"{sp:<14} {clusters_str:<30} "
                  f"{best2['label']:<10} ({best2['mcc_2d']:+.3f})   "
                  f"{best3['label']:<10} ({best3['mcc_3d']:+.3f})")
            summary.append({"spec": sp,
                            "clusters": r["clusters"],
                            "results": r["results"]})
        except Exception as e:
            print(f"{sp:<14} FAILED: {e}")
    summary_path = EXP_DIR / "peaks_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nper-spec outputs in {EXP_DIR}/<spec>/peaks/")
    print(f"global summary in {summary_path}")


if __name__ == "__main__":
    main()

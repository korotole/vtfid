#!/usr/bin/env python3
"""Per-letter raw-CT cross-section collages (vertical panels, Y-stride 32).

For every annotated specimen with raw.raw, render a Y-stride-32 sweep of
vertical Z × X cross-sections of the raw CT volume (Y = 0, 32, 64, …, 480
→ 16 panels). Each panel is rotated to be tall (X vertical, Z horizontal,
512 × 65 px) and the panels are stitched left-to-right into a single
collage per specimen.  The previously-computed segment-mean chart
(`chart_segment_mean_layers.png`) is placed on the left of the panel
strip, and the detected peak z-layers from `peaks.json` are drawn as
small ticks ABOVE each panel — never on top of the raw CT image itself.

Output: exp/1/<spec>/peaks/fusion_xz_collage.png

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "viewer_data"  # optional: pre-built feature volumes; not bundled
EXP  = REPO / "data" / "layers"

SHAPE = (65, 512, 512)
Y_STEP = 32
Y_SLICES = list(range(0, SHAPE[1], Y_STEP))   # 0, 32, 64, …, 480 → 16 panels

# Candidate locations for the per-letter segment-mean chart that already has
# the peaks marked on it.  First hit wins.
CHART_CANDIDATES = [
    REPO / "data" / "per_letter_charts",
    REPO / "out" / "per_letter",
]


def load_raw(spec: str) -> np.ndarray:
    """Load the specimen's raw CT volume from the JPG layer stack — the same
    source the per-letter charts and peaks.json were built from — as
    (Z, H, W) uint8 with the minimum displayed intensity floored at 1."""
    from PIL import Image
    layers_dir = EXP / spec
    out = np.zeros(SHAPE, dtype=np.uint8)
    for z in range(SHAPE[0]):
        p = layers_dir / f"{z:02d}_{spec}.jpg"
        if not p.exists():
            raise FileNotFoundError(p)
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.uint8)
        if arr.shape != SHAPE[1:]:
            # Resize-or-fail: pad/crop to the canonical 512×512 layer.
            h, w = arr.shape
            if h > SHAPE[1] or w > SHAPE[2]:
                arr = arr[:SHAPE[1], :SHAPE[2]]
            tmp = np.zeros(SHAPE[1:], dtype=np.uint8)
            tmp[:arr.shape[0], :arr.shape[1]] = arr
            arr = tmp
        out[z] = arr
    return np.maximum(out, 1)


def colorize(slice2d: np.ndarray) -> np.ndarray:
    cmap = matplotlib.colormaps["turbo"]
    rgba = cmap(slice2d.astype(np.float32) / 255.0)
    return (rgba[..., :3] * 255).astype(np.uint8)


def panel_image(slice2d: np.ndarray) -> np.ndarray:
    """slice2d is (Z, X). Colourise to (X, Z, 3) with X=0 on top, nothing else."""
    return colorize(np.flipud(slice2d.T))


def _peaks_json_path(spec: str) -> Path:
    return EXP / spec / "peaks" / "peaks.json"


def load_peaks(spec: str) -> list[int]:
    """One z-tick per peak CLUSTER (single-linkage-merged at PEAK_MIN_DIST=8
    in the upstream pipeline).  The representative for each cluster is the
    DOMINANT member — the z whose `segment_mean_per_layer` value is largest.
    This matches the visible apex on the mean curve, instead of the arithmetic
    midpoint between the real peak and any low-prominence shoulder."""
    p = _peaks_json_path(spec)
    if not p.exists():
        return []
    try:
        d = json.loads(p.read_text())
    except Exception:
        return []
    mean_curve = d.get("segment_mean_per_layer")
    out = []
    for c in d.get("clusters", []):
        members = c.get("peaks", [])
        if not members:
            continue
        if mean_curve and len(mean_curve) > max(members):
            dom = max(members, key=lambda z: mean_curve[z])
        else:
            dom = int(round(sum(members) / len(members)))
        out.append(int(dom))
    return sorted(set(out))


def find_chart_path(spec: str) -> Path | None:
    """Return the first existing chart_segment_mean_layers.png for spec."""
    for base in CHART_CANDIDATES:
        p = base / spec / "chart_segment_mean_layers.png"
        if p.exists():
            return p
    return None


def _segment_mean_from_peaks_json(spec: str) -> np.ndarray | None:
    """Return the canonical per-layer mean curve that peaks.json was built
    from, so the chart's curve is guaranteed to align with the detected peaks."""
    p = _peaks_json_path(spec)
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
    except Exception:
        return None
    v = d.get("segment_mean_per_layer")
    if not v:
        return None
    return np.asarray(v, dtype=np.float64)


def _variance_from_jpg_layers(spec: str) -> np.ndarray | None:
    """Compute per-layer variance from the same JPG layer stack that drove the
    original per-letter charts; falls back to None if missing."""
    from PIL import Image
    layers_dir = EXP / spec
    if not layers_dir.exists():
        return None
    out = []
    for z in range(SHAPE[0]):
        p = layers_dir / f"{z:02d}_{spec}.jpg"
        if not p.exists():
            return None
        arr = np.asarray(Image.open(p).convert("L"), dtype=np.float64)
        out.append(arr.var())
    return np.asarray(out, dtype=np.float64)


def _lag1_cov_from_jpg_layers(spec: str) -> np.ndarray | None:
    """Per-layer lag-1 covariance Cov(I[z], I[z+1]) over all in-layer pixels.
    Length matches the layer count; the last sample is repeated so the curve
    aligns with z. Returns None if any JPG is missing."""
    from PIL import Image
    layers_dir = EXP / spec
    if not layers_dir.exists():
        return None
    prev = None
    out: list[float] = []
    for z in range(SHAPE[0]):
        p = layers_dir / f"{z:02d}_{spec}.jpg"
        if not p.exists():
            return None
        cur = np.asarray(Image.open(p).convert("L"), dtype=np.float64).ravel()
        if prev is None:
            prev = cur
            continue
        c = float(np.mean((prev - prev.mean()) * (cur - cur.mean())))
        out.append(c)
        prev = cur
    if not out:
        return None
    out.append(out[-1])  # align length with mean curve
    return np.asarray(out, dtype=np.float64)


def build_left_chart(spec: str, peaks: list[int], target_h: int):
    """Plot mean (from peaks.json) + variance (from JPG layers) per layer
    with magenta peak ticks. Returns a PIL Image scaled to `target_h` px tall."""
    import io
    from PIL import Image
    mu = _segment_mean_from_peaks_json(spec)
    if mu is None:
        fig, ax = plt.subplots(figsize=(6, 3.5), dpi=140)
        ax.text(0.5, 0.5, f"no segment_mean_per_layer for {spec}",
                ha="center", va="center", color="red")
        ax.axis("off")
    else:
        var = _variance_from_jpg_layers(spec)
        Z = len(mu)
        z = np.arange(Z)
        # gnuplot-classic style: white bg, grey grid, sans serif, inward
        # ticks, solid lines, no fancy effects.
        rc = {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "axes.edgecolor": "#000000",
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "grid.color": "#cccccc",
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "axes.labelsize": 15,
            "axes.titlesize": 13,
            "legend.fontsize": 12,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.edgecolor": "#000000",
        }
        with plt.rc_context(rc):
            fig, ax1 = plt.subplots(figsize=(7.8, 4.6), dpi=150)
            # Classic gnuplot palette: red for mean, dark blue for variance.
            mean_color = "#D62728"
            var_color  = "#1F4E79"
            ax1.plot(z, mu, color=mean_color, lw=2.2,
                     label="mean intensity $\\mu(z)$")
            ax1.set_xlabel("depth layer $z$")
            ax1.set_ylabel("mean intensity $\\mu(z)$", color=mean_color)
            ax1.tick_params(axis="y", labelcolor=mean_color)
            ax1.set_xlim(0, Z - 1)
            from matplotlib.ticker import MultipleLocator
            ax1.xaxis.set_major_locator(MultipleLocator(5))
            ax1.xaxis.set_minor_locator(MultipleLocator(1))
            if var is not None and var.shape == mu.shape:
                ax2 = ax1.twinx()
                ax2.plot(z, var, color=var_color, lw=1.8, ls="--",
                         label="variance $\\sigma^{2}(z)$")
                ax2.set_ylabel("variance $\\sigma^{2}(z)$", color=var_color)
                ax2.tick_params(axis="y", labelcolor=var_color, labelsize=11)
                # Align right-axis ticks with left-axis ticks so only
                # one set of horizontal gridlines is drawn.  Variance
                # step is rescaled to match.
                ax1.figure.canvas.draw()
                y1_ticks = ax1.get_yticks()
                y1_lo, y1_hi = ax1.get_ylim()
                y2_lo, y2_hi = ax2.get_ylim()
                scale = (y2_hi - y2_lo) / (y1_hi - y1_lo)
                ax2.set_yticks([y2_lo + (t - y1_lo) * scale
                                for t in y1_ticks if y1_lo <= t <= y1_hi])
                ax2.grid(False)  # ax1 grid covers the shared positions
            for zp in peaks:
                ax1.axvline(zp, color="magenta", lw=1.0, alpha=0.8)
                ax1.text(zp, ax1.get_ylim()[1], f" {zp}",
                         fontsize=10, color="magenta",
                         va="top", ha="left")
            ax1.set_title(
                f"{spec} — mean + variance per layer\n"
                f"cluster centres: {', '.join(map(str, peaks)) or '—'}",
                fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    cw, ch = img.size
    new_w = max(1, int(round(cw * target_h / ch)))
    return img.resize((new_w, target_h), Image.LANCZOS)


def specimens() -> list[str]:
    out = []
    for d in EXP.iterdir():
        if not d.is_dir() or not d.name[0].isdigit():
            continue
        if (d / f"00_{d.name}.jpg").exists():
            out.append(d.name)
    return sorted(out, key=lambda s: int(s.split("-")[0]))


def render_collage(spec: str) -> Path:
    from PIL import Image, ImageDraw, ImageFont

    vol = load_raw(spec)                       # (65, 512, 512) uint8 ≥ 1
    Z, H, W = vol.shape
    peaks = load_peaks(spec)                   # sorted z values

    panel_imgs = [Image.fromarray(panel_image(vol[:, y, :])) for y in Y_SLICES]
    panel_w = Z                  # 65 px wide  (Z axis)
    panel_h = W                  # 512 px tall (X axis)
    gap = 6
    label_h = 26                 # Y= text (larger font)
    tick_h  = 16                 # peak-tick row directly above each panel
    head_h  = label_h + tick_h

    n = len(panel_imgs)
    strip_w = n * panel_w + (n - 1) * gap
    strip_h = head_h + panel_h

    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
    except Exception:
        try:
            font = ImageFont.truetype(
                "/System/Library/Fonts/Supplemental/Arial.ttf", 20)
        except Exception:
            font = ImageFont.load_default()

    strip = Image.new("RGB", (strip_w, strip_h), (255, 255, 255))
    sdraw = ImageDraw.Draw(strip)
    for i, (y, img) in enumerate(zip(Y_SLICES, panel_imgs)):
        left = i * (panel_w + gap)
        # Y label (larger, bold)
        sdraw.text((left + 2, 2), f"Y={y:3d}", fill=(20, 20, 20), font=font)
        # Tick row: 3-px-wide vertical magenta bars spanning the full tick row
        # at peak z positions, drawn over a subtle gray baseline.
        tick_top = label_h
        tick_bot = label_h + tick_h - 1
        sdraw.line([(left, tick_bot), (left + panel_w - 1, tick_bot)],
                   fill=(180, 180, 180))
        for z in peaks:
            if 0 <= z < panel_w:
                # 3-px-wide bar so ticks stay readable on dense Z axis
                for dx in (-1, 0, 1):
                    xx = left + z + dx
                    if 0 <= xx < strip_w:
                        sdraw.line([(xx, tick_top), (xx, tick_bot)],
                                   fill=(255, 0, 200))
        strip.paste(img, (left, head_h))

    # ── left side: regenerate the mean(+variance) chart in-place so we can
    #     drop the Gaussian-prior overlay and reuse the same canvas height ──
    chart = build_left_chart(spec, peaks, target_h=strip_h)
    chart_w = chart.size[0]

    left_gap = 8
    total_w = chart_w + left_gap + strip_w
    canvas = Image.new("RGB", (total_w, strip_h), (255, 255, 255))
    canvas.paste(chart, (0, 0))
    canvas.paste(strip, (chart_w + left_gap, 0))

    out_dir = EXP / spec / "peaks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "fusion_xz_collage.png"
    canvas.save(out_p, optimize=True)
    return out_p


def main():
    specs = specimens()
    print(f"{len(specs)} specimens → exp/1/<spec>/peaks/fusion_xz_collage.png")
    for sp in specs:
        out = render_collage(sp)
        print(f"  ✓ {sp}  →  {out.relative_to(REPO)}")
    print("done")


if __name__ == "__main__":
    main()

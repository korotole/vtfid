#!/usr/bin/env python3
"""Single-panel gnuplot-style intensity histogram at the central depth
layer (ell = 31) for ink vs papyrus, pooled across the 25 annotated
specimens.  Also emits a per-layer separation table covering all 65
layers (d', L1 overlap, modes, means) for the article body.

Outputs:
  articles/journal/img/chart_histogram_centre.png
  articles/journal/img/chart_histogram_centre.pdf
  articles/journal/img/separation_table.tex   (LaTeX table fragment)
  articles/journal/img/separation_table.csv   (raw data, for the curious)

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
EXP_DIR = REPO / "data" / "layers"
OUT_DIR = REPO / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_LAYERS = 65
CENTRE = 31

SPECIMENS = sorted(
    [d.name for d in EXP_DIR.iterdir()
     if d.is_dir() and d.name[0].isdigit()
     and (d / f"stats_{d.name}.json").exists()],
    key=lambda s: int(s.split("-")[0]),
)


def load_stats(specimen: str) -> dict | None:
    p = EXP_DIR / specimen / f"stats_{specimen}.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def pool_per_layer():
    """Return (bg_hist, fg_hist, mu_bg, mu_fg, sd_bg, sd_fg) each shape (65, ...)."""
    n_specs = 0
    bg_hist = np.zeros((N_LAYERS, 256), dtype=np.float64)
    fg_hist = np.zeros((N_LAYERS, 256), dtype=np.float64)
    mu_bg, mu_fg = np.zeros(N_LAYERS), np.zeros(N_LAYERS)
    var_bg, var_fg = np.zeros(N_LAYERS), np.zeros(N_LAYERS)
    cnt_bg, cnt_fg = np.zeros(N_LAYERS), np.zeros(N_LAYERS)
    for sp in SPECIMENS:
        s = load_stats(sp)
        if s is None or "hist_0" not in s:
            continue
        h0 = np.array(s["hist_0"])       # (65, 256)
        h1 = np.array(s["hist_255"])
        bg_hist += h0
        fg_hist += h1
        n0 = h0.sum(axis=1)
        n1 = h1.sum(axis=1)
        # use stored per-layer means/stddevs (specimen-level, weighted later)
        for li in range(N_LAYERS):
            mu_bg[li] += s["mean_0"][li] * n0[li]
            mu_fg[li] += s["mean_255"][li] * n1[li]
            var_bg[li] += (s["stddev_0"][li] ** 2) * n0[li]
            var_fg[li] += (s["stddev_255"][li] ** 2) * n1[li]
            cnt_bg[li] += n0[li]
            cnt_fg[li] += n1[li]
        n_specs += 1
    mu_bg /= np.maximum(cnt_bg, 1)
    mu_fg /= np.maximum(cnt_fg, 1)
    sd_bg = np.sqrt(var_bg / np.maximum(cnt_bg, 1))
    sd_fg = np.sqrt(var_fg / np.maximum(cnt_fg, 1))
    return bg_hist, fg_hist, mu_bg, mu_fg, sd_bg, sd_fg, n_specs


def per_layer_separation(bg_hist, fg_hist, mu_bg, mu_fg, sd_bg, sd_fg):
    """Per-layer separation table fields.  Returns list of dicts."""
    rows = []
    for li in range(N_LAYERS):
        b = bg_hist[li]
        f = fg_hist[li]
        b_d = b / max(b.sum(), 1e-12)
        f_d = f / max(f.sum(), 1e-12)
        mode_b = int(np.argmax(b_d))
        mode_f = int(np.argmax(f_d))
        sd_pool = float(np.sqrt(0.5 * (sd_bg[li] ** 2 + sd_fg[li] ** 2)))
        d_prime = abs(mu_fg[li] - mu_bg[li]) / max(sd_pool, 1e-9)
        # L1 overlap = sum_x min(p, q)
        overlap = float(np.minimum(b_d, f_d).sum())
        rows.append({
            "ell": li,
            "mu_pap": float(mu_bg[li]),
            "mu_ink": float(mu_fg[li]),
            "sd_pap": float(sd_bg[li]),
            "sd_ink": float(sd_fg[li]),
            "mode_pap": mode_b,
            "mode_ink": mode_f,
            "d_prime": float(d_prime),
            "l1_overlap": overlap,
        })
    return rows


def plot_centre_histogram(bg_hist, fg_hist, n_specs: int):
    """Single-panel gnuplot-style histogram at ell = CENTRE."""
    b = bg_hist[CENTRE] / max(bg_hist[CENTRE].sum(), 1e-12)
    f = fg_hist[CENTRE] / max(fg_hist[CENTRE].sum(), 1e-12)
    bins = np.arange(256)

    # gnuplot-classic styling: white bg, faint grey grid, sans serif
    # default solid lines, classic gnuplot palette (red / green / blue)
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10,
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
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.edgecolor": "#000000",
    }):
        fig, ax = plt.subplots(figsize=(5.0, 3.6))
        # Blue (papyrus) + orange (ink), filled w/ semi-transparent area.
        ax.fill_between(bins, 0, b, color="#1F77B4", alpha=0.35,
                        linewidth=0)
        ax.plot(bins, b, color="#0B4D7C", lw=1.6, label="Papyrus")
        ax.fill_between(bins, 0, f, color="#FF7F0E", alpha=0.35,
                        linewidth=0)
        ax.plot(bins, f, color="#B35400", lw=1.6, label="Ink",
                linestyle="--")
        ax.set_xlim(50, 250)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Pixel intensity")
        ax.set_ylabel("Density")
        ax.set_title(f"Layer $\\ell = {CENTRE}$  ({n_specs} specimens pooled)")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "chart_histogram_centre.png",
                    dpi=220, bbox_inches="tight")
        fig.savefig(OUT_DIR / "chart_histogram_centre.pdf",
                    bbox_inches="tight")
        plt.close(fig)


def write_table(rows: list[dict]):
    csv_lines = ["ell,mu_pap,mu_ink,sd_pap,sd_ink,mode_pap,mode_ink,d_prime,l1_overlap"]
    for r in rows:
        csv_lines.append(
            f"{r['ell']},{r['mu_pap']:.2f},{r['mu_ink']:.2f},"
            f"{r['sd_pap']:.2f},{r['sd_ink']:.2f},"
            f"{r['mode_pap']},{r['mode_ink']},"
            f"{r['d_prime']:.4f},{r['l1_overlap']:.4f}"
        )
    (OUT_DIR / "separation_table.csv").write_text("\n".join(csv_lines) + "\n")

    # Horizontal table — layers 21..43 only, ellipsis on both flanks.
    z_lo, z_hi = 23, 41
    visible = [r for r in rows if z_lo <= r["ell"] <= z_hi]
    n_cols = len(visible) + 2  # plus two ellipsis columns
    # Vertical separators only between adjacent layer columns.
    col_spec = "lc" + "|".join(["c"] * len(visible)) + "c"
    tex = [
        r"% Auto-generated by scripts/make_centre_histogram.py",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\begin{tabular}{" + col_spec + r"}",
        r"\toprule",
    ]
    # Header row: layer index
    head = [r"$\ell$"] + [r"$\cdots$"] + [str(r["ell"]) for r in visible] + [r"$\cdots$"]
    tex.append(" & ".join(head) + r" \\")
    tex.append(r"\midrule")

    def _row(label: str, fmt, key: str):
        cells = [label, r"$\cdots$"] + [fmt.format(r[key]) for r in visible] + [r"$\cdots$"]
        return " & ".join(cells) + r" \\"

    tex.append(_row(r"$\mu_p$",                "{:.1f}", "mu_pap"))
    tex.append(_row(r"$\mu_i$",                "{:.1f}", "mu_ink"))
    tex.append(_row(r"$d'$",                   "{:.3f}", "d_prime"))
    tex.append(_row(r"$\mathcal{O}_{L_{1}}$",  "{:.3f}", "l1_overlap"))
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    (OUT_DIR / "separation_table.tex").write_text("\n".join(tex) + "\n")


def main():
    bg_hist, fg_hist, mu_bg, mu_fg, sd_bg, sd_fg, n_specs = pool_per_layer()
    print(f"pooled {n_specs} specimens")
    rows = per_layer_separation(bg_hist, fg_hist, mu_bg, mu_fg, sd_bg, sd_fg)
    plot_centre_histogram(bg_hist, fg_hist, n_specs)
    write_table(rows)
    # Quick numeric peek
    print(f"layer {CENTRE}: mu_pap={mu_bg[CENTRE]:.1f} mu_ink={mu_fg[CENTRE]:.1f} "
          f"d'={rows[CENTRE]['d_prime']:.3f} overlap={rows[CENTRE]['l1_overlap']:.3f}")
    print(f"layer 0:  mu_pap={mu_bg[0]:.1f}  mu_ink={mu_fg[0]:.1f}  "
          f"d'={rows[0]['d_prime']:.3f} overlap={rows[0]['l1_overlap']:.3f}")
    print(f"layer 64: mu_pap={mu_bg[64]:.1f} mu_ink={mu_fg[64]:.1f} "
          f"d'={rows[64]['d_prime']:.3f} overlap={rows[64]['l1_overlap']:.3f}")
    print("wrote chart_histogram_centre.{png,pdf}, separation_table.{tex,csv}")


if __name__ == "__main__":
    main()

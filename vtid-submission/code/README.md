# Reproducibility package
## Volumetric Texture Analysis for Unsupervised Ink Detection in Herculaneum Papyri

**Authors.**
Oleksandr Korotetskyi (Faculty of Information Technology, Czech Technical
University in Prague; Institute of Information Theory and Automation,
Czech Academy of Sciences) and
Michal Haindl (Institute of Information Theory and Automation,
Czech Academy of Sciences).

Self-contained scripts + data to reproduce the figures, tables and
benchmark numbers reported in the paper.  Nothing here trains or
fine-tunes anything; the pipeline is deterministic and parameter-free
beyond the constants listed in the Methodology section.

## Layout

All paths are relative to the package root.  Scripts resolve
`REPO = parents[1]` (the package root) and read everything from
`data/`; outputs go to `out/`.

```
submission_package/
├── data/        # 25 layer stacks, 25 masks, symbols.json, per-spec stats, neighbouring-segment prediction
├── scripts/     # 11 reproducer scripts + 1 download helper + 4 helper modules
├── out/         # populated at runtime
├── setup.sh
├── requirements.txt
├── README.md
└── data_layout.md
```

See `data_layout.md` for the precise contents of `data/`.  The
full-segment ablations read `data/full_segment/`, which is **not**
bundled; fetch it with
`bash scripts/download_full_segment.sh` (~250 MB, idempotent).

## Quick start

```bash
# 1. Provision a Python virtual environment + install dependencies.
bash setup.sh
source .venv/bin/activate

# 2. Run any reproducer (scripts must be run from inside scripts/).
cd scripts
python bench_corpus_per_op.py             # Table 2
python bench_bd_sweep.py                  # Table 3
python render_headline_per_letter.py      # 25-tile audit grid
python render_best25_thresh_grid.py       # Fig. 9 (5×5 best collage)
python render_fig6_3beta_acf.py           # Fig. 6 (3-β ACF cube, PNG + HTML)
python make_op10g_fusion_panels.py        # Fig. 7 (op10g panels)
python make_centre_histogram.py           # Fig. 4 + Table 1

# 3. Full-segment ablation (Section "Ablations").
#    First fetch ~250 MB of upstream data (idempotent):
bash download_full_segment.sh
#    Then run the ablation:
python run_full_segment_3d_layerband_acf2.py 0 20
python run_full_segment_3d_layerband_acf2.py 21 43
python run_full_segment_3d_layerband_acf2.py 44 64
python run_wide_band_3d_l0_21_acf2.py
python postproc_ablation_bg_white.py
```

## Dependencies

- Python 3.10 – 3.12
- `numpy`, `scipy`, `opencv-python`, `Pillow`, `matplotlib`,
  `scikit-image`, `scikit-learn` (pinned in `requirements.txt`)

`setup.sh` provisions a virtual environment with all of them.

## File index

### Helper modules (imported by the reproducers)

| File | Purpose |
|---|---|
| `feat3d.py` | Three 3-D texture operators (`fos3d_energy`, `lte3d_ll`, `autocorr3d`) plus a few extras. |
| `detect_surfaces.py` | Per-layer ink-bearing surface detector: builds the layer-mean × coherence quality profile, runs `scipy.signal.find_peaks` with prominence / FWHM / ratio-to-max gates, returns the candidate peaks with their bracket-clipping parameters. |
| `bg_mask_util.py` | Segment-mask loader + painting helpers used by the full-segment ablation. |
| `per_peak_fusion.py` | Legacy per-specimen rendering pipeline; only `mrf_smooth_soft` is referenced by the active reproducers (the main entry needs an external `mute` package and is not used). |

### Data-characterisation (Section 3 / Section 4.1)

| File | Produces |
|---|---|
| `render_data_panels.py` | Fig. 3 panels (depth layer + composite). |
| `make_centre_histogram.py` | Fig. 4 + Table 1: pooled intensity histogram and per-layer $d'$ / $\mathcal{O}_{L_1}$ table. |
| `per_letter_fusion_xz_collage.py` | Fig. 5 (XZ collage for one specimen). |

### Operator panels (Fig. 6, Fig. 7)

| File | Produces |
|---|---|
| `render_fig6_3beta_acf.py` | Fig. 6: thresholded 3-D ACF$^{3D}_{b=2}$ scatter on specimen `3-beta` --- a matplotlib PNG plus a self-contained Three.js HTML viewer.  `--threshold T` and `--spec NAME` are tunable. |
| `make_op10g_fusion_panels.py` | Four op10g jet panels + fusion / threshold variants on specimen `10-gamma`. |

### Per-specimen rendering (Fig. 9)

| File | Produces |
|---|---|
| `render_best25_thresh_grid.py` | Fig. 9: per-specimen winner across {FOS, LTE, ACF, Fusion}, 5×5 collage sorted by descending best MCC + `best25_subcap_order.tex`. |

### Benchmarks (Table 2, Table 3)

| File | Produces |
|---|---|
| `bench_corpus_per_op.py` | Table 2: per-specimen MCC of each operator and of the fusion, plus mean and median rows. |
| `bench_bd_sweep.py` | Table 3: mean and median MCC at $\delta \in \{0, 2, 4, 8, 12\}$ pixels of boundary exclusion. |

### Full-segment ablation (Section "Ablations")

| File | Produces |
|---|---|
| `download_full_segment.sh` | Fetches `data/full_segment/` (~250 MB) from the Vesuvius Challenge release; required before running the two ablation scripts below. |
| `run_full_segment_3d_layerband_acf2.py` | Grayscale / jet / binary outputs of ACF$^{3D}_{b=2}$ on the full segment within the depth band passed on the command line. |
| `run_wide_band_3d_l0_21_acf2.py` | Grayscale / jet / binary outputs of ACF$^{3D}_{b=2}$ on the 3573×736 wide horizontal band at (LEFT_X=1198, TOP_Y=1423) across $\ell \in [0, 21]$. |
| `postproc_ablation_bg_white.py` | Replaces off-segment background pixels of the ablation outputs with white. |

## Reproducing each paper artefact

| Paper artefact | Script(s) |
|---|---|
| Fig. 3 (data overview) | `render_data_panels.py` |
| Fig. 4 (pooled per-layer histograms) + Table 1 | `make_centre_histogram.py` |
| Fig. 5 (XZ collage for 1-π) | `per_letter_fusion_xz_collage.py` |
| Fig. 6 ($3$-$\beta$ slab + 3-D ACF wrap figure) | `render_fig6_3beta_acf.py` (PNG + interactive HTML) |
| Fig. 7 (op10g operator panels) | `make_op10g_fusion_panels.py` |
| Fig. 8 (pipeline schematic) | static asset, not script-generated |
| Fig. 9 (5×5 best-of-4 collage) | `render_best25_thresh_grid.py` |
| Table 2 (per-spec MCC) | `bench_corpus_per_op.py` |
| Table 3 (boundary-buffer sensitivity) | `bench_bd_sweep.py` |
| Fig. 10 / 11 (full-segment ablation, three bands × grey + jet) | `run_full_segment_3d_layerband_acf2.py` (×3 bands) + `postproc_ablation_bg_white.py` |
| Fig. 12 (wide-band ablation + community-prediction comparison) | `run_wide_band_3d_l0_21_acf2.py` + the bundled `data/20241108111522_prediction.png` |

## Determinism

All scripts are deterministic on the same input data.  The only
stochastic primitive in the codebase (`feat3d.gmm3d_ink`) uses a fixed
`random_state=42` and is not invoked by any active reproducer.

Floating-point summation order may cause last-digit drift across
CPU architectures (observed ≤ ±$10^{-4}$ on the reported MCCs).

## Smoke test

After `bash setup.sh && source .venv/bin/activate`:

```bash
cd scripts
python bench_corpus_per_op.py
```

should print, on the 25-specimen corpus,

```
mean            +0.3507  +0.3614  +0.3743  +0.3643
median          +0.3768  +0.3830  +0.3917  +0.3861
```

matching the per-operator means and the fusion mean reported in
Section 6.

## License

All scripts, documentation and redistributed data are released under
the Creative Commons Attribution-NonCommercial 4.0 International
licence (CC BY-NC 4.0); see `LICENSE` at the package root.  This is
the same licence as the upstream Vesuvius Challenge / EduceLab-Scrolls
data on which this package depends.

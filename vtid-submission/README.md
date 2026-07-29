# Volumetric Texture Analysis for Unsupervised Ink Detection in Herculaneum Papyri

Combined submission bundle for the journal article and its
reproducibility code.

## Authors

- Oleksandr Korotetskyi (Faculty of Information Technology, Czech
  Technical University in Prague; Institute of Information Theory and
  Automation, Czech Academy of Sciences)
- Michal Haindl (Institute of Information Theory and Automation, Czech
  Academy of Sciences)

## Bundle layout

```
vtid-submission/
├── README.md          # this file
├── article/           # LaTeX source of the journal article
│   ├── article.tex
│   ├── article.bib
│   ├── PCJ-pagedegarde.tex
│   ├── cedram*.{cls,sty,clo}, pcj.{bbx,cbx}
│   └── img/           # 26 figure files referenced from article.tex
└── code/              # self-contained reproducibility package
    ├── README.md
    ├── LICENSE
    ├── setup.sh, requirements.txt
    ├── data/          # 25 layer stacks, masks, charts, prediction
    ├── scripts/       # 11 reproducer scripts + 1 download helper
    │                  # + 4 helper modules
    └── out/           # pre-baked baseline outputs (Tables 2 and 3, etc.)
```

## Building the article

```
cd article
latexmk -pdf -interaction=nonstopmode article.tex
```

Produces `article.pdf` (20 pages).

## Reproducing the figures and tables

```
cd code
bash setup.sh
source .venv/bin/activate
cd scripts
# tables
python bench_corpus_per_op.py             # Table 2
python bench_bd_sweep.py                  # Table 3
python make_centre_histogram.py           # Fig. 4 + Table 1
# figures
python render_data_panels.py              # Fig. 3
python per_letter_fusion_xz_collage.py    # Fig. 5
python render_fig6_3beta_acf.py           # Fig. 6 (interactive HTML)
python make_op10g_fusion_panels.py        # Fig. 7
python render_best25_thresh_grid.py       # Fig. 9
# full-segment ablation (requires the upstream download)
bash download_full_segment.sh
python run_full_segment_3d_layerband_acf2.py 0 20
python run_full_segment_3d_layerband_acf2.py 21 43
python run_full_segment_3d_layerband_acf2.py 44 64
python run_wide_band_3d_l0_21_acf2.py
python postproc_ablation_bg_white.py
```

See `code/README.md` for the full file index, smoke-test numbers
and the per-figure / per-table mapping.

Figures 1, 2 and 8 are static assets (photographs and hand-drawn
schematics) under `article/img/`; they are not script-reproducible.

## Licensing

All scripts, documentation, redistributed data and article LaTeX in
this bundle are released under the Creative Commons
Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0),
matching the licence of the upstream Vesuvius Challenge /
EduceLab-Scrolls data on which the work is built; see
`code/LICENSE`.  The proceedings article additionally follows the
CEDRAM / PCJ style requirements for typesetting.

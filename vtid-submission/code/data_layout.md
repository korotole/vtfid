# Data layout

All paths below are **relative to the `submission_package/` root**.
Scripts under `scripts/` resolve `REPO = parents[1]`, i.e. the package
root, and read everything from `data/`.  Outputs are written to `out/`.

```
submission_package/
├── README.md
├── data_layout.md
├── requirements.txt
├── setup.sh
├── data/
│   ├── symbols.json                              # 25 manual crop / mask / intensity offsets
│   ├── 20241108111522_prediction.png             # neighbouring-segment community prediction
│   ├── masks/                                    # 25 ground-truth ink masks
│   │   ├── 1-pi_mask.png
│   │   ├── 2-kappa_mask.png
│   │   ├── ...
│   │   └── 25-pi_mask.png
│   ├── layers/                                   # 25 specimens × 65 layers (~50 MB)
│   │   ├── 1-pi/
│   │   │   ├── 00_1-pi.jpg
│   │   │   ├── ...
│   │   │   ├── 64_1-pi.jpg
│   │   │   └── stats_1-pi.json
│   │   ├── 2-kappa/
│   │   ├── ...
│   │   └── 25-pi/
│   └── full_segment/                             # NOT bundled, fetched on demand
│       ├── 20241108120732_flat_mask.png          # segment footprint mask
│       ├── composite.jpg                         # max-projection composite
│       └── layers/                               # full unwrapped stack, 65 layers
│           ├── 00.jpg
│           ├── ...
│           └── 64.jpg
├── scripts/                                      # 11 reproducer scripts + 1 download helper + 4 helpers
│   └── download_full_segment.sh                  # fetches data/full_segment/ (~250 MB)
└── out/                                          # populated at runtime
```

## What ships with the package

| Asset | Size | Source |
|---|---|---|
| 25 layer stacks (per-spec 512×512×65 JPEGs) | ~50 MB | cropped from segment `20241108120732` at the offsets in `data/symbols.json` |
| 25 ink masks | ~1 MB | derived from the community ink-prediction by re-sampling onto the layer-stack grid and binarising |
| `symbols.json` | <10 KB | manual crop / mask / intensity offsets, one per Greek-letter specimen |
| Per-spec stats JSONs (`data/layers/<spec>/stats_<spec>.json`) | <1 MB | precomputed per-layer histogram + separability summaries pooled at runtime by `make_centre_histogram.py` |
| Per-spec segment-mean charts (`data/per_letter_charts/<spec>/chart_segment_mean_layers.png`) | <5 MB | pre-rendered $\mu(z)$ / $\sigma^{2}(z)$ panels used by `per_letter_fusion_xz_collage.py` as the left half of Fig. 5 |
| `20241108111522_prediction.png` | ~10 MB | neighbouring-segment community ink-prediction used in the wide-band ablation |

## Full-segment data (downloaded on demand)

The full-segment ablation reads the segment's unwrapped layer stack,
footprint mask and composite from `data/full_segment/`.  That payload
(~250 MB) is **not** bundled with the package; fetch it from the
Vesuvius Challenge release with the provided helper:

```
bash scripts/download_full_segment.sh
```

The script downloads `20241108120732_flat_mask.png`, `composite.jpg`
and the 65-layer JPEG stack from

```
https://dl.ash2txt.org/full-scrolls/Scroll5/PHerc172.volpkg/paths/20241108120732/
```

and is idempotent (already-present files are skipped).  The upstream
release also includes higher-resolution TIFFs; downloading those is
**not** required to reproduce any number or figure in the paper.

## Specimens

```
1-pi   2-kappa  3-beta   4-lambda  5-alpha
6-beta 7-eta    8-tau    9-upsilon 10-gamma
11-chi 12-lambda 13-mu   14-omega  15-upsilon
16-rho 17-eta   18-sigma 19-sigma  20-nu
21-delta 22-iota 23-alpha 24-delta 25-pi
```

## License

Released under CC BY-NC 4.0, the same license as the upstream
Vesuvius Challenge / EduceLab-Scrolls data.

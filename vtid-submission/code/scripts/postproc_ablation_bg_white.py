#!/usr/bin/env python3
"""Take the raw outputs of the full-segment and wide-band ablation
scripts, whiten the off-segment background, and write the results to
the paper-friendly paths/filenames referenced from article.tex.

Source -> destination mapping
-----------------------------
  out/full-segment-3d-l{lo}-{hi}-acf2/acf2_3d_gray.png
    -> out/2d_ablation_acf2/full_gray_l{lo}_{hi}.png
  out/full-segment-3d-l{lo}-{hi}-acf2/acf2_3d_jet_T*.png
    -> out/2d_ablation_acf2/full_jet_l{lo}_{hi}.png
  out/full-segment-3d-l{lo}-{hi}-acf2/acf2_3d_binary_T*.png
    -> out/2d_ablation_acf2/full_binary_l{lo}_{hi}.png
  out/wide_band_3d_l0_21_acf2/acf2_band_gray.png
    -> out/wide_band_acf2_gray.png
  out/wide_band_3d_l0_21_acf2/acf2_band_jet_T*.png
    -> out/wide_band_acf2_jet.png
  out/wide_band_3d_l0_21_acf2/acf2_band_binary_T*.png
    -> out/wide_band_acf2_binary.png

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from pathlib import Path
import sys
import numpy as np
import cv2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bg_mask_util as bgu

OUT = REPO / "out"

FULL_BANDS = [(0, 20), (21, 43), (44, 64)]
WIDE_DIR = OUT / "wide_band_3d_l0_21_acf2"
WIDE_CROP = dict(top=1423, left=1198, height=736, width=3573)


def first_match(dirpath: Path, prefix: str):
    if not dirpath.is_dir():
        return None
    cands = sorted(p for p in dirpath.iterdir() if p.name.startswith(prefix))
    return cands[0] if cands else None


def whiten(src, seg_mask: np.ndarray, dst: Path) -> None:
    if src is None or not src.is_file():
        print(f"  MISS {dst.name}: source not found")
        return
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"  MISS {dst.name}: unreadable {src}")
        return
    if img.shape[:2] != seg_mask.shape:
        print(f"  SKIP {dst.name}: shape {img.shape[:2]} vs mask {seg_mask.shape}")
        return
    out = img.copy()
    if out.ndim == 2:
        out[~seg_mask] = 255
    else:
        out[~seg_mask] = (255, 255, 255)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out)
    print(f"  wrote {dst.relative_to(OUT)}")


def main() -> None:
    seg_full = bgu.load_segment_mask()
    print(f"full seg_mask shape={seg_full.shape}  "
          f"non-bg frac={seg_full.mean()*100:.1f}%")
    seg_wide = bgu.load_segment_mask(**WIDE_CROP)
    print(f"wide seg_mask shape={seg_wide.shape}  "
          f"non-bg frac={seg_wide.mean()*100:.1f}%")

    full_dest = OUT / "2d_ablation_acf2"

    print("\n-- full segment --")
    for lo, hi in FULL_BANDS:
        src_dir = OUT / f"full-segment-3d-l{lo}-{hi}-acf2"
        for kind, prefix in (("gray",   "acf2_3d_gray"),
                             ("jet",    "acf2_3d_jet"),
                             ("binary", "acf2_3d_binary")):
            whiten(first_match(src_dir, prefix), seg_full,
                   full_dest / f"full_{kind}_l{lo}_{hi}.png")

    print("\n-- wide band --")
    for kind, prefix in (("gray",   "acf2_band_gray"),
                         ("jet",    "acf2_band_jet"),
                         ("binary", "acf2_band_binary")):
        whiten(first_match(WIDE_DIR, prefix), seg_wide,
               OUT / f"wide_band_acf2_{kind}.png")


if __name__ == "__main__":
    main()

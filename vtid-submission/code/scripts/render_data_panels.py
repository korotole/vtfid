#!/usr/bin/env python3
"""Render Data-section panels with white background.

- layer_31_white.png:  original layer 31 (empirical d-prime peak),
                       outside-segment pixels set to white.
- composite_white.png: official composite, outside-segment pixels set to white.

"Outside" is the connected zero-intensity region reachable from the image
border (CT background).  Internal zeros (ink, very dark interior pixels)
are preserved.

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import label

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "full_segment"
OUT = REPO / "out"
MAX_W = 1920


def outside_mask(arr: np.ndarray, tol: int = 1) -> np.ndarray:
    bg = arr <= tol
    seed = np.zeros_like(bg, dtype=bool)
    seed[0, :] = bg[0, :]
    seed[-1, :] = bg[-1, :]
    seed[:, 0] = bg[:, 0]
    seed[:, -1] = bg[:, -1]
    lab, _ = label(bg)
    border_labels = set(np.unique(lab[seed]).tolist()) - {0}
    return np.isin(lab, list(border_labels))


def whiten(src: Path, dst: Path, dst_small: Path) -> None:
    im = Image.open(src).convert("L")
    arr = np.array(im)
    mask = outside_mask(arr, tol=1)
    arr_w = arr.copy()
    arr_w[mask] = 255
    out = Image.fromarray(arr_w, mode="L")
    out.save(dst, "PNG")
    print(f"wrote {dst} ({out.size})  bg-pix={mask.sum()}")
    if out.width > MAX_W:
        ratio = MAX_W / out.width
        small = out.resize((MAX_W, int(out.height * ratio)), Image.LANCZOS)
    else:
        small = out
    small.save(dst_small, "PNG")
    print(f"wrote {dst_small} ({small.size})")


def main():
    whiten(DATA / "layers" / "31.jpg",
           OUT / "layer_31_white_full.png",
           OUT / "layer_31_white.png")
    whiten(DATA / "composite.jpg",
           OUT / "composite_white_full.png",
           OUT / "composite_white.png")


if __name__ == "__main__":
    main()

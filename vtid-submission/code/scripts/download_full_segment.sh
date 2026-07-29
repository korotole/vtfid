#!/usr/bin/env bash
# Download the full-segment unwrapped layer stack, footprint mask and
# composite image for Scroll 5 (PHerc.~172) segment 20241108120732
# from the Vesuvius Challenge release.
#
# Target layout (relative to submission_package/):
#   data/full_segment/
#   ├── 20241108120732_flat_mask.png
#   ├── composite.jpg
#   └── layers/
#       ├── 00.jpg
#       ├── 01.jpg
#       ├── ...
#       └── 64.jpg
#
# Usage:
#   bash scripts/download_full_segment.sh
#
# Re-running is idempotent: existing files are skipped.  Requires curl.
# Total payload is ~250 MB.
#
# Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
#           Michal Haindl <haindl@utia.cas.cz>
# License:  CC BY-NC 4.0 (see LICENSE at the package root).
# Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
#            in Herculaneum Papyri" (submitted).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v curl >/dev/null 2>&1; then
  echo "ERROR: curl not found.  Install curl and re-run." >&2
  exit 1
fi

SEG_ID="20241108120732"
BASE_URL="https://dl.ash2txt.org/full-scrolls/Scroll5/PHerc172.volpkg/paths/${SEG_ID}"
DEST="data/full_segment"

mkdir -p "${DEST}/layers"

fetch() {
  local url="$1" out="$2"
  if [ -s "$out" ]; then
    echo "[skip]    $out (already present)"
    return
  fi
  echo "[fetch]   $url -> $out"
  curl --fail --location --silent --show-error --output "$out.part" "$url"
  mv "$out.part" "$out"
}

fetch "${BASE_URL}/${SEG_ID}_flat_mask.png" "${DEST}/${SEG_ID}_flat_mask.png"
fetch "${BASE_URL}/composite.jpg"           "${DEST}/composite.jpg"

for z in $(seq -w 0 64); do
  fetch "${BASE_URL}/layers/${z}.jpg" "${DEST}/layers/${z}.jpg"
done

echo
echo "Done.  ${DEST}/ populated:"
echo "  mask:      ${DEST}/${SEG_ID}_flat_mask.png"
echo "  composite: ${DEST}/composite.jpg"
echo "  layers:    ${DEST}/layers/{00..64}.jpg"

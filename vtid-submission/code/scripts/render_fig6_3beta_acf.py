#!/usr/bin/env python3
"""Reproduce Figure 6: interactive 3-D viewer of ACF^{3D}_{b=2} on specimen 3-beta.

Loads data/layers/3-beta/, computes the 3-D block autocorrelation, and
writes a self-contained Three.js HTML to out/ with a 0--255 threshold slider.

Author:   Oleksandr Korotetskyi <korotetskyi@utia.cas.cz>
          Michal Haindl <haindl@utia.cas.cz>
License:  CC BY-NC 4.0 (see LICENSE at the package root).
Paper:    "Volumetric Texture Analysis for Unsupervised Ink Detection
          in Herculaneum Papyri" (submitted).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import feat3d  # noqa: E402

SPEC = "3-beta"


def build_payload(acf_u8: np.ndarray, threshold: int,
                  dense_above: int, budget: int) -> str:
    """Voxels with v>dense_above are kept; the rest are random-sampled to fill budget."""
    D, H, W = acf_u8.shape
    dense = np.argwhere(acf_u8 > dense_above)
    low = np.argwhere(acf_u8 <= dense_above)
    n_dense, n_low = dense.shape[0], low.shape[0]
    n_keep_low = max(0, min(budget - n_dense, n_low))
    if 0 < n_keep_low < n_low:
        low = low[np.random.RandomState(42).choice(n_low, n_keep_low, replace=False)]
    else:
        low = low[:n_keep_low]

    coords = np.concatenate([dense, low], axis=0)
    vals = acf_u8[coords[:, 0], coords[:, 1], coords[:, 2]]
    order = np.argsort(-vals, kind="stable")
    coords, vals = coords[order], vals[order]

    enc = lambda a, dt: base64.b64encode(np.ascontiguousarray(a.astype(dt)).tobytes()).decode()
    return json.dumps({
        "n": int(coords.shape[0]),
        "xs_b64": enc(coords[:, 2], "<u2"),
        "ys_b64": enc(coords[:, 1], "<u2"),
        "zs_b64": enc(coords[:, 0], "<u1"),
        "vs_b64": enc(vals, "<u1"),
        "dims": {"D": int(D), "H": int(H), "W": int(W)},
        "spec": SPEC, "threshold": int(threshold),
        "dense_above": int(dense_above),
        "n_dense": int(n_dense), "n_low_total": int(n_low),
        "n_low_sample": int(n_keep_low),
    })


_HTML = """<!DOCTYPE html>
<html><head><meta charset='utf-8'><title>Fig. 6 viewer</title>
<style>
html,body{margin:0;background:#111;color:#ddd;font:13px sans-serif;overflow:hidden}
#panel{position:absolute;top:8px;left:8px;padding:10px 12px;background:#0009;border-radius:6px;z-index:10;min-width:260px}
#panel .row{display:flex;align-items:center;gap:8px;margin-top:6px}
#panel label{flex:0 0 70px;color:#aaa}
#panel input[type=range]{flex:1}
#panel .val{flex:0 0 56px;text-align:right;font-variant-numeric:tabular-nums}
#err{position:absolute;bottom:8px;left:8px;padding:6px 9px;background:#600d;color:#fee;border-radius:4px;z-index:10;display:none;max-width:80vw}
canvas{display:block}
</style>
<script type='importmap'>
{ "imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.163.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.163.0/examples/jsm/"
} }
</script>
</head><body>
<div id='panel'>
  <div id='title'></div>
  <div class='row'><label for='thr'>Threshold</label>
    <input id='thr' type='range' min='0' max='255' step='1'/>
    <span id='thrVal' class='val'></span></div>
  <div class='row'><label>Voxels</label>
    <span id='count' class='val' style='flex:1;text-align:left'></span></div>
</div>
<div id='err'></div>
<script type='module'>
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

addEventListener('error', e => {
  const el = document.getElementById('err');
  el.style.display = 'block';
  el.textContent = 'JS error: ' + (e.message || e);
});

const D_ = __PAYLOAD__;
const N = D_.n;
const b64 = s => { const b = atob(s), u = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u; };
const xs = new Uint16Array(b64(D_.xs_b64).buffer);
const ys = new Uint16Array(b64(D_.ys_b64).buffer);
const zs = b64(D_.zs_b64);
const vs = b64(D_.vs_b64);                  // sorted DESC

const { D, H, W } = D_.dims;
const cx = W/2, cy = H/2, cz = D/2, diag = Math.hypot(W, H, D);

const lowFrac = D_.n_low_total ? D_.n_low_sample / D_.n_low_total : 0;
document.getElementById('title').textContent =
  `${D_.spec}  ACF^3D_b=2  ` +
  `(${D_.n_dense.toLocaleString()} dense pts above v>${D_.dense_above}, ` +
  `${D_.n_low_sample.toLocaleString()} sampled below at ${(100*lowFrac).toFixed(1)}% rate)`;
const slider = document.getElementById('thr');
slider.value = D_.threshold;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x101014);
const camera = new THREE.PerspectiveCamera(55, innerWidth/innerHeight,
  Math.max(0.1, diag*0.001), diag*20);
camera.position.set(cx + W*0.9, cy + H*0.9, cz + D*2);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio || 1);
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(cx, cy, cz);
controls.enableDamping = true; controls.dampingFactor = 0.08;

const pos = new Float32Array(N * 3);
for (let i = 0; i < N; i++) {
  pos[3*i] = xs[i]; pos[3*i+1] = H - ys[i]; pos[3*i+2] = zs[i];
}
const col = new Float32Array(N * 3);
// Turbo colormap (Mikhailov 2019) — matches the project's volume viewer.
const turbo = t => {
  const x = Math.max(0, Math.min(1, t));
  const x2 = x*x, x3 = x2*x, x4 = x2*x2, x5 = x4*x;
  const r = 0.13572138 +  4.61539260*x - 42.66032258*x2 + 132.13108234*x3 - 152.94239396*x4 + 59.28637943*x5;
  const g = 0.09140261 +  2.19418839*x +  4.84296658*x2 -  14.18503333*x3 +   4.27729857*x4 +  2.82956604*x5;
  const b = 0.10667330 + 12.64194608*x - 60.58204836*x2 + 110.36276771*x3 -  89.90310912*x4 + 27.34824973*x5;
  const cl = v => Math.max(0, Math.min(1, v));
  return [cl(r), cl(g), cl(b)];
};

const geom = new THREE.BufferGeometry();
geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
geom.setAttribute('color',    new THREE.BufferAttribute(col, 3));
const colAttr = geom.getAttribute('color');
const mat = new THREE.PointsMaterial({
  size: 2, vertexColors: true, sizeAttenuation: false,
});
scene.add(new THREE.Points(geom, mat));

function apply(T) {
  let lo = 0, hi = N;
  while (lo < hi) { const m = (lo + hi) >> 1; if (vs[m] >= T) lo = m + 1; else hi = m; }
  geom.setDrawRange(0, lo);
  const denom = Math.max(1, 255 - T);
  // restrict t to [0.2, 0.85] — skip turbo's dark tails on both ends.
  for (let i = 0; i < lo; i++) {
    const [r, g, b] = turbo(0.2 + 0.65 * (vs[i] - T) / denom);
    col[3*i] = r; col[3*i+1] = g; col[3*i+2] = b;
  }
  colAttr.needsUpdate = true;
  document.getElementById('thrVal').textContent = T;
  document.getElementById('count').textContent = lo.toLocaleString() + ' / ' + N.toLocaleString();
}
slider.addEventListener('input', e => apply(+e.target.value));
apply(D_.threshold);

addEventListener('resize', () => {
  camera.aspect = innerWidth/innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});

(function loop() {
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(loop);
})();
</script>
</body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--threshold", type=int, default=155)
    ap.add_argument("--dense-above", type=int, default=140)
    ap.add_argument("--budget", type=int, default=1_500_000)
    args = ap.parse_args()

    files = sorted((REPO / "data" / "layers" / SPEC).glob(f"*_{SPEC}.jpg"))
    if not files:
        sys.exit(f"ERROR: no layer JPGs under data/layers/{SPEC}/")
    vol = np.stack([np.array(Image.open(p).convert("L"), dtype=np.uint8) for p in files], axis=0)
    print(f"loaded {SPEC}: shape={vol.shape}")

    acf = feat3d.autocorr3d(vol.astype(np.float32), block_size=2)
    lo, hi = float(acf.min()), float(acf.max())
    acf_u8 = (((acf - lo) / max(hi - lo, 1e-12)) * 255.0).astype(np.uint8)

    out = REPO / "out" / f"fig6_{SPEC}_acf2_T{args.threshold}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        _HTML.replace("__PAYLOAD__",
                      build_payload(acf_u8, args.threshold, args.dense_above, args.budget)),
        encoding="utf-8",
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

"""Draw predicted elytra width/length on 30 random beetles from the authoritative annotations file.

Source of truth for images/labels: /fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json. We use abs_individual_img_path directly (no re-derivation), run the ViT-B checkpoint through the real eval transform pipeline, and plot ONLY predictions (red=length, blue=width) at constant thickness. A CSV manifest maps each output to its full source path.
"""

import os
import sys

sys.path.insert(0, os.getcwd())  # repo root, so `import inference` resolves

import numpy as np
import polars as pl
from PIL import Image, ImageDraw

import btx.data.transforms as T
import btx.helpers
import btx.metrics
import btx.modeling
import btx.objectives.heatmap
from inference import forward_batch

ANN = "/fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json"
CKPT = "checkpoints/7wdeiefc/model.eqx"
OUT_DIR = "docs/experiments/019-full-measurements/results/random30_predictions"
MANIFEST = "docs/experiments/019-full-measurements/results/random30_manifest.csv"
N = 30
SEED = 0

LENGTH_RGB = (255, 45, 45)
WIDTH_RGB = (40, 175, 255)
LINE_W = 7
DOT_R = 8


def build_samples(rows: list[dict]) -> list[dict]:
    """Turn annotation rows into eval-transformed batch samples (img + affine)."""
    aug = T.AugmentConfig(go=False, size=256, normalize=True)
    tfms = T.make_transforms(aug, is_train=False)
    out = []
    for r in rows:
        width = length = scalebar = None
        for m in r["measurements"]:
            if m["measurement_type"] == "elytra_length":
                length = m["polyline"]
            elif m["measurement_type"] == "elytra_width":
                p = m["polyline"]
                width = [p[0], p[-1]] if len(p) == 4 else p
            elif m["measurement_type"] == "scalebar":
                scalebar = m["polyline"]
        assert width and length and scalebar, r["abs_individual_img_path"]
        sample = {
            "img_fpath": r["abs_individual_img_path"],
            "points_px": np.array(width + length, dtype=np.float32).reshape(2, 2, 2),
            "scalebar_px": np.array(scalebar, dtype=np.float32).reshape(2, 2),
            "scalebar_valid": np.bool_(True),
            "loss_mask": np.array([1.0, 1.0], dtype=np.float32),
        }
        for t in tfms:
            sample = t.map(sample)
        out.append(sample)
    return out


def collate(samples: list[dict]) -> dict:
    keys = ["img", "tgt", "loss_mask", "points_px", "scalebar_px", "scalebar_valid", "t_orig_from_aug", "oob_points_frac"]
    return {k: np.stack([s[k] for s in samples]) for k in keys}


def draw(img_fpath: str, coords_flat) -> Image.Image:
    img = Image.open(img_fpath).convert("RGB")
    d = ImageDraw.Draw(img)
    w0, w1, l0, l1 = np.asarray(coords_flat, dtype=float).reshape(4, 2)
    d.line([tuple(l0), tuple(l1)], fill=LENGTH_RGB, width=LINE_W)
    d.line([tuple(w0), tuple(w1)], fill=WIDTH_RGB, width=LINE_W)
    for p in (l0, l1):
        d.ellipse([p[0] - DOT_R, p[1] - DOT_R, p[0] + DOT_R, p[1] + DOT_R], fill=LENGTH_RGB)
    for p in (w0, w1):
        d.ellipse([p[0] - DOT_R, p[1] - DOT_R, p[0] + DOT_R, p[1] + DOT_R], fill=WIDTH_RGB)
    return img


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pl.read_json(ANN)

    def valid(r: dict) -> bool:
        # Same rule the biorepo dataset enforces: every measurement is a 2-point line,
        # except elytra_width may be a 4-point polyline (we keep its two outer points).
        for m in r["measurements"]:
            n = len(m["polyline"])
            if n == 2:
                continue
            if m["measurement_type"] == "elytra_width" and n == 4:
                continue
            return False
        return True

    rows = [
        r
        for r in df.iter_rows(named=True)
        if os.path.isfile(r["abs_individual_img_path"]) and valid(r)
    ]
    print(f"{len(rows)}/{len(df)} annotations have surviving images and valid 2-point lines")

    rng = np.random.default_rng(SEED)
    picks = [rows[i] for i in rng.choice(len(rows), size=N, replace=False)]

    model, _cfg, obj_cfg = btx.modeling.load_ckpt(__import__("pathlib").Path(CKPT))
    assert isinstance(obj_cfg, btx.objectives.heatmap.Config)

    samples = build_samples(picks)
    batch = collate(samples)
    batch, _ = btx.helpers.to_device(batch)
    aux = forward_batch(model, batch, heatmap_cfg=obj_cfg)
    preds = np.asarray(aux.pred_coords_px).reshape(N, 8)
    werr = np.asarray(aux.width_line_err_cm)
    lerr = np.asarray(aux.length_line_err_cm)

    manifest = []
    for i, (r, coords) in enumerate(zip(picks, preds)):
        species = r["scientific_name"].replace(" ", "_")
        out_fpath = f"{OUT_DIR}/{i:02d}_{species}.png"
        draw(r["abs_individual_img_path"], coords).save(out_fpath)
        manifest.append({
            "idx": i,
            "scientific_name": r["scientific_name"],
            "source_img_fpath": r["abs_individual_img_path"],
            "preview_fpath": os.path.abspath(out_fpath),
            "width_err_cm": round(float(werr[i]), 4),
            "length_err_cm": round(float(lerr[i]), 4),
        })
    pl.DataFrame(manifest).write_csv(MANIFEST)
    print("wrote", MANIFEST)
    for m in manifest:
        print(f"{m['idx']:02d}  w={m['width_err_cm']:.4f} l={m['length_err_cm']:.4f}  {m['source_img_fpath']}")


if __name__ == "__main__":
    main()

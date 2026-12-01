"""Draw predicted elytra width/length on 30 beetles, each a DIFFERENT species.

Source of truth: /fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json. Many rows record a purged /fs/scratch/.../Subset-Exp path; those same crops still live under /fs/ess/PAS2136/CarabidImaging, so we remap each stale path to its real location by matching (group-folder id + basename) uniquely. We then pick 30 distinct species at random, one beetle each, run the ViT-B checkpoint, and plot predictions only. A CSV manifest records the resolved source path per output.
"""

import os
import sys

sys.path.insert(0, os.getcwd())  # repo root, so `import inference` resolves

from collections import defaultdict

import numpy as np
import polars as pl
from PIL import Image, ImageDraw

import btx.data.transforms as T
import btx.helpers
import btx.modeling
import btx.objectives.heatmap
from inference import forward_batch

ANN = "/fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json"
CARABID_ROOT = "/fs/ess/PAS2136/CarabidImaging"
CKPT = "checkpoints/7wdeiefc/model.eqx"
OUT_DIR = "docs/experiments/019-full-measurements/results/species30_predictions"
MANIFEST = "docs/experiments/019-full-measurements/results/species30_manifest.csv"
N = 30
SEED = 0

LENGTH_RGB = (255, 45, 45)
WIDTH_RGB = (40, 175, 255)
LINE_W = 7
DOT_R = 8


def valid(r: dict) -> bool:
    for m in r["measurements"]:
        n = len(m["polyline"])
        if n == 2:
            continue
        if m["measurement_type"] == "elytra_width" and n == 4:
            continue
        return False
    return True


def build_basename_index() -> dict[str, list[str]]:
    idx: dict[str, list[str]] = defaultdict(list)
    for dirpath, _dirs, files in os.walk(CARABID_ROOT):
        for f in files:
            if f.endswith(".png"):
                idx[f].append(os.path.join(dirpath, f))
    return idx


def resolve(r: dict, idx: dict[str, list[str]]) -> str | None:
    """Map a (possibly stale) annotation path to a real CarabidImaging path.

    Requires the group-folder id AND basename to identify exactly one file.
    """
    b = os.path.basename(r["abs_individual_img_path"])
    folder = os.path.basename(os.path.dirname(r["abs_individual_img_path"]))
    hits = [h for h in idx.get(b, []) if folder in h]
    return hits[0] if len(hits) == 1 else None


def build_samples(picks: list[dict]) -> list[dict]:
    aug = T.AugmentConfig(go=False, size=256, normalize=True)
    tfms = T.make_transforms(aug, is_train=False)
    out = []
    for p in picks:
        r = p["row"]
        width = length = scalebar = None
        for m in r["measurements"]:
            if m["measurement_type"] == "elytra_length":
                length = m["polyline"]
            elif m["measurement_type"] == "elytra_width":
                pts = m["polyline"]
                width = [pts[0], pts[-1]] if len(pts) == 4 else pts
            elif m["measurement_type"] == "scalebar":
                scalebar = m["polyline"]
        assert width and length and scalebar, p["path"]
        sample = {
            "img_fpath": p["path"],  # resolved real path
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

    print("indexing CarabidImaging...")
    idx = build_basename_index()

    # Resolve every valid row to a real path, grouped by species.
    by_species: dict[str, list[dict]] = defaultdict(list)
    for r in df.iter_rows(named=True):
        if not valid(r):
            continue
        path = resolve(r, idx)
        if path is None:
            continue
        by_species[r["scientific_name"]].append({"row": r, "path": path})
    print(f"{len(by_species)} species have a uniquely-resolvable image")

    assert len(by_species) >= N, f"only {len(by_species)} species available, need {N}"

    rng = np.random.default_rng(SEED)
    species = sorted(by_species)
    chosen = [species[i] for i in rng.choice(len(species), size=N, replace=False)]
    picks = [by_species[s][int(rng.integers(len(by_species[s])))] for s in chosen]

    model, _cfg, obj_cfg = btx.modeling.load_ckpt(__import__("pathlib").Path(CKPT))
    assert isinstance(obj_cfg, btx.objectives.heatmap.Config)

    batch = collate(build_samples(picks))
    batch, _ = btx.helpers.to_device(batch)
    aux = forward_batch(model, batch, heatmap_cfg=obj_cfg)
    preds = np.asarray(aux.pred_coords_px).reshape(N, 8)
    werr, lerr = np.asarray(aux.width_line_err_cm), np.asarray(aux.length_line_err_cm)

    manifest = []
    for i, (p, coords) in enumerate(zip(picks, preds)):
        species_name = p["row"]["scientific_name"]
        out_fpath = f"{OUT_DIR}/{i:02d}_{species_name.replace(' ', '_')}.png"
        draw(p["path"], coords).save(out_fpath)
        manifest.append({
            "idx": i,
            "scientific_name": species_name,
            "source_img_fpath": p["path"],
            "preview_fpath": os.path.abspath(out_fpath),
            "width_err_cm": round(float(werr[i]), 4),
            "length_err_cm": round(float(lerr[i]), 4),
        })
    pl.DataFrame(manifest).write_csv(MANIFEST)
    print("wrote", MANIFEST)
    for m in manifest:
        print(f"{m['idx']:02d}  {m['scientific_name']:34}  {m['source_img_fpath']}")


if __name__ == "__main__":
    main()

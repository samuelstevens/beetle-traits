"""Save 20 individual prediction-overlay PNGs for hand-picking a collage.

Source: biorepo val (hand-annotated) inference results. We keep only upright, well-aligned beetles and draw ONLY the predicted elytra width/length lines (no ground truth), at a constant thickness across all images (the thickness that looked good on Calosoma calidum). Output images have no whitespace: each PNG is the specimen crop with lines drawn on it.
"""

import os

import numpy as np
import polars as pl
from PIL import Image, ImageDraw

RUNS = ["7wdeiefc", "1ykzeqat"]
RESULT_DIR = "docs/experiments/011-round2-results/results"
OUT_DIR = "docs/experiments/019-full-measurements/results/prediction_previews"

LENGTH_RGB = (255, 45, 45)  # red
WIDTH_RGB = (40, 175, 255)  # cyan-blue

# Constant across every image (the thickness/dot Calosoma calidum got and looked good).
LINE_W = 7
DOT_R = 8

N_IMAGES = 20
UPRIGHT_MAX_DEG = 30.0  # length line must be within this many degrees of vertical


def length_angle_from_vertical(coords) -> float:
    c = np.asarray(coords, dtype=float).reshape(4, 2)
    dx, dy = c[3] - c[2]  # l1 - l0
    return float(np.degrees(np.arctan2(abs(dx), abs(dy))))  # 0 == vertical


def pick() -> list[dict]:
    frames = [pl.read_parquet(f"{RESULT_DIR}/{r}.parquet") for r in RUNS]
    df = pl.concat(frames).unique(subset=["img_fpath"], keep="first")
    df = df.with_columns(
        (pl.col("width_line_err_cm") + pl.col("length_line_err_cm")).alias("tot")
    ).sort("tot")

    # Upright + image on disk, kept in ascending-error order.
    by_species: dict[str, list[dict]] = {}
    for r in df.iter_rows(named=True):
        if not os.path.isfile(r["img_fpath"]):
            continue
        if length_angle_from_vertical(r["pred_coords_px"]) >= UPRIGHT_MAX_DEG:
            continue
        by_species.setdefault(r["scientific_name"], []).append(r)

    # Round-robin across species so the set is varied, best-aligned first within each.
    order = sorted(by_species, key=lambda s: by_species[s][0]["tot"])
    picked: list[dict] = []
    while len(picked) < N_IMAGES and any(by_species[s] for s in order):
        for s in order:
            if by_species[s]:
                picked.append(by_species[s].pop(0))
                if len(picked) >= N_IMAGES:
                    break
    return picked


def draw(row) -> Image.Image:
    img = Image.open(row["img_fpath"]).convert("RGB")
    draw = ImageDraw.Draw(img)
    w0, w1, l0, l1 = np.asarray(row["pred_coords_px"], dtype=float).reshape(4, 2)

    def line(p, q, rgb):
        draw.line([tuple(p), tuple(q)], fill=rgb, width=LINE_W)

    def dot(p, rgb):
        x, y = p
        draw.ellipse([x - DOT_R, y - DOT_R, x + DOT_R, y + DOT_R], fill=rgb)

    line(l0, l1, LENGTH_RGB)
    line(w0, w1, WIDTH_RGB)
    for p in (l0, l1):
        dot(p, LENGTH_RGB)
    for p in (w0, w1):
        dot(p, WIDTH_RGB)
    return img


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = pick()
    assert len(rows) == N_IMAGES, f"only found {len(rows)} upright candidates"
    for i, row in enumerate(rows):
        species = row["scientific_name"].replace(" ", "_")
        out = f"{OUT_DIR}/{i:02d}_{species}.png"
        draw(row).save(out)
        print(f"{out}  (w+l err = {row['tot']:.4f} cm)")


if __name__ == "__main__":
    main()

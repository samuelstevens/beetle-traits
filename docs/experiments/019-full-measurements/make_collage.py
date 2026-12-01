"""Render prediction-only elytra width/length overlays into 3- and 5-beetle collages.

Uses precomputed inference results (docs/experiments/011-round2-results/results/7wdeiefc.parquet), which are biorepo val (hand-annotated) beetles. We pick low-error, well-aligned samples and plot ONLY the predicted lines (no ground truth), thick, on the original images.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from PIL import Image, ImageDraw

RESULTS = "docs/experiments/011-round2-results/results/7wdeiefc.parquet"

# Bright, high-contrast colors that pop on dark specimens / pale background.
LENGTH_RGB = (255, 45, 45)  # red
WIDTH_RGB = (40, 175, 255)  # cyan-blue

# Hand-picked well-aligned beetles, one per species for visual variety.
# (basename fragment, pretty species label)
PICKS = [
    ("Calosoma_calidum-Atray-Y2019-NEON.BET.D09.004169-NEON.BET.D09.005646_5.png", "Calosoma calidum"),
    ("Notiophilus_novemstriatus-Btray-Y2022-NEON.BET.D11.002687-NEON.BET.D11.002938_13.png", "Notiophilus novemstriatus"),
    ("Harpalus_amputatus-Btray-Y2014-NEON.BET.D10.002190-NEON.BET.D10.002394_10.png", "Harpalus amputatus"),
    ("Piosoma_setosum-Atray-Y2021-NEON.BET.D10.013465-NEON.BET.D10.014828_15.png", "Piosoma setosum"),
    ("Axinopalpus_biplagiatus-Ctray-Y2018-NEON.BET.D10.007904-NEON.BET.D10.008034_5.png", "Axinopalpus biplagiatus"),
]


def load_rows():
    df = pl.read_parquet(RESULTS)
    rows = {}
    for r in df.iter_rows(named=True):
        rows[os.path.basename(r["img_fpath"])] = r
    out = []
    for frag, label in PICKS:
        assert frag in rows, f"missing {frag}"
        out.append((rows[frag], label))
    return out


def draw_pred(row) -> Image.Image:
    """Draw predicted width + length lines (thick) on the original image. No GT."""
    img = Image.open(row["img_fpath"]).convert("RGB")
    draw = ImageDraw.Draw(img)

    coords = np.asarray(row["pred_coords_px"], dtype=float)  # [w0x,w0y,w1x,w1y,l0x,l0y,l1x,l1y]
    (w0, w1, l0, l1) = coords.reshape(4, 2)

    # Scale line width / dot radius to image size so thickness reads on any crop.
    lw = max(6, round(img.width / 55))
    rad = max(7, round(img.width / 45))

    def line(p, q, rgb):
        draw.line([tuple(p), tuple(q)], fill=rgb, width=lw)

    def dot(p, rgb):
        x, y = p
        draw.ellipse([x - rad, y - rad, x + rad, y + rad], fill=rgb)

    line(l0, l1, LENGTH_RGB)
    line(w0, w1, WIDTH_RGB)
    for p in (l0, l1):
        dot(p, LENGTH_RGB)
    for p in (w0, w1):
        dot(p, WIDTH_RGB)
    return img


def collage(items, out_fpath, ncols):
    n = len(items)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (row, label) in zip(axes, items):
        ax.imshow(draw_pred(row))
        ax.set_title(label, fontsize=13, style="italic", pad=6)
    # Shared legend for the two predicted traits.
    handles = [
        plt.Line2D([0], [0], color=np.array(LENGTH_RGB) / 255, lw=4, label="Predicted elytra length"),
        plt.Line2D([0], [0], color=np.array(WIDTH_RGB) / 255, lw=4, label="Predicted elytra width"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_fpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_fpath)


def main():
    items = load_rows()
    collage(items[:3], "beetle_predictions_3.png", ncols=3)
    collage(items[:5], "beetle_predictions_5.png", ncols=5)


if __name__ == "__main__":
    main()

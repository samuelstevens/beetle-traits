"""Draw predicted lines on a random sample of images from a `measure.py` CSV, as one PNG grid.

Elytra predictions draw the length line in yellow and the width line in cyan; scale-bar predictions draw the bar in magenta. Use it to check a sample of predictions by eye before trusting a full run.

USAGE:
------
  uv run measure.py --imgs-dpath crops/ --out-fpath lengths.csv
  uv run python -m btx.scripts.draw_predictions --preds-fpath lengths.csv --out-fpath sample.png --n 8
  uv run python -m btx.scripts.draw_predictions --preds-fpath lengths.csv --out-fpath sample.png --title-col scientific_name   # any extra column you added
"""

import dataclasses
import logging
import pathlib

import beartype
import polars as pl
import tyro
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger("draw-predictions")

_LENGTH_RGB = (255, 215, 0)
_WIDTH_RGB = (0, 220, 255)
_BAR_RGB = (255, 0, 200)
_ELYTRA_COLS = (
    "length_x0",
    "length_y0",
    "length_x1",
    "length_y1",
    "width_x0",
    "width_y0",
    "width_x1",
    "width_y1",
)
_BAR_COLS = ("x0", "y0", "x1", "y1")


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    preds_fpath: pathlib.Path
    """CSV written by measure.py (either --kind)."""
    out_fpath: pathlib.Path = pathlib.Path("predictions.png")
    """Output PNG."""
    n: int = 8
    """How many images to draw; all of them if the CSV has fewer."""
    seed: int = 0
    """Seed for the random sample."""
    n_cols: int = 8
    """Images per row."""
    tile_h: int = 360
    """Height in pixels of each drawn image; widths keep the aspect ratio."""
    title_col: str = ""
    """Column to print above each image (e.g. a species name). Empty: the file name."""


@beartype.beartype
def get_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in (
        "DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "Arial.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@beartype.beartype
def draw_one(row: dict, *, tile_h: int, title: str, font) -> Image.Image:
    """One image scaled to tile_h, with its predicted lines and a title strip above."""
    with Image.open(row["img_fpath"]) as im:
        img = im.convert("RGB")
    scale = tile_h / img.height
    img = img.resize(
        (max(1, round(img.width * scale)), tile_h), Image.Resampling.BILINEAR
    )
    draw = ImageDraw.Draw(img)
    lw = max(2, tile_h // 120)
    r = lw * 2

    lines = []
    if all(c in row for c in _ELYTRA_COLS):
        lines = [("length", _LENGTH_RGB), ("width", _WIDTH_RGB)]
        pts = {
            k: [
                (row[f"{k}_x0"] * scale, row[f"{k}_y0"] * scale),
                (row[f"{k}_x1"] * scale, row[f"{k}_y1"] * scale),
            ]
            for k, _ in lines
        }
    else:
        lines = [("bar", _BAR_RGB)]
        pts = {
            "bar": [
                (row["x0"] * scale, row["y0"] * scale),
                (row["x1"] * scale, row["y1"] * scale),
            ]
        }
    for key, rgb in lines:
        p0, p1 = pts[key]
        draw.line([p0, p1], fill=rgb, width=lw)
        for x, y in (p0, p1):
            draw.ellipse([x - r, y - r, x + r, y + r], fill=rgb, outline=(0, 0, 0))

    title_h = int(getattr(font, "size", 12)) + 12
    # Widen the tile (white margins) when the title is wider than the image, so it is never cut off.
    tile_w = max(img.width, int(draw.textlength(title, font=font)) + 8)
    tile = Image.new("RGB", (tile_w, img.height + title_h), "white")
    tile.paste(img, ((tile_w - img.width) // 2, title_h))
    ImageDraw.Draw(tile).text(
        (tile_w / 2, title_h / 2), title, fill="black", font=font, anchor="mm"
    )
    return tile


@beartype.beartype
def main(cfg: Config) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )
    df = pl.read_csv(cfg.preds_fpath)
    is_elytra = all(c in df.columns for c in _ELYTRA_COLS)
    msg = f"'{cfg.preds_fpath}' has neither elytra columns {_ELYTRA_COLS} nor scale-bar columns {_BAR_COLS}; is it a measure.py CSV?"
    assert is_elytra or all(c in df.columns for c in _BAR_COLS), msg
    msg = f"Column '{cfg.title_col}' not in {df.columns}"
    assert not cfg.title_col or cfg.title_col in df.columns, msg

    sample = df.sample(min(cfg.n, df.height), seed=cfg.seed)
    font = get_font(max(12, cfg.tile_h // 22))
    tiles = []
    for row in sample.iter_rows(named=True):
        title = (
            str(row[cfg.title_col])
            if cfg.title_col
            else pathlib.Path(row["img_fpath"]).stem
        )
        tiles.append(draw_one(row, tile_h=cfg.tile_h, title=title, font=font))

    pad = 12
    rows = [tiles[i : i + cfg.n_cols] for i in range(0, len(tiles), cfg.n_cols)]
    grid_w = max(sum(t.width for t in r) + pad * (len(r) + 1) for r in rows)
    grid_h = sum(max(t.height for t in r) for r in rows) + pad * (len(rows) + 1)
    if is_elytra:
        legend_h = int(getattr(font, "size", 12)) + 16
        grid_h += legend_h
    grid = Image.new("RGB", (grid_w, grid_h), "white")
    y = pad
    for r in rows:
        x = pad
        for t in r:
            grid.paste(t, (x, y))
            x += t.width + pad
        y += max(t.height for t in r) + pad
    if is_elytra:
        draw = ImageDraw.Draw(grid)
        x = pad
        for label, rgb in (
            ("elytra length", _LENGTH_RGB),
            ("elytra width", _WIDTH_RGB),
        ):
            draw.line(
                [(x, y + legend_h / 2), (x + 40, y + legend_h / 2)], fill=rgb, width=6
            )
            draw.text(
                (x + 50, y + legend_h / 2), label, fill="black", font=font, anchor="lm"
            )
            x += 60 + int(draw.textlength(label, font=font)) + 30

    cfg.out_fpath.parent.mkdir(parents=True, exist_ok=True)
    grid.save(cfg.out_fpath)
    logger.info(
        "Drew %d of %d predictions to '%s'.", len(tiles), df.height, cfg.out_fpath
    )


if __name__ == "__main__":
    main(tyro.cli(Config))

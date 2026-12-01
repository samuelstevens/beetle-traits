"""Visualize beetle ordering from allIndividuals.csv on a group image.

Template-matches each individual crop back onto the group image, then
draws a bounding box and CSV Order label at each beetle's location.

USAGE:
------
  uv run -m btx.scripts.visualize_csv_ordering \\
    --group-image Scaphinotus_marginatus-Btray-Y2018-NEON.BET.D16.001058-NEON.BET.D16.001896.png

  # Custom output path:
  uv run -m btx.scripts.visualize_csv_ordering \\
    --group-image IMG.png --output ./out.png
"""

import dataclasses
import logging
import pathlib

import beartype
import polars as pl
import tyro
from PIL import Image, ImageDraw, ImageFont

from btx.scripts.format_biorepo import template_match_beetles

logger = logging.getLogger(__name__)
log_format = "%(asctime)s %(levelname)s %(name)s: %(message)s"


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    group_image: str
    """Filename of the group image (e.g. 'IMG.png'), looked up under group_images_dpath."""

    group_images_dpath: pathlib.Path = pathlib.Path(
        "/fs/ess/PAS2136/CarabidImaging/Output/plotted_trays"
    )
    """Directory containing group images."""

    individuals_dpath: pathlib.Path = pathlib.Path(
        "/fs/ess/PAS2136/CarabidImaging/Output/cropped_images"
    )
    """Directory containing per-group subdirectories of individual beetle images."""

    metadata_csv: pathlib.Path = pathlib.Path(
        "/fs/ess/PAS2136/CarabidImaging/allIndividuals.csv"
    )
    """allIndividuals.csv with imageID, Order, scientificName columns."""

    output: pathlib.Path | None = None
    """Output path for the annotated image. Defaults to ./<group_stem>_csv_ordering.png."""

    bbox_color: tuple[int, int, int] = (255, 50, 50)
    bbox_width: int = 5
    text_color: tuple[int, int, int] = (255, 255, 255)
    font_size: int = 36


@beartype.beartype
def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format=log_format)

    group_image_path = cfg.group_images_dpath / cfg.group_image
    assert group_image_path.exists(), f"Group image not found: {group_image_path}"

    group_stem = group_image_path.stem
    individual_dir = cfg.individuals_dpath / group_stem
    assert individual_dir.exists(), f"Individual images dir not found: {individual_dir}"

    individual_paths = sorted(individual_dir.glob(f"{group_stem}_*.png"))
    assert individual_paths, f"No individual images found in {individual_dir}"
    logger.info("Found %d individual images", len(individual_paths))

    metadata = (
        pl
        .read_csv(cfg.metadata_csv, null_values=["NA", "N/A", "", "-Inf"])
        .filter(pl.col("imageID") == cfg.group_image)
        .select(["Order", "scientificName", "individualID"])
    )
    logger.info("Found %d CSV rows for this image", len(metadata))

    # Build a lookup: filename_position -> row dict
    csv_lookup: dict[int, dict] = {}
    for row in metadata.iter_rows(named=True):
        csv_lookup[int(row["Order"])] = row

    matches = template_match_beetles(group_image_path, individual_paths)
    assert matches, f"Template matching failed for {cfg.group_image}"
    logger.info("Template matched %d beetles", len(matches))

    img = Image.open(group_image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", cfg.font_size)
        font_small = ImageFont.truetype("arial.ttf", cfg.font_size - 10)
    except OSError:
        font = ImageFont.load_default()
        font_small = font

    for match in matches:
        order = match.filename_position
        bbox = [match.x, match.y, match.x + match.width, match.y + match.height]
        draw.rectangle(bbox, outline=cfg.bbox_color, width=cfg.bbox_width)

        label_order = f"#{order}"
        text_pos = (match.x + 8, match.y + 8)
        bbox_order = draw.textbbox(text_pos, label_order, font=font)
        draw.rectangle(bbox_order, fill=(0, 0, 0))
        draw.text(text_pos, label_order, fill=cfg.text_color, font=font)

        row = csv_lookup.get(order)
        if row and row.get("scientificName"):
            name = row["scientificName"]
            # Abbreviate to "G. species" to save space
            parts = name.split()
            if len(parts) >= 2:
                name = f"{parts[0][0]}. {parts[1]}"
            name_pos = (match.x + 8, match.y + 8 + cfg.font_size + 4)
            bbox_name = draw.textbbox(name_pos, name, font=font_small)
            draw.rectangle(bbox_name, fill=(0, 0, 0))
            draw.text(name_pos, name, fill=(200, 255, 200), font=font_small)
        elif order not in csv_lookup:
            logger.warning("No CSV row for Order=%d in %s", order, cfg.group_image)

    output_fpath = cfg.output or pathlib.Path(f"{group_stem}_csv_ordering.png")
    output_fpath.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_fpath, format="PNG")
    logger.info("Saved annotated image to: %s", output_fpath)


if __name__ == "__main__":
    main(tyro.cli(Config))

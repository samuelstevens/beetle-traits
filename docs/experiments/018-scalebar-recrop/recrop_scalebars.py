"""Convert manual CVAT scalebar bounding boxes into a bboxes.json for inference.

Annotators redrew scalebar bounding boxes for images whose auto-detected red box
(detect_scalebar_bboxes.py) was wrong or flagged for recheck. Those corrections
live in CVAT XML exports (ScalebarAnnotations*.xml), one <box> per <image> in
original-image pixel coordinates (xtl, ytl, xbr, ybr).

This script:
  1. Parses each XML and resolves every image name to its FinalImages path.
  2. Converts each box to {x, y, w, h} (original-image coords), clamped to bounds.
  3. Writes a bboxes.json keyed by absolute image path -- the exact format that
     btx.scalebar_infer.run consumes.
  4. Optionally saves a PNG crop of each scalebar for visual QC.

The resulting bboxes.json feeds straight into sweeps/infer.py to get px_per_cm.

USAGE:
------
  uv run python docs/experiments/018-scalebar-recrop/recrop_scalebars.py
"""

import dataclasses
import json
import logging
import pathlib
import xml.etree.ElementTree as ET

import beartype
import tyro
from PIL import Image

log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
logger = logging.getLogger("recrop-scalebars")

_SCALEBAR_DPATH = pathlib.Path(
    "/fs/ess/PAS2136/CarabidImaging/Output-Finalized/Scalebar"
)
_FINAL_IMAGES_DPATH = pathlib.Path("/fs/ess/PAS2136/CarabidImaging/Images/FinalImages")
# Subdirs of FinalImages searched (in order) to resolve an image name.
_IMAGE_SUBDIRS = ("ABTrays", "CTrays", "MicroscopePR", "SmallBeetles")


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    xml_fpaths: tuple[pathlib.Path, ...] = (
        _SCALEBAR_DPATH / "ScalebarAnnotations1.xml",
        _SCALEBAR_DPATH / "ScalebarAnnotations2.xml",
    )
    """CVAT XML exports with one scalebar box per image."""
    final_images_dpath: pathlib.Path = _FINAL_IMAGES_DPATH
    """Root holding the original full-resolution group images."""
    out_bboxes_fpath: pathlib.Path = pathlib.Path(
        "/fs/ess/PAS2136/cain429/beetles/beetle-traits/scalebar_recrop/bboxes.json"
    )
    """Output bboxes.json keyed by absolute image path."""
    crops_dpath: pathlib.Path = pathlib.Path(
        "/fs/ess/PAS2136/cain429/beetles/beetle-traits/scalebar_recrop/crops"
    )
    """Directory for QC crop PNGs."""
    save_crops: bool = True
    """Whether to write a cropped scalebar PNG per image."""


@beartype.beartype
def _resolve_image_fpath(
    name: str, final_images_dpath: pathlib.Path
) -> pathlib.Path | None:
    """Find an image by basename across the known FinalImages subdirs."""
    for subdir in _IMAGE_SUBDIRS:
        candidate = final_images_dpath / subdir / name
        if candidate.exists():
            return candidate
    return None


@beartype.beartype
def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format=log_format)

    cfg.out_bboxes_fpath.parent.mkdir(parents=True, exist_ok=True)
    if cfg.save_crops:
        cfg.crops_dpath.mkdir(parents=True, exist_ok=True)

    bboxes: dict[str, dict] = {}
    n_missing = 0
    n_dup = 0

    for xml_fpath in cfg.xml_fpaths:
        assert xml_fpath.exists(), f"XML not found: '{xml_fpath}'"
        images = ET.parse(xml_fpath).getroot().findall("image")
        logger.info("Parsed %d images from '%s'", len(images), xml_fpath.name)

        for image in images:
            name = image.get("name")
            assert name is not None, f"<image> without name in '{xml_fpath}'"
            img_w = int(image.get("width"))
            img_h = int(image.get("height"))

            boxes = image.findall("box")
            assert len(boxes) == 1, (
                f"Expected exactly 1 box for '{name}', got {len(boxes)}"
            )
            box = boxes[0]

            img_fpath = _resolve_image_fpath(name, cfg.final_images_dpath)
            if img_fpath is None:
                logger.warning("Image not found under FinalImages: '%s'", name)
                n_missing += 1
                continue

            # CVAT gives float corners in original-image coords; clamp to bounds.
            xtl = max(0.0, float(box.get("xtl")))
            ytl = max(0.0, float(box.get("ytl")))
            xbr = min(float(img_w), float(box.get("xbr")))
            ybr = min(float(img_h), float(box.get("ybr")))
            assert xbr > xtl and ybr > ytl, (
                f"Degenerate box for '{name}': ({xtl},{ytl},{xbr},{ybr})"
            )

            x, y = round(xtl), round(ytl)
            w, h = round(xbr) - x, round(ybr) - y

            key = str(img_fpath)
            if key in bboxes:
                logger.warning("Duplicate annotation for '%s'; later wins", name)
                n_dup += 1
            bboxes[key] = {"x": x, "y": y, "w": w, "h": h}

            if not cfg.save_crops:
                continue
            with Image.open(img_fpath) as im:
                im.crop((x, y, x + w, y + h)).convert("RGB").save(
                    cfg.crops_dpath / f"{img_fpath.stem}_scalebar.png"
                )

    with cfg.out_bboxes_fpath.open("w") as fd:
        json.dump(bboxes, fd, indent=2)

    logger.info("=" * 60)
    logger.info("DONE")
    logger.info("  Bboxes written:  %d", len(bboxes))
    logger.info("  Missing images:  %d", n_missing)
    logger.info("  Duplicate keys:  %d", n_dup)
    logger.info("  Bboxes JSON: '%s'", cfg.out_bboxes_fpath)
    if cfg.save_crops:
        logger.info("  Crops dir:   '%s'", cfg.crops_dpath)


if __name__ == "__main__":
    tyro.cli(main)

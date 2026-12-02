"""List every NEON BioRepo beetle crop in a CSV for `btx.data.biorepo` with `split="unlabeled"`.

Walks `<crops_dpath>/<tray>/<tray>_<N>.png`, where N is the beetle's position in the tray, and joins taxon metadata from allIndividuals.csv by (tray, Order == N). No template matching and no renaming: positions come from the filenames.

Used twice in the pipeline behind the released models (inputs under /fs/ess/PAS2136/CarabidImaging):
- Active learning: the unlabeled pool the uncertainty ranking ran over. Defaults: `Output/cropped_images`, tray paths included (`add_scalebar_to_unlabeled.py` joins on them), beetles without metadata dropped, optionally excluding already-labeled beetles with --labeled-annotations.
- Final measurements (experiment 019): every finalized crop. Run with --crops-dpath .../Output-Finalized/Cropped/cropped --group-images-dpath None --keep-without-metadata, optionally --groups-fpath to re-run only re-cropped trays.

USAGE:
------
  uv run python -m btx.scripts.format_unlabeled_biorepo --out-fpath unlabeled.csv --labeled-annotations data/biorepo-formatted/annotations.json
  uv run python -m btx.scripts.format_unlabeled_biorepo --out-fpath finalized_beetles.csv --crops-dpath /fs/ess/PAS2136/CarabidImaging/Output-Finalized/Cropped/cropped --group-images-dpath None --keep-without-metadata
"""

import csv
import dataclasses
import json
import logging
import pathlib

import beartype
import tyro

log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
logger = logging.getLogger("format-unlabeled-biorepo")

_CI_DPATH = pathlib.Path("/fs/ess/PAS2136/CarabidImaging")
_COLS = [
    "beetle_position",
    "group_img",
    "rel_group_img_path",
    "abs_group_img_path",
    "rel_individual_img_path",
    "abs_individual_img_path",
    "individual_id",
    "taxon_id",
    "scientific_name",
]
_META_COLS = ("individual_id", "taxon_id", "scientific_name")


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    out_fpath: pathlib.Path
    """Output CSV."""
    crops_dpath: pathlib.Path = _CI_DPATH / "Output" / "cropped_images"
    """Per-tray directories of beetle crops."""
    group_images_dpath: pathlib.Path | None = _CI_DPATH / "Output" / "plotted_trays"
    """Tray images. If set, tray path columns are filled and beetles whose tray image is missing are dropped. If None, tray path columns are left empty."""
    root: pathlib.Path = _CI_DPATH
    """`rel_*` columns are written relative to this directory."""
    metadata_csv: pathlib.Path = _CI_DPATH / "allIndividuals.csv"
    """Taxon metadata keyed by (imageID, Order)."""
    keep_without_metadata: bool = False
    """Keep beetles with no (or incomplete) metadata, with blank metadata columns. By default they are dropped."""
    labeled_annotations: pathlib.Path | None = None
    """Labeled annotations JSON; beetles whose individual_id appears there are dropped."""
    groups_fpath: pathlib.Path | None = None
    """File with one tray stem per line; if set, only those trays are listed."""


@beartype.beartype
def load_metadata(fpath: pathlib.Path) -> dict[tuple[str, int], dict[str, str]]:
    """{(tray stem, order): {individual_id, taxon_id, scientific_name}}, with missing values as ''."""
    meta: dict[tuple[str, int], dict[str, str]] = {}
    with fpath.open(encoding="utf-8") as fd:
        for row in csv.DictReader(fd):
            image_id = row.get("imageID") or ""
            order_str = row.get("Order") or ""
            if not image_id or image_id == "NA" or not order_str or order_str == "NA":
                continue
            try:
                order = int(order_str)
            except ValueError:
                continue
            meta[(image_id.removesuffix(".png"), order)] = {
                "individual_id": row.get("individualID") or "",
                "taxon_id": row.get("taxonID") or "",
                "scientific_name": row.get("scientificName") or "",
            }
    logger.info("Loaded metadata for %d (tray, position) pairs.", len(meta))
    return meta


@beartype.beartype
def load_labeled_ids(fpath: pathlib.Path) -> set[str]:
    with fpath.open(encoding="utf-8") as fd:
        ids = {
            ann["individual_id"] for ann in json.load(fd) if ann.get("individual_id")
        }
    logger.info("Excluding %d labeled individual_ids from '%s'.", len(ids), fpath)
    return ids


@beartype.beartype
def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format=log_format)
    assert cfg.crops_dpath.is_dir(), f"Crop dir not found: '{cfg.crops_dpath}'"

    meta = load_metadata(cfg.metadata_csv)
    labeled_ids = (
        load_labeled_ids(cfg.labeled_annotations) if cfg.labeled_annotations else set()
    )
    tray_fpaths = {}
    if cfg.group_images_dpath is not None:
        tray_fpaths = {f.stem: f for f in cfg.group_images_dpath.glob("*.png")}
        logger.info(
            "Indexed %d tray images under '%s'.",
            len(tray_fpaths),
            cfg.group_images_dpath,
        )

    tray_dpaths = sorted(d for d in cfg.crops_dpath.iterdir() if d.is_dir())
    if cfg.groups_fpath is not None:
        groups = {
            ln.strip() for ln in cfg.groups_fpath.read_text().splitlines() if ln.strip()
        }
        found = {d.name for d in tray_dpaths}
        assert groups <= found, f"Trays with no crop dir: {sorted(groups - found)}"
        tray_dpaths = [d for d in tray_dpaths if d.name in groups]
    logger.info("Listing %d trays under '%s'.", len(tray_dpaths), cfg.crops_dpath)

    counts = {"written": 0, "no_tray_img": 0, "no_meta": 0, "labeled": 0, "bad_name": 0}
    cfg.out_fpath.parent.mkdir(parents=True, exist_ok=True)
    with cfg.out_fpath.open("w", newline="", encoding="utf-8") as fd:
        writer = csv.DictWriter(fd, fieldnames=_COLS)
        writer.writeheader()
        for tray_dpath in tray_dpaths:
            stem = tray_dpath.name
            tray_fpath = tray_fpaths.get(stem)
            if cfg.group_images_dpath is not None and tray_fpath is None:
                counts["no_tray_img"] += len(list(tray_dpath.glob(f"{stem}_*.png")))
                continue
            for indiv_fpath in sorted(tray_dpath.glob(f"{stem}_*.png")):
                try:
                    pos = int(indiv_fpath.stem.split("_")[-1])
                except ValueError:
                    logger.warning("Cannot parse position from '%s'.", indiv_fpath.name)
                    counts["bad_name"] += 1
                    continue

                m = meta.get((stem, pos), dict.fromkeys(_META_COLS, ""))
                if not cfg.keep_without_metadata and not all(m.values()):
                    counts["no_meta"] += 1
                    continue
                if m["individual_id"] and m["individual_id"] in labeled_ids:
                    counts["labeled"] += 1
                    continue

                writer.writerow({
                    "beetle_position": pos,
                    "group_img": f"{stem}.png",
                    "rel_group_img_path": str(tray_fpath.relative_to(cfg.root))
                    if tray_fpath
                    else "",
                    "abs_group_img_path": str(tray_fpath.resolve())
                    if tray_fpath
                    else "",
                    "rel_individual_img_path": str(indiv_fpath.relative_to(cfg.root)),
                    "abs_individual_img_path": str(indiv_fpath.resolve()),
                    **m,
                })
                counts["written"] += 1

    logger.info("Wrote '%s': %s", cfg.out_fpath, counts)


if __name__ == "__main__":
    main(tyro.cli(Config))

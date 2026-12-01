"""Enumerate every finalized beetle crop into an unlabeled-annotations CSV.

Walks Output-Finalized/Cropped/cropped/<group>/<group>_<N>.png and writes one row
per beetle in the schema the BioRepo "unlabeled" dataset reads. Taxon metadata is
joined from allIndividuals.csv by (group stem, Order==N) when available; beetles
without metadata are still included (blank species), so coverage is the full set.

No scalebar columns are written: px_per_cm comes from the separate
018-scalebar-recrop table and is joined in the cm-conversion step instead.

OUTPUT columns (only what biorepo.Dataset(split="unlabeled") consumes, plus
taxon_id for the final report):
  beetle_position, group_img, abs_individual_img_path, individual_id,
  taxon_id, scientific_name

USAGE:
------
  uv run python docs/experiments/019-full-measurements/format_finalized_beetles.py
"""

import csv
import dataclasses
import logging
import pathlib

import beartype
import tyro

log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
logger = logging.getLogger("format-finalized-beetles")

_ANN_COLS = [
    "beetle_position",
    "group_img",
    "abs_individual_img_path",
    "individual_id",
    "taxon_id",
    "scientific_name",
]


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    cropped_dpath: pathlib.Path = pathlib.Path(
        "/fs/ess/PAS2136/CarabidImaging/Output-Finalized/Cropped/cropped"
    )
    """Finalized per-group beetle crop directories."""
    metadata_fpath: pathlib.Path = pathlib.Path(
        "/fs/ess/PAS2136/CarabidImaging/allIndividuals.csv"
    )
    """allIndividuals.csv: taxon metadata keyed by (imageID, Order)."""
    out_fpath: pathlib.Path = pathlib.Path(
        "/fs/scratch/PAS2136/cain429/beetle-traits/finalized_beetles.csv"
    )
    """Output unlabeled-annotations CSV."""
    groups_fpath: pathlib.Path | None = None
    """Optional file with one group stem per line. Restricts output to those groups, for re-running inference on re-cropped trays."""


@beartype.beartype
def load_metadata(metadata_fpath: pathlib.Path) -> dict[tuple[str, int], dict]:
    """Return {(group_stem, order): {individual_id, taxon_id, scientific_name}}."""
    meta: dict[tuple[str, int], dict] = {}
    with metadata_fpath.open(encoding="utf-8") as fd:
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
    logger.info("Loaded metadata for %d (group, position) pairs", len(meta))
    return meta


@beartype.beartype
def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format=log_format)
    assert cfg.cropped_dpath.is_dir(), f"Crop dir not found: '{cfg.cropped_dpath}'"

    meta = load_metadata(cfg.metadata_fpath)
    group_dpaths = sorted(d for d in cfg.cropped_dpath.iterdir() if d.is_dir())
    logger.info("Found %d group directories", len(group_dpaths))

    if cfg.groups_fpath is not None:
        assert cfg.groups_fpath.exists(), f"Groups file not found: '{cfg.groups_fpath}'"
        groups = {
            ln.strip() for ln in cfg.groups_fpath.read_text().splitlines() if ln.strip()
        }
        found = {d.name for d in group_dpaths}
        assert groups <= found, f"Groups with no crop dir: {sorted(groups - found)}"
        group_dpaths = [d for d in group_dpaths if d.name in groups]
        logger.info(
            "Restricted to %d groups from '%s'", len(group_dpaths), cfg.groups_fpath
        )

    cfg.out_fpath.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_no_meta = 0
    n_bad_name = 0

    with cfg.out_fpath.open("w", newline="", encoding="utf-8") as fd:
        writer = csv.DictWriter(fd, fieldnames=_ANN_COLS)
        writer.writeheader()

        for group_dpath in group_dpaths:
            group_stem = group_dpath.name
            for indiv_fpath in sorted(group_dpath.glob(f"{group_stem}_*.png")):
                try:
                    pos = int(indiv_fpath.stem.split("_")[-1])
                except ValueError:
                    logger.warning("Cannot parse position from '%s'", indiv_fpath.name)
                    n_bad_name += 1
                    continue

                m = meta.get((group_stem, pos))
                if m is None:
                    n_no_meta += 1
                    m = {"individual_id": "", "taxon_id": "", "scientific_name": ""}

                writer.writerow({
                    "beetle_position": pos,
                    "group_img": f"{group_stem}.png",
                    "abs_individual_img_path": str(indiv_fpath.resolve()),
                    "individual_id": m["individual_id"],
                    "taxon_id": m["taxon_id"],
                    "scientific_name": m["scientific_name"],
                })
                n_written += 1

    logger.info("=" * 60)
    logger.info("DONE")
    logger.info("  Beetles written:       %d", n_written)
    logger.info("  Without taxon metadata: %d", n_no_meta)
    logger.info("  Unparseable filenames:  %d", n_bad_name)
    logger.info("  CSV: '%s'", cfg.out_fpath)


if __name__ == "__main__":
    tyro.cli(main)

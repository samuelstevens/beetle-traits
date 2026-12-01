"""Convert keypoint pixel predictions to centimeters using the 018 px_per_cm table.

Reads the exp019 inference parquet (pred_coords_px = flat
[w0x,w0y,w1x,w1y, l0x,l0y,l1x,l1y] in original-image pixels), computes the beetle
body length in pixels from the length endpoints, and divides by the per-image
px_per_cm from 018-scalebar-recrop. Both are in tray-native pixels (the crops are
native-resolution), so the ratio is centimeters.

Also flags quality issues: length_collapsed (length_px < width_px -> failed
keypoints) and scalebar_suspect (px/cm far above typical -> bad scalebar), then
layers the human review from inspect_lengths.py on top: good/bad calls override
the automatic flags and redrawn scalebars override px_per_cm. Anything flagged but
never reviewed stays excluded. Writes the full table plus a _clean.csv of the
beetles that survive -- this is the single final measurement table.

USAGE:
------
  uv run python docs/experiments/019-full-measurements/convert_to_cm.py
"""

import dataclasses
import json
import logging
import pathlib

import beartype
import polars as pl
import tyro

log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
logger = logging.getLogger("convert-to-cm")

# Only these are needed downstream. Reading just them also sidesteps cls_embedding, whose parquet dtype (Array vs List) differs between inference runs.
_COLS = [
    "beetle_id",
    "scientific_name",
    "group_img_basename",
    "img_fpath",
    "pred_coords_px",
]


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    parquet_fpaths: tuple[pathlib.Path, ...] = (
        pathlib.Path(
            "/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp019/zl0jp66x.parquet"
        ),
        pathlib.Path(
            "/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp019/zl0jp66x_recrop.parquet"
        ),
    )
    """Inference outputs from sweeps/inference*.py, oldest first. A group image present in a later parquet replaces all of its rows from earlier ones, so re-cropped trays only need re-inferring."""
    px_per_cm_fpath: pathlib.Path = pathlib.Path(
        "docs/experiments/018-scalebar-recrop/results/px_per_cm_final.json"
    )
    """Per-image px_per_cm table (model + manual), keyed by group image stem."""
    out_fpath: pathlib.Path = pathlib.Path(
        "docs/experiments/019-full-measurements/results/beetle_lengths_cm.csv"
    )
    """Final per-beetle CSV (all beetles, with quality flags)."""
    out_clean_fpath: pathlib.Path = pathlib.Path(
        "docs/experiments/019-full-measurements/results/beetle_lengths_cm_clean.csv"
    )
    """Filtered CSV: only beetles that pass the quality flags."""
    review_decisions_fpath: pathlib.Path = pathlib.Path(
        "docs/experiments/019-full-measurements/results/review_decisions.json"
    )
    """Human good/bad calls on flagged lengths and scalebars, from inspect_lengths.py."""
    scalebar_corrections_fpath: pathlib.Path = pathlib.Path(
        "docs/experiments/019-full-measurements/results/scalebar_corrections.json"
    )
    """Hand-redrawn px_per_cm, from inspect_lengths.py. Overrides the 018 table."""
    scalebar_suspect_px_per_cm: float = 700.0
    """px/cm above this flags a likely-bad scalebar (median is ~335)."""


@beartype.beartype
def apply_review(out: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Layer the human review on top of the automatic flags, then decide `keep`.

    Redrawn scalebars replace px_per_cm outright (and count as reviewed-good). Good/bad
    calls override the corresponding automatic flag; anything flagged but never reviewed
    stays excluded.
    """
    rev = json.loads(cfg.review_decisions_fpath.read_text())
    corr = json.loads(cfg.scalebar_corrections_fpath.read_text())
    logger.info(
        "Review: %d length, %d scalebar decisions, %d redrawn scalebars",
        len(rev.get("length", {})),
        len(rev.get("scalebar", {})),
        len(corr),
    )

    len_dec = pl.DataFrame(
        {
            "img_fpath": list(rev.get("length", {})),
            "len_decision": list(rev.get("length", {}).values()),
        },
        schema={"img_fpath": pl.String, "len_decision": pl.String},
    )
    sb_dec = pl.DataFrame(
        {
            "scale_key": list(rev.get("scalebar", {})),
            "sb_decision": list(rev.get("scalebar", {}).values()),
        },
        schema={"scale_key": pl.String, "sb_decision": pl.String},
    )
    redrawn = pl.DataFrame(
        {"scale_key": list(corr), "px_per_cm_redrawn": list(corr.values())},
        schema={"scale_key": pl.String, "px_per_cm_redrawn": pl.Float64},
    )

    return (
        out
        .join(len_dec, on="img_fpath", how="left")
        .join(sb_dec, on="scale_key", how="left")
        .join(redrawn, on="scale_key", how="left")
        .with_columns(pl.coalesce("px_per_cm_redrawn", "px_per_cm").alias("px_per_cm"))
        .with_columns(
            (pl.col("length_px") / pl.col("px_per_cm")).alias("length_cm"),
            pl.col("px_per_cm_redrawn").is_not_null().alias("scalebar_redrawn"),
        )
        .with_columns(
            pl
            .when(pl.col("len_decision").is_not_null())
            .then(pl.col("len_decision") == "good")
            .otherwise(~pl.col("length_collapsed"))
            .alias("length_ok"),
            pl
            .when(pl.col("px_per_cm_redrawn").is_not_null())
            .then(True)
            .when(pl.col("sb_decision").is_not_null())
            .then(pl.col("sb_decision") == "good")
            .otherwise(~pl.col("scalebar_suspect"))
            .alias("scalebar_ok"),
        )
        .with_columns(
            (
                pl.col("length_ok")
                & pl.col("scalebar_ok")
                & pl.col("length_cm").is_not_null()
            ).alias("keep")
        )
    )


@beartype.beartype
def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format=log_format)
    assert cfg.parquet_fpaths, "Need at least one parquet."
    for fpath in cfg.parquet_fpaths:
        assert fpath.exists(), f"Parquet not found: '{fpath}'"
    assert cfg.px_per_cm_fpath.exists(), (
        f"px/cm table not found: '{cfg.px_per_cm_fpath}'"
    )

    with cfg.px_per_cm_fpath.open() as fd:
        px_per_cm: dict[str, dict] = json.load(fd)
    scale_df = pl.DataFrame({
        "group_img_basename": list(px_per_cm.keys()),
        "px_per_cm": [v["px_per_cm"] for v in px_per_cm.values()],
        "px_per_cm_source": [v["source"] for v in px_per_cm.values()],
    })
    logger.info("Loaded px/cm for %d group images", scale_df.height)

    # Later parquets win whole groups at a time: a re-cropped tray was re-ordered, so
    # its old per-beetle rows do not correspond to the new crops one-for-one.
    df = pl.read_parquet(cfg.parquet_fpaths[0], columns=_COLS)
    logger.info(
        "Loaded %d beetle predictions from '%s'", df.height, cfg.parquet_fpaths[0]
    )
    for fpath in cfg.parquet_fpaths[1:]:
        newer = pl.read_parquet(fpath, columns=_COLS)
        groups = newer["group_img_basename"].unique().to_list()
        n_before = df.height
        df = pl.concat([df.filter(~pl.col("group_img_basename").is_in(groups)), newer])
        logger.info(
            "Replaced %d rows across %d groups with %d rows from '%s'",
            n_before - (df.height - newer.height),
            len(groups),
            newer.height,
            fpath,
        )

    # pred_coords_px flat layout: width endpoints [0:4], length endpoints [4:8].
    c = pl.col("pred_coords_px")
    length_px = (
        (c.arr.get(4) - c.arr.get(6)) ** 2 + (c.arr.get(5) - c.arr.get(7)) ** 2
    ).sqrt()
    width_px = (
        (c.arr.get(0) - c.arr.get(2)) ** 2 + (c.arr.get(1) - c.arr.get(3)) ** 2
    ).sqrt()

    # Combined "-and-" images split into _Tray1/_Tray2 beetle dirs but share one
    # scalebar, whose px/cm key has the _TrayN suffix stripped. Match on that.
    out = (
        df
        .select(
            "beetle_id",
            "scientific_name",
            "group_img_basename",
            "img_fpath",
            length_px.alias("length_px"),
            width_px.alias("width_px"),
        )
        .with_columns(
            pl
            .col("group_img_basename")
            .str.replace(r"_Tray\d+$", "")
            .alias("scale_key")
        )
        .join(
            scale_df.rename({"group_img_basename": "scale_key"}),
            on="scale_key",
            how="left",
        )
        .with_columns(
            (pl.col("length_px") / pl.col("px_per_cm")).alias("length_cm"),
            (pl.col("length_px") / pl.col("width_px")).alias("lw_ratio"),
        )
        # Quality flags. length_collapsed: keypoints failed (a beetle is longer
        # than wide). scalebar_suspect: px/cm far above typical -> bad scalebar.
        .with_columns(
            (pl.col("length_px") < pl.col("width_px")).alias("length_collapsed"),
            (pl.col("px_per_cm") > cfg.scalebar_suspect_px_per_cm).alias(
                "scalebar_suspect"
            ),
        )
    )
    out = apply_review(out, cfg)

    n_missing = out["px_per_cm"].is_null().sum()
    if n_missing:
        missing_groups = (
            out
            .filter(pl.col("px_per_cm").is_null())["group_img_basename"]
            .unique()
            .to_list()
        )
        logger.warning(
            "%d beetles across %d group images have no px/cm: %s",
            n_missing,
            len(missing_groups),
            missing_groups[:10],
        )

    cfg.out_fpath.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(cfg.out_fpath)
    clean = out.filter(pl.col("keep"))
    clean.drop(
        "len_decision",
        "sb_decision",
        "px_per_cm_redrawn",
        "length_ok",
        "scalebar_ok",
        "keep",
    ).write_csv(cfg.out_clean_fpath)

    valid = clean["length_cm"]
    n_collapsed = int(out["length_collapsed"].sum())
    n_scalebar = int(out["scalebar_suspect"].sum())
    # Flagged but never reviewed -> excluded by default, and the work left to do.
    n_unreviewed = int(
        (
            (out["length_collapsed"] & out["len_decision"].is_null())
            | (
                out["scalebar_suspect"]
                & out["sb_decision"].is_null()
                & ~out["scalebar_redrawn"]
            )
        ).sum()
    )
    logger.info("=" * 60)
    logger.info("DONE")
    logger.info("  Beetles total:        %d", out.height)
    logger.info("  Flagged length_collapsed: %d", n_collapsed)
    logger.info("  Flagged scalebar_suspect: %d", n_scalebar)
    logger.info("  Flagged but unreviewed:   %d", n_unreviewed)
    logger.info("  Missing px/cm:        %d", int(n_missing))
    logger.info("  Kept (clean):         %d", clean.height)
    logger.info(
        "  clean length_cm: median %.3f  mean %.3f  min %.3f  max %.3f",
        valid.median(),
        valid.mean(),
        valid.min(),
        valid.max(),
    )
    logger.info("  Full CSV (flagged):  '%s'", cfg.out_fpath)
    logger.info("  Clean CSV:           '%s'", cfg.out_clean_fpath)


if __name__ == "__main__":
    tyro.cli(main)

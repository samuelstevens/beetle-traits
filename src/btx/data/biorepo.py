import dataclasses
import logging
import pathlib
import typing as tp

import beartype
import numpy as np
import polars as pl

from . import utils

logger = logging.getLogger("biorepo")


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config(utils.Config):
    go: bool = True
    """Whether to include this dataset."""
    root: pathlib.Path = pathlib.Path("data/biorepo")
    """Path to the dataset root"""
    annotations: pathlib.Path = pathlib.Path("data/biorepo-formatted/annotations.json")
    """Path to the annotations.json file made by running format_biorepo.py."""
    unlabeled_annotations: pathlib.Path = pathlib.Path(
        "/fs/scratch/PAS2136/cain429/unlabeled_biorepo_annotations.csv"
    )
    training_annotations: pathlib.Path = pathlib.Path(
        "/fs/scratch/PAS2136/cain429/active_learning_round1/round1/annotations.json"
    )

    split: tp.Literal["train", "val", "test", "all", "unlabeled"] = "val"
    """Which split."""

    @property
    def key(self) -> str:
        return "biorepo"

    @property
    def dataset(self):
        return Dataset


@beartype.beartype
def _grouped_split(cfg: Config) -> pl.DataFrame:
    """
    Group-aware train/val split.

    For each species, try to grab at least two group images and 20 samples per species. All of the individuals in a single group image are either in train OR val.
    """
    df = pl.read_json(cfg.annotations)

    # Create group-level statistics dataframe
    # maintain_order is load-bearing: the loop below accumulates val_group_imgs, so the
    # split depends on taxon iteration order. Without it polars returns groups in a
    # nondeterministic order and the split is redrawn on every process start.
    group_stats = df.group_by(
        ["rel_group_img_path", "taxon_id"], maintain_order=True
    ).agg(pl.len().alias("n_beetles"))

    # Add taxon-level group counts
    taxon_group_counts = group_stats.group_by("taxon_id", maintain_order=True).agg(
        pl.col("rel_group_img_path").n_unique().alias("n_groups")
    )

    # Join to get n_groups for each row
    group_stats = group_stats.join(taxon_group_counts, on="taxon_id")

    # Species with limited group images go ENTIRELY to validation
    val_group_imgs = set()
    val_group_imgs.update(
        group_stats
        .filter(pl.col("n_groups") < 2)
        .get_column("rel_group_img_path")
        .to_list()
    )

    # For species with more than 1 group, put exactly 1 group in val; the rest go to train.
    # If a group is already in val (shared with a single-group species), that counts.
    for (taxon_id,) in (
        taxon_group_counts.filter(pl.col("n_groups") > 1).select("taxon_id").iter_rows()
    ):
        taxon_group_imgs = set(
            group_stats
            .filter(pl.col("taxon_id") == taxon_id)
            .get_column("rel_group_img_path")
            .to_list()
        )
        if taxon_group_imgs & val_group_imgs:
            continue

        for group_img, _ in (
            group_stats
            .filter(pl.col("taxon_id") == taxon_id)
            .select("rel_group_img_path", "n_beetles")
            .sample(fraction=1.0, with_replacement=False, shuffle=True, seed=0)
            .iter_rows()
        ):
            val_group_imgs.add(group_img)
            break

    # Build split table (each beetle inherits its group's split)
    return df.with_columns(
        pl
        .when(pl.col("rel_group_img_path").is_in(val_group_imgs))
        .then(pl.lit("val"))
        .otherwise(pl.lit("train"))
        .alias("split"),
        pl
        .col("rel_group_img_path")
        .str.strip_prefix("Images/")
        .str.strip_suffix(".png")
        .alias("group_img_basename"),
    )


@beartype.beartype
def _just_training_split(cfg: Config) -> pl.DataFrame:
    """
    Formats annotations which go straight to training.

    These come from the active learning rounds, and are appended to the group aware split.
    """
    df = pl.read_json(cfg.training_annotations)
    if df.is_empty():
        return df
    return df.with_columns(
        pl.lit("train").alias("split"),
        pl
        .col("rel_group_img_path")
        .str.split("/")
        .list.last()
        .str.strip_suffix(".png")
        .alias("group_img_basename"),
    )


@beartype.beartype
def _log_split_stats(df: pl.DataFrame) -> None:
    """Log per-taxon train/val split statistics for the combined biorepo dataframe."""
    total = len(df)
    val_df = df.filter(pl.col("split") == "val")
    val_total = len(val_df)
    logger.info(
        f"BioRepo: {total} total, Train: {total - val_total}, Val: {val_total} ({100 * val_total / total:.1f}%)"
    )

    val_stats = val_df.group_by("taxon_id").agg([
        pl.len().alias("val_samples"),
        pl.col("rel_group_img_path").n_unique().alias("val_groups"),
    ])
    taxon_totals = df.group_by("taxon_id").agg([
        pl.len().alias("total_samples"),
        pl.col("rel_group_img_path").n_unique().alias("total_groups"),
    ])
    split_stats = taxon_totals.join(val_stats, on="taxon_id", how="left").fill_null(0)

    # Thresholds for per-species reporting (from issue #8)
    min_groups = 2
    min_beetles = 20

    below_threshold_species = []
    for row in split_stats.sort("taxon_id").iter_rows(named=True):
        taxon_id = row["taxon_id"]
        total_count = row["total_samples"]
        val_count = row["val_samples"]
        total_groups = row["total_groups"]
        val_groups_count = row["val_groups"]

        split_type = "ALL VAL" if val_groups_count == total_groups else "MIXED"
        pct = 100 * val_count / total_count if total_count > 0 else 0

        below_threshold = val_groups_count < min_groups or val_count < min_beetles
        flag = " [BELOW THRESHOLD]" if below_threshold else ""
        if below_threshold:
            below_threshold_species.append(taxon_id)

        logger.info(
            f"  {taxon_id} [{split_type}]: {val_count}/{total_count} samples ({pct:.1f}%), "
            f"{val_groups_count}/{total_groups} groups{flag}"
        )

    if below_threshold_species:
        logger.warning(
            f"{len(below_threshold_species)} species below threshold for per-species reporting "
            f"(min {min_groups} groups, {min_beetles} beetles): {below_threshold_species}. "
            "These species are included in aggregate metrics but may have unreliable per-species results."
        )


@beartype.beartype
class Dataset(utils.Dataset):
    _cfg: Config

    def __init__(self, cfg: Config):
        self._cfg = cfg
        if cfg.split == "unlabeled":
            msg = f"BioRepo unlabeled CSV not found: '{cfg.unlabeled_annotations}'. Make one with btx.scripts.format_unlabeled_biorepo."
            assert cfg.unlabeled_annotations.is_file(), msg
            self.df = pl.read_csv(cfg.unlabeled_annotations)
        else:
            for fpath in (cfg.annotations, cfg.training_annotations):
                msg = f"BioRepo annotations not found: '{fpath}'. See 'Retraining' in the README for where the BioRepo annotations live."
                assert fpath.is_file(), msg
            df = _grouped_split(cfg)
            train_df = _just_training_split(cfg)
            if not train_df.is_empty():
                df = pl.concat([df, train_df])
            _log_split_stats(df)
            self.df = (
                df if cfg.split == "all" else df.filter(pl.col("split") == cfg.split)
            )

        self.logger = logging.getLogger("biorepo-ds")

        # do not include annotations where any measurement has an unexpected number of
        # points, except elytra_width with 4 points (middle 2 will be discarded on load)
        if cfg.split != "unlabeled":

            def _valid_measurements(measurements: list) -> bool:
                for m in measurements:
                    n = len(m["polyline"])
                    if n == 2:
                        continue
                    if m["measurement_type"] == "elytra_width" and n == 4:
                        continue
                    return False
                return True

            self.df = self.df.filter(
                pl.col("measurements").map_elements(
                    _valid_measurements, return_dtype=pl.Boolean
                )
            )

        msg = f"BioRepo dataset is empty for split={cfg.split}."
        assert self.df.height > 0, msg

    @property
    def cfg(self) -> Config:
        return self._cfg

    def __len__(self) -> int:
        return self.df.height

    def __getitem__(self, idx: tp.SupportsIndex) -> utils.Sample:
        """Load image and annotations for given index."""
        row = self.df.row(index=int(idx), named=True)

        if self._cfg.split == "unlabeled":
            fpath = pathlib.Path(row["abs_individual_img_path"])
            assert fpath.is_file(), f"Image not found: {fpath}"
            group_img_basename = (row["group_img"] or "").removesuffix(".png")
            # Use scalebar endpoints if the CSV was enriched by add_scalebar_to_unlabeled.py.
            x0 = row.get("scalebar_x0")
            scalebar_valid = x0 is not None and x0 == x0  # NaN check
            if scalebar_valid:
                scalebar_px = np.array(
                    [
                        [row["scalebar_x0"], row["scalebar_y0"]],
                        [row["scalebar_x1"], row["scalebar_y1"]],
                    ],
                    dtype=np.float64,
                )
            else:
                scalebar_px = np.full((2, 2), np.nan)
            return utils.Sample(
                img_fpath=str(fpath),
                points_px=np.full((2, 2, 2), np.nan),
                scalebar_px=scalebar_px,
                scalebar_valid=np.bool_(scalebar_valid),
                loss_mask=np.zeros(2),
                beetle_id=row["individual_id"] or "",
                beetle_position=row["beetle_position"],
                group_img_basename=group_img_basename,
                scientific_name=row["scientific_name"] or "",
                split="unlabeled",
            )

        fpath = self.cfg.root / row["rel_individual_img_path"]
        assert fpath.is_file(), f"Image not found: {fpath}"

        elytra_width = None
        elytra_length = None
        scalebar = None
        for measurement in row["measurements"]:
            if measurement["measurement_type"] == "elytra_length":
                elytra_length = measurement["polyline"]
            if measurement["measurement_type"] == "elytra_width":
                pts = measurement["polyline"]
                elytra_width = [pts[0], pts[-1]] if len(pts) == 4 else pts
            if measurement["measurement_type"] == "scalebar":
                scalebar = measurement["polyline"]

        if elytra_width is None:
            msg = f"Image {row['rel_group_img_path']} beetle {row['beetle_position']} has no elytra width."
            self.logger.error(msg)
            elytra_width = [0.0, 0.0, 0.0, 0.0]

        if elytra_length is None:
            msg = f"Image {row['rel_group_img_path']} beetle {row['beetle_position']} has no elytra length."
            self.logger.error(msg)
            elytra_length = [0.0, 0.0, 0.0, 0.0]

        scalebar_valid = scalebar is not None
        if not scalebar_valid:
            msg = f"Image {row['rel_group_img_path']} beetle {row['beetle_position']} has no scalebar."
            self.logger.error(msg)
            scalebar = [0.0, 0.0, 1.0, 1.0]

        loss_mask = np.array([1.0, 1.0])  # Train on both width and length
        msg = f"Expected loss_mask shape (2,), got {loss_mask.shape}"
        assert loss_mask.shape == (2,), msg
        return utils.Sample(
            img_fpath=str(fpath),
            points_px=np.array(elytra_width + elytra_length).reshape(2, 2, 2),
            scalebar_px=np.array(scalebar).reshape(2, 2),
            scalebar_valid=np.bool_(scalebar_valid),
            loss_mask=loss_mask,
            beetle_id=row["individual_id"],
            beetle_position=row["beetle_position"],
            group_img_basename=row["group_img_basename"],
            scientific_name=row["scientific_name"],
            split=row["split"],
        )

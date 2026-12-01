# inference.py
"""Run a trained model over labeled datasets and save per-sample results to Parquet.

Produces predictions, errors, heatmap diagnostics, and CLS embeddings for every sample. The output Parquet drives the active learning analysis notebook.

TODO: Let's use our dataframe to plot a couple examples with their ground truth annotations and their predictions. Look at the code in @docs/experiments/004-heatmap/demo.py for examples of plotting images with annotations.
"""

import dataclasses
import logging
import pathlib
import typing as tp

import beartype
import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np
import polars as pl
import tyro
from jaxtyping import Array, Float, jaxtyped

import btx.configs
import btx.data
import btx.data.transforms
import btx.helpers
import btx.metrics
import btx.modeling
import btx.objectives.heatmap

_N_CHANNELS = len(btx.objectives.heatmap.CHANNEL_NAMES)
_HEATMAP_SIZE = 64
_HEATMAP_FLAT = _N_CHANNELS * _HEATMAP_SIZE * _HEATMAP_SIZE  # 16384

_BASE_SCHEMA = {
    # Metadata
    "beetle_id": pl.String,
    "scientific_name": pl.String,
    "group_img_basename": pl.String,
    "img_fpath": pl.String,
    "dataset": pl.String,
    "split": pl.String,
    # Scalar metrics (NaN when ground truth is missing/masked)
    "sample_loss": pl.Float32,
    "width_line_err_cm": pl.Float32,
    "length_line_err_cm": pl.Float32,
    # Ground truth trait lengths in cm (NaN when scalebar/mask invalid)
    "gt_width_cm": pl.Float32,
    "gt_length_cm": pl.Float32,
    # Predicted trait lengths in cm (NaN when scalebar invalid)
    "pred_width_cm": pl.Float32,
    "pred_length_cm": pl.Float32,
    # Heatmap diagnostics
    "mean_entropy": pl.Float32,
    # Coordinates: flat [w0_x, w0_y, w1_x, w1_y, l0_x, l0_y, l1_x, l1_y]
    "pred_coords_px": pl.Array(pl.Float32, 8),
    "gt_coords_px": pl.Array(pl.Float32, 8),
}

_HEATMAP_SCHEMA = {
    # Softmax probabilities (4, 64, 64) flattened — only present when save_heatmaps=True
    "heatmap_probs": pl.Array(pl.Float32, _HEATMAP_FLAT),
    # Shannon entropy per endpoint channel [width_p0, width_p1, length_p0, length_p1]
    "channel_entropy": pl.Array(pl.Float32, _N_CHANNELS),
}


def make_schema(save_heatmaps: bool, embed_dim: int) -> pl.Schema:
    fields = dict(_BASE_SCHEMA)
    # Fixed-size Array, not List: polars encodes List as Arrow LargeList, which most parquet viewers (including VSCode's) cannot read.
    fields["cls_embedding"] = pl.Array(pl.Float32, embed_dim)
    if save_heatmaps:
        fields.update(_HEATMAP_SCHEMA)
    return pl.Schema(fields)


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    ckpt_fpath: pathlib.Path = pathlib.Path("model.eqx")
    """Path to saved model checkpoint (.eqx file). Contains both model config and weights."""
    hawaii: btx.data.HawaiiConfig = btx.data.HawaiiConfig()
    """Hawaii dataset config. Set --hawaii.go=False to skip."""
    beetlepalooza: btx.data.BeetlePaloozaConfig = btx.data.BeetlePaloozaConfig()
    """BeetlePalooza dataset config. Set --beetlepalooza.go=False to skip."""
    biorepo: btx.data.BioRepoConfig = btx.data.BioRepoConfig()
    """BioRepo dataset config. Set --biorepo.go=False to skip."""
    batch_size: int = 256
    """Inference batch size."""
    n_workers: int = 4
    """Number of dataloader workers."""
    out_fpath: pathlib.Path = pathlib.Path("inference_results.parquet")
    """Output Parquet file path."""
    save_heatmaps: bool = False
    """Also save per-channel softmax probability maps (4x64x64) and per-channel entropy. Adds ~16K float32 values per sample."""
    slurm_acct: str = ""
    """Slurm account. Empty means run locally."""
    slurm_partition: str = ""
    """Slurm partition."""
    n_hours: float = 1.0
    """Slurm job length in hours."""
    log_to: pathlib.Path = pathlib.Path("./logs")
    """Where to write Slurm logs."""


log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=log_format)
logger = logging.getLogger("inference")


@jaxtyped(typechecker=beartype.beartype)
class InferAux(eqx.Module):
    """Per-sample outputs from one inference batch."""

    pred_coords_px: Float[Array, "batch 2 2 2"]
    """Predicted endpoints in original-image coordinates."""
    gt_coords_px: Float[Array, "batch 2 2 2"]
    """Ground truth endpoints in original-image coordinates."""
    cls_embedding: Float[Array, "batch embed_dim"]
    """CLS token from frozen ViT backbone."""
    mean_entropy: Float[Array, " batch"]
    """Mean heatmap entropy across 4 channels."""
    heatmap_probs: Float[Array, "batch channels height width"]
    """Softmax probabilities per endpoint channel. Always computed; only serialized when save_heatmaps=True."""
    channel_entropy: Float[Array, "batch channels"]
    """Shannon entropy per endpoint channel. Always computed; only serialized when save_heatmaps=True."""
    # Error/GT metrics (NaN when ground truth is masked/missing).
    sample_loss: Float[Array, " batch"]
    width_line_err_cm: Float[Array, " batch"]
    length_line_err_cm: Float[Array, " batch"]
    gt_width_cm: Float[Array, " batch"]
    gt_length_cm: Float[Array, " batch"]
    pred_width_cm: Float[Array, " batch"]
    pred_length_cm: Float[Array, " batch"]


@eqx.filter_jit()
@jaxtyped(typechecker=beartype.beartype)
def forward_batch(
    model: eqx.Module,
    batch: dict[str, Array],
    *,
    heatmap_cfg: btx.objectives.heatmap.Config,
) -> InferAux:
    """Single-pass inference: forward, decode, diagnostics, and optional error metrics.

    Hardcoded for the heatmap objective. If we add new objectives, this function needs a new branch or a parallel implementation. The caller (infer()) asserts the objective type at runtime.

    All outputs are in original-image coordinates. Error metrics are NaN when ground truth is masked or scalebar is invalid.
    """
    # 1) Forward pass: logits + CLS embeddings.
    extract = tp.cast(tp.Callable, model.extract_features)
    logits_bchw, cls_bd = jax.vmap(extract)(batch["img"])

    # 2) Decode heatmap logits to image-space coordinates.
    preds_aug = jax.vmap(
        lambda logits_chw: btx.objectives.heatmap.heatmaps_to_coords(
            logits_chw, cfg=heatmap_cfg
        )
    )(logits_bchw)
    preds_orig = btx.metrics.apply_affine(batch["t_orig_from_aug"], preds_aug)

    # 3) Softmax probabilities and per-channel entropy.
    b, c, h, w = logits_bchw.shape
    logits_centered = logits_bchw - jnp.max(logits_bchw, axis=(2, 3), keepdims=True)
    probs_flat = jnn.softmax(jnp.reshape(logits_centered, (b, c, h * w)), axis=2)
    probs_bchw = jnp.reshape(probs_flat, (b, c, h, w))
    entropy_bc = -jnp.sum(
        probs_flat * jnp.log(jnp.maximum(probs_flat, heatmap_cfg.eps)), axis=2
    )
    mean_entropy = jnp.mean(entropy_bc, axis=1)

    # 4) Error metrics (only meaningful when ground truth + scalebar are valid).
    mask_line = batch["loss_mask"]
    tgts_orig = btx.metrics.choose_endpoint_matching(preds_orig, batch["points_px"])

    scalebar_valid, px_per_cm = btx.metrics.get_scalebar_mask(
        batch["scalebar_px"], batch["scalebar_valid"]
    )
    metric_mask_line = mask_line * scalebar_valid[:, None]

    # Line lengths in cm and errors.
    pred_line_len = jnp.linalg.norm(preds_orig[:, :, 0] - preds_orig[:, :, 1], axis=-1)
    tgt_line_len = jnp.linalg.norm(tgts_orig[:, :, 0] - tgts_orig[:, :, 1], axis=-1)
    tgt_line_cm = jnp.where(
        metric_mask_line > 0, tgt_line_len / px_per_cm[:, None], jnp.nan
    )
    line_err_cm = jnp.abs(pred_line_len - tgt_line_len) / px_per_cm[:, None]
    line_err_cm = jnp.where(metric_mask_line > 0, line_err_cm, jnp.nan)
    pred_line_cm = jnp.where(
        scalebar_valid[:, None], pred_line_len / px_per_cm[:, None], jnp.nan
    )

    # Per-sample heatmap CE loss (reuse objective code for consistency with training).
    heatmap_tgt = jax.vmap(
        lambda tgt: btx.objectives.heatmap.make_targets(tgt, cfg=heatmap_cfg)
    )(batch["tgt"])
    sample_loss_raw = jax.vmap(
        lambda pred, tgt, mask: btx.objectives.heatmap.heatmap_ce_loss(
            pred, tgt, mask, cfg=heatmap_cfg
        )
    )(logits_bchw, heatmap_tgt, mask_line)
    active = jnp.sum(mask_line, axis=1)
    sample_loss = jnp.where(active > 0, sample_loss_raw, jnp.nan)

    return InferAux(
        pred_coords_px=preds_orig,
        gt_coords_px=batch["points_px"],
        cls_embedding=cls_bd,
        mean_entropy=mean_entropy,
        heatmap_probs=probs_bchw,
        channel_entropy=entropy_bc,
        sample_loss=sample_loss,
        width_line_err_cm=line_err_cm[:, 0],
        length_line_err_cm=line_err_cm[:, 1],
        gt_width_cm=tgt_line_cm[:, 0],
        gt_length_cm=tgt_line_cm[:, 1],
        pred_width_cm=pred_line_cm[:, 0],
        pred_length_cm=pred_line_cm[:, 1],
    )


@beartype.beartype
def batch_to_rows(
    aux: InferAux, metadata: dict, dataset_key: str, *, save_heatmaps: bool
) -> list[dict]:
    """Convert one batch of InferAux + metadata into a list of row dicts for the output DataFrame."""
    n = aux.pred_coords_px.shape[0]
    rows = []
    for i in range(n):
        row: dict = {
            "beetle_id": metadata["beetle_id"][i],
            "scientific_name": metadata["scientific_name"][i],
            "group_img_basename": metadata["group_img_basename"][i],
            "img_fpath": metadata["img_fpath"][i],
            "dataset": dataset_key,
            "split": metadata["split"][i],
            "sample_loss": float(aux.sample_loss[i]),
            "width_line_err_cm": float(aux.width_line_err_cm[i]),
            "length_line_err_cm": float(aux.length_line_err_cm[i]),
            "gt_width_cm": float(aux.gt_width_cm[i]),
            "gt_length_cm": float(aux.gt_length_cm[i]),
            "pred_width_cm": float(aux.pred_width_cm[i]),
            "pred_length_cm": float(aux.pred_length_cm[i]),
            "mean_entropy": float(aux.mean_entropy[i]),
            "pred_coords_px": np.asarray(aux.pred_coords_px[i]).reshape(8).tolist(),
            "gt_coords_px": np.asarray(aux.gt_coords_px[i]).reshape(8).tolist(),
            "cls_embedding": np.asarray(aux.cls_embedding[i]).tolist(),
        }
        if save_heatmaps:
            row["heatmap_probs"] = (
                np.asarray(aux.heatmap_probs[i]).reshape(_HEATMAP_FLAT).tolist()
            )
            row["channel_entropy"] = np.asarray(aux.channel_entropy[i]).tolist()
        rows.append(row)
    return rows


@beartype.beartype
def infer(cfg: Config):
    """Run inference on a single config. Called directly or via submitit."""
    model, _model_cfg, objective_cfg = btx.modeling.load_ckpt(cfg.ckpt_fpath)
    msg = f"Inference currently only supports heatmap objectives, got {type(objective_cfg)}"
    assert isinstance(objective_cfg, btx.objectives.heatmap.Config), msg
    heatmap_cfg = objective_cfg

    if cfg.save_heatmaps:
        assert heatmap_cfg.heatmap_size == _HEATMAP_SIZE, (
            f"Schema assumes heatmap_size={_HEATMAP_SIZE}, got {heatmap_cfg.heatmap_size}"
        )

    ds_cfgs: list[btx.data.Config] = [cfg.hawaii, cfg.beetlepalooza, cfg.biorepo]
    # go=False disables stochastic augmentation (crop, flip, rotation, color jitter). The eval path in make_transforms() also triggers on is_train=False, so either flag alone is sufficient, but we set both for clarity. Only `size` and `normalize` matter at eval time.
    aug_cfg = btx.data.transforms.AugmentConfig(go=False, size=256, normalize=True)
    rows: list[dict] = []
    for ds_cfg in ds_cfgs:
        if not ds_cfg.go:
            continue
        ds = ds_cfg.dataset(ds_cfg)
        dl = btx.data.make_dataloader(
            [ds],
            [aug_cfg],
            seed=0,
            batch_size=cfg.batch_size,
            n_workers=cfg.n_workers,
            shuffle=False,
            finite=True,
            is_train=False,
        )
        logger.info("Running inference on %s (%d samples).", ds_cfg.key, len(ds))
        for batch in dl:
            batch, metadata = btx.helpers.to_device(batch)
            aux = forward_batch(model, batch, heatmap_cfg=heatmap_cfg)
            rows.extend(
                batch_to_rows(
                    aux, metadata, ds_cfg.key, save_heatmaps=cfg.save_heatmaps
                )
            )

    assert rows, "No rows produced; every dataset config had go=False."
    embed_dim = len(rows[0]["cls_embedding"])
    assert all(len(row["cls_embedding"]) == embed_dim for row in rows), (
        f"Ragged cls_embedding; expected every row to have {embed_dim} dims."
    )

    schema = make_schema(cfg.save_heatmaps, embed_dim)
    df = pl.DataFrame(rows, schema=schema)
    assert len(df.columns) == len(schema), (
        f"Column count mismatch: {len(df.columns)} != {len(schema)}"
    )
    cfg.out_fpath.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cfg.out_fpath)
    logger.info("Wrote %d rows to '%s'.", len(df), cfg.out_fpath)


@beartype.beartype
def main(
    cfg: tp.Annotated[Config, tyro.conf.arg(name="")],
    sweep: pathlib.Path | None = None,
):
    if sweep is None:
        cfgs = [cfg]
    else:
        sweep_dcts = btx.configs.load_sweep(sweep)
        if not sweep_dcts:
            logger.error("No valid sweeps found in '%s'.", sweep)
            return

        cfgs, errs = btx.configs.load_cfgs(cfg, default=Config(), sweep_dcts=sweep_dcts)
        if errs:
            for err in errs:
                logger.warning("Error in config: %s", err)
            return

    base = cfgs[0]
    for c in cfgs[1:]:
        msg = "Sweep configs must share slurm_acct, slurm_partition, n_hours, n_workers, and log_to."
        assert c.slurm_acct == base.slurm_acct, msg
        assert c.slurm_partition == base.slurm_partition, msg
        assert c.n_hours == base.n_hours, msg
        assert c.n_workers == base.n_workers, msg
        assert c.log_to == base.log_to, msg

    if base.slurm_acct:
        import submitit

        executor = submitit.SlurmExecutor(folder=base.log_to)
        executor.update_parameters(
            job_name="beetle-infer",
            time=int(base.n_hours * 60),
            partition=base.slurm_partition,
            gpus_per_node=1,
            ntasks_per_node=1,
            cpus_per_task=base.n_workers + 4,
            stderr_to_stdout=True,
            account=base.slurm_acct,
        )
    else:
        import submitit

        executor = submitit.DebugExecutor(folder=base.log_to)

    with executor.batch():
        jobs = [executor.submit(infer, c) for c in cfgs]

    for job in jobs:
        logger.info("Running job %s.", job.job_id)

    for job in jobs:
        job.result()


if __name__ == "__main__":
    tyro.cli(main)

# measure.py
"""Measure every image in a folder with a trained checkpoint and write a CSV.

Two kinds of input, matching the two released checkpoints:

- `--kind elytra`: crops of single beetles. Writes elytra length and width in pixels, the endpoints of both lines, and the mean heatmap entropy (higher = less certain).
- `--kind scalebar`: crops around a tray's 1 cm scale bar. Writes `px_per_cm` (the bar's length in pixels) and its endpoints.

Coordinates are in the original image's pixels. To get centimeters, divide a beetle's `length_px`/`width_px` by the `px_per_cm` of the tray it came from; how crops map to trays depends on your data, so that join is left to you.

USAGE:
------
  uv run measure.py --imgs-dpath crops/ --out-fpath lengths.csv                          # downloads the released elytra model
  uv run measure.py --kind scalebar --imgs-dpath scalebars/ --out-fpath px_per_cm.csv    # downloads the released scale-bar model
  uv run measure.py --ckpt-fpath my-model.eqx --imgs-dpath crops/ --out-fpath lengths.csv  # any local checkpoint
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
from huggingface_hub import hf_hub_download
from jaxtyping import Array, Float, jaxtyped
from PIL import Image

import btx.helpers
import btx.modeling
import btx.objectives.heatmap

logger = logging.getLogger("measure")

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_IMG_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
_RELEASED_FNAMES = {"elytra": "elytra-keypoints.eqx", "scalebar": "scalebar.eqx"}


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    imgs_dpath: pathlib.Path
    """Folder of images; searched recursively for png/jpg/tif files."""
    out_fpath: pathlib.Path = pathlib.Path("measurements.csv")
    """Output CSV."""
    kind: tp.Literal["elytra", "scalebar"] = "elytra"
    """`elytra` for single-beetle crops, `scalebar` for scale-bar crops."""
    ckpt_fpath: pathlib.Path | None = None
    """Local checkpoint (.eqx). If omitted, the released checkpoint for `--kind` is downloaded from `--hf-repo`."""
    hf_repo: str = "imageomics/beetle-elytra-length-predictor"
    """Hugging Face model repo holding the released checkpoints. TODO: placeholder until the repo exists."""
    hf_revision: str = "main"
    """Branch, tag or commit of `--hf-repo` to download from."""
    batch_size: int = 64
    """Images per forward pass."""


@beartype.beartype
def get_released_ckpt(cfg: Config) -> pathlib.Path:
    """Download (or reuse the cached copy of) the released checkpoint for `cfg.kind`."""
    fname = _RELEASED_FNAMES[cfg.kind]
    logger.info("Fetching '%s' from %s@%s.", fname, cfg.hf_repo, cfg.hf_revision)
    return pathlib.Path(hf_hub_download(cfg.hf_repo, fname, revision=cfg.hf_revision))


@jaxtyped(typechecker=beartype.beartype)
def load_img(
    fpath: pathlib.Path, *, size: int
) -> tuple[Float[np.ndarray, "size size 3"], int, int]:
    """Load an image as training saw it at eval time: RGB, bilinear resize to size x size (aspect ratio not kept), ImageNet-normalized. Returns (img, orig_w, orig_h)."""
    with Image.open(fpath) as im:
        rgb = im.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(
        rgb.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32
    )
    return (arr / 255.0 - _MEAN) / _STD, w, h


@eqx.filter_jit()
@jaxtyped(typechecker=beartype.beartype)
def predict(
    model: eqx.Module,
    imgs_bhwc: Float[Array, "batch size size 3"],
    *,
    obj_cfg: btx.objectives.heatmap.Config,
) -> tuple[Float[Array, "batch 2 2 2"], Float[Array, "batch 4"]]:
    """Endpoints in resized-image pixels ([line, endpoint, (x, y)]) and per-channel heatmap entropy."""
    logits_bchw = jax.vmap(tp.cast(tp.Callable, model))(imgs_bhwc)
    coords = jax.vmap(
        lambda chw: btx.objectives.heatmap.heatmaps_to_coords(chw, cfg=obj_cfg)
    )(logits_bchw)
    b, c, h, w = logits_bchw.shape
    probs = jnn.softmax(jnp.reshape(logits_bchw, (b, c, h * w)), axis=2)
    entropy = -jnp.sum(probs * jnp.log(jnp.maximum(probs, obj_cfg.eps)), axis=2)
    return coords, entropy


@beartype.beartype
def get_row(
    fpath: pathlib.Path, pts_222: np.ndarray, entropy_4: np.ndarray, *, kind: str
) -> dict[str, object]:
    """One CSV row. `pts_222` is [line, endpoint, (x, y)] in original-image pixels; line 0 is width (or the scale bar), line 1 is length."""
    (w0, w1), (l0, l1) = pts_222
    if kind == "scalebar":
        # Only the first channel pair is trained for scale bars; the length channels are unused.
        return {
            "img_fpath": str(fpath),
            "px_per_cm": float(np.linalg.norm(w1 - w0)),
            "x0": float(w0[0]),
            "y0": float(w0[1]),
            "x1": float(w1[0]),
            "y1": float(w1[1]),
            "entropy": float(entropy_4[:2].mean()),
        }
    return {
        "img_fpath": str(fpath),
        "length_px": float(np.linalg.norm(l1 - l0)),
        "width_px": float(np.linalg.norm(w1 - w0)),
        "length_x0": float(l0[0]),
        "length_y0": float(l0[1]),
        "length_x1": float(l1[0]),
        "length_y1": float(l1[1]),
        "width_x0": float(w0[0]),
        "width_y0": float(w0[1]),
        "width_x1": float(w1[0]),
        "width_y1": float(w1[1]),
        "mean_entropy": float(entropy_4.mean()),
    }


@beartype.beartype
def main(cfg: Config) -> None:
    msg = f"Not a directory: '{cfg.imgs_dpath}'"
    assert cfg.imgs_dpath.is_dir(), msg
    fpaths = sorted(
        p for p in cfg.imgs_dpath.rglob("*") if p.suffix.lower() in _IMG_SUFFIXES
    )
    assert fpaths, f"No images found under '{cfg.imgs_dpath}'."

    ckpt_fpath = cfg.ckpt_fpath or get_released_ckpt(cfg)
    model, _, obj_cfg = btx.modeling.load_ckpt(ckpt_fpath)
    msg = f"Expected a heatmap checkpoint, got objective {type(obj_cfg)}"
    assert isinstance(obj_cfg, btx.objectives.heatmap.Config), msg
    size = obj_cfg.image_size
    logger.info(
        "Measuring %d images at %dx%d with '%s' (kind=%s).",
        len(fpaths),
        size,
        size,
        ckpt_fpath,
        cfg.kind,
    )

    rows = []
    batches = btx.helpers.batched_idx(len(fpaths), cfg.batch_size)
    for start, end in btx.helpers.progress(batches, every=10, desc="measure"):
        loaded = [load_img(p, size=size) for p in fpaths[start:end]]
        imgs = jnp.asarray(np.stack([img for img, _, _ in loaded]))
        coords, entropy = predict(model, imgs, obj_cfg=obj_cfg)
        coords, entropy = np.asarray(coords), np.asarray(entropy)
        for i, (fpath, (_, w, h)) in enumerate(zip(fpaths[start:end], loaded)):
            # Undo the resize: coordinates scale independently in x and y.
            pts = coords[i] * np.array([w / size, h / size], dtype=np.float32)
            rows.append(get_row(fpath, pts, entropy[i], kind=cfg.kind))

    df = pl.DataFrame(rows)
    assert df.height == len(fpaths), f"{df.height} rows != {len(fpaths)} images"
    cfg.out_fpath.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(cfg.out_fpath)
    logger.info("Wrote %d rows to '%s'.", df.height, cfg.out_fpath)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )
    main(tyro.cli(Config))

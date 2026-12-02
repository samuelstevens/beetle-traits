"""Scale-bar model accuracy on its validation clips, as bar-length error.

Training logged endpoint error (how far each predicted end is from the annotated end). What converts pixels to centimeters is the bar's length, so this reports the relative length error, |pred_len - gt_len| / gt_len * 100, plus endpoint error as a percent of the bar length for comparison.

Uses the same validation clips as training (the last 20% of clips by path; 15 clips) and the same preprocessing as measure.py.

Run with:
    uv run python docs/experiments/013-scalebar-training/eval_length_error.py
    uv run python docs/experiments/013-scalebar-training/eval_length_error.py --ckpt-fpath checkpoints/exp013/u39iaei2/model.eqx
"""

import dataclasses
import logging
import os
import pathlib
import sys

import beartype
import jax.numpy as jnp
import numpy as np
import tyro

sys.path.insert(0, os.getcwd())  # repo root, so `import measure` resolves

import btx.data.scalebar_clip
import btx.modeling
import btx.paths
import measure

logger = logging.getLogger("eval-scalebar")


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    ckpt_fpath: pathlib.Path = pathlib.Path("checkpoints/release/scalebar.eqx")
    """Scale-bar checkpoint (the released file, or the original exp013 run)."""


@beartype.beartype
def main(cfg: Config) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )
    clips_fpath = btx.paths.get_data_paths().scalebar_clips_fpath
    ds = btx.data.scalebar_clip.Dataset(
        btx.data.scalebar_clip.Config(clips_json=clips_fpath, split="val", cache=False)
    )
    model, _, obj_cfg = btx.modeling.load_ckpt(cfg.ckpt_fpath)
    size = obj_cfg.image_size

    len_errs, pt_errs = [], []
    for i in range(len(ds)):
        sample = ds[i]
        gt = np.asarray(sample["points_px"][0])  # [[x0, y0], [x1, y1]] in clip pixels
        img, w, h = measure.load_img(pathlib.Path(sample["img_fpath"]), size=size)
        coords, _ = measure.predict(model, jnp.asarray(img[None]), obj_cfg=obj_cfg)
        pred = np.asarray(coords[0, 0]) * np.array([w / size, h / size])
        gt_len = float(np.linalg.norm(gt[1] - gt[0]))
        pred_len = float(np.linalg.norm(pred[1] - pred[0]))
        len_errs.append(abs(pred_len - gt_len) / gt_len * 100)
        # Endpoints have no fixed order, so match them the way training does: the pairing with less total distance.
        d_same = np.linalg.norm(pred - gt, axis=1).mean()
        d_swap = np.linalg.norm(pred[::-1] - gt, axis=1).mean()
        pt_errs.append(min(d_same, d_swap) / gt_len * 100)
        logger.info(
            "%s: gt %.1f px, pred %.1f px, length error %.3f%%",
            pathlib.Path(sample["img_fpath"]).name,
            gt_len,
            pred_len,
            len_errs[-1],
        )

    for name, errs in (
        ("bar length error", len_errs),
        ("endpoint error (% of bar length)", pt_errs),
    ):
        e = np.asarray(errs)
        print(
            f"{name}: n={e.size} mean={e.mean():.3f}% median={np.median(e):.3f}% max={e.max():.3f}%"
        )


if __name__ == "__main__":
    main(tyro.cli(Config))

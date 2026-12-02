"""Re-save a heatmap checkpoint with its ViT architecture in the header.

Older checkpoints only record `model_cfg.dinov3_ckpt`, so `btx.modeling.load_ckpt` must read that DINOv3 file (an OSC path) to build the ViT before overwriting its weights. This script loads such a checkpoint once (where the DINOv3 file is reachable) and re-saves it with a `vit_cfg` header entry, so the output loads anywhere. Weights are unchanged; the script asserts every leaf round-trips exactly.

USAGE:
------
  uv run python -m btx.scripts.add_vit_cfg --in-fpath checkpoints/exp014/zl0jp66x/model.eqx --out-fpath release/elytra-keypoints.eqx
"""

import dataclasses
import json
import logging
import pathlib

import beartype
import equinox as eqx
import jax
import numpy as np
import tyro

import btx.modeling

logger = logging.getLogger("add-vit-cfg")


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    in_fpath: pathlib.Path
    """Existing checkpoint (needs its DINOv3 file reachable)."""
    out_fpath: pathlib.Path
    """Where to write the self-contained checkpoint."""


@beartype.beartype
def main(cfg: Config) -> None:
    msg = f"Refusing to overwrite the input checkpoint '{cfg.in_fpath}'."
    assert cfg.in_fpath.resolve() != cfg.out_fpath.resolve(), msg

    model, model_cfg, obj_cfg = btx.modeling.load_ckpt(cfg.in_fpath)
    btx.modeling.save_ckpt(model, model_cfg, obj_cfg, cfg.out_fpath)

    with open(cfg.out_fpath, "rb") as fd:
        header = json.loads(fd.readline())
    assert "vit_cfg" in header, f"No vit_cfg written to '{cfg.out_fpath}'."

    reloaded, _, _ = btx.modeling.load_ckpt(cfg.out_fpath)
    old = jax.tree.leaves(eqx.filter(model, eqx.is_array))
    new = jax.tree.leaves(eqx.filter(reloaded, eqx.is_array))
    assert len(old) == len(new), f"{len(old)} leaves != {len(new)} leaves"
    for a, b in zip(old, new):
        assert np.array_equal(np.asarray(a), np.asarray(b)), (
            "Weights changed on round trip."
        )
    logger.info(
        "Wrote '%s' (%d arrays round-tripped exactly).", cfg.out_fpath, len(new)
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
    )
    main(tyro.cli(Config))

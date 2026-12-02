"""Train the scale-bar model with the released recipe (same settings as experiment 013, run u39iaei2).

Inputs come from `btx.paths.get_data_paths()`: set BTX_DATA_ROOT (layout in src/btx/paths.py), or leave it unset on OSC. Checkpoints go to checkpoints/scalebar/<wandb run id>/model.eqx.

Run with:
    uv run python train_scalebar.py --sweep configs/train_scalebar.py
    uv run python train_scalebar.py --sweep configs/train_scalebar.py --slurm-acct <ACCOUNT> --slurm-partition <PARTITION>

About 25 minutes on one NVIDIA A100 (40 GB).
"""

import btx.modeling.heatmap
import btx.objectives
import btx.paths


def make_cfgs() -> list[dict]:
    paths = btx.paths.get_data_paths()
    return [
        {
            "ckpt_dpath": "checkpoints/scalebar",
            "seed": 17,
            "batch_size": 32,
            "learning_rate": 1e-3,
            "schedule": "wsd",
            "n_steps": 5_000,
            "warmup_steps": 1_000,
            "decay_steps": 1_000,
            "n_hours": 1.0,
            "n_workers": 4,
            "tags": ["release-scalebar"],
            "scalebar": {"clips_json": paths.scalebar_clips_fpath},
            # crop=False: the bar fills the clip, so random crops could cut it out of frame.
            "aug": {"size": 512, "go": True, "crop": False},
            "model": btx.modeling.heatmap.Heatmap(
                dinov3_ckpt=paths.dinov3_dpath / "dinov3_vits16.eqx", heatmap_size=128
            ),
            "objective": btx.objectives.Heatmap(image_size=512, heatmap_size=128),
        }
    ]

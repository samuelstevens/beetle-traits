"""Train the elytra model with the released recipe (same settings as experiment 014, run zl0jp66x).

Inputs come from `btx.paths.get_data_paths()`: set BTX_DATA_ROOT (layout in src/btx/paths.py), or leave it unset on OSC. Checkpoints go to checkpoints/elytra/<wandb run id>/model.eqx.

Run with:
    uv run launch.py train --sweep configs/train_elytra.py
    uv run launch.py train --sweep configs/train_elytra.py --slurm-acct <ACCOUNT> --slurm-partition <PARTITION>

About 8.5 hours on one NVIDIA A100 (40 GB).
"""

import btx.modeling.heatmap
import btx.objectives
import btx.paths


def make_cfgs() -> list[dict]:
    paths = btx.paths.get_data_paths()
    aug = {"go": True, "normalize": True, "crop": False}
    return [
        {
            "ckpt_dpath": "checkpoints/elytra",
            "seed": 17,
            "learning_rate": 1e-2,
            "schedule": "wsd",
            "n_steps": 60_000,
            "warmup_steps": 3_000,
            "decay_steps": 6_000,
            "n_hours": 9.0,
            "tags": ["release-elytra"],
            "objective": btx.objectives.Heatmap(heatmap_size=64, sigma=1.0),
            "model": btx.modeling.heatmap.Heatmap(
                dinov3_ckpt=paths.dinov3_dpath / "dinov3_vitb16.eqx"
            ),
            "hawaii": {
                "hf_root": paths.hawaii_dpath,
                "annotations": "data/hawaii-formatted/annotations.json",
                "include_polylines": False,
            },
            "beetlepalooza": {
                "hf_root": paths.beetlepalooza_dpath,
                "annotations": "data/beetlepalooza-formatted/annotations.json",
                "include_polylines": False,
            },
            "biorepo": {
                "root": paths.biorepo_dpath,
                "annotations": paths.biorepo_anns_fpath,
                "training_annotations": paths.biorepo_al_anns_fpath,
                "split": "train",
            },
            "aug_hawaii": aug,
            "aug_beetlepalooza": aug,
            "aug_biorepo": aug,
        }
    ]

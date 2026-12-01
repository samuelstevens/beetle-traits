"""Resubmit the bp-000 arm alone, with more wall clock.

The original launch gave every arm a 4-hour limit. bp-000 runs at ~0.70 s/step, so 20,000 steps plus validation needs ~4.2 h. It was killed at the wall before `train()` reached the checkpoint save that happens after the training loop, so that run produced no `model.eqx` at all.

Config is identical to the `bp-000` arm in train.py. Submit with headroom:

    uv run launch.py train \
        --sweep docs/experiments/020-beetlepalooza-ablation/sweeps/train_bp000.py \
        --slurm-acct PAS2136 --slurm-partition nextgen --n-hours 6
"""

import pathlib

import btx.modeling.heatmap
import btx.objectives

ESS = pathlib.Path("/fs/ess/PAS2136/cain429/beetles")

HAWAII_HF_ROOT = pathlib.Path("/fs/ess/PAS2136/samuelstevens/datasets/hawaii-beetles")
HAWAII_ANN_FPATH = pathlib.Path("data/hawaii-formatted/annotations.json")
BEETLEPALOOZA_HF_ROOT = pathlib.Path(
    "/fs/ess/PAS2136/samuelstevens/datasets/beetlepalooza-beetles"
)
BEETLEPALOOZA_ANN_FPATH = pathlib.Path("data/beetlepalooza-formatted/annotations.json")
BIOREPO_HF_ROOT = ESS / "Subset-Exp"
BIOREPO_ANN_FPATH = ESS / "biorepo-formatted/annotations.json"
BIOREPO_ROUND2_ANN_FPATH = ESS / "active_learning_round2/round2/annotations.json"

DINO_CKPT_FPATH = pathlib.Path(
    "/fs/ess/PAS2136/samuelstevens/models/dinov3-jax/dinov3_vits16.eqx"
)


def make_cfgs() -> list[dict]:
    return [
        {
            "ckpt_dpath": "checkpoints/exp020",
            "seed": 17,
            "learning_rate": 1e-2,
            "schedule": "wsd",
            "n_steps": 20_000,
            "warmup_steps": 1_000,
            "decay_steps": 2_000,
            "n_hours": 6.0,
            "tags": ["exp-020-beetlepalooza-ablation", "bp-000"],
            "objective": btx.objectives.Heatmap(heatmap_size=64, sigma=1.0),
            "model": btx.modeling.heatmap.Heatmap(dinov3_ckpt=DINO_CKPT_FPATH),
            "hawaii": {
                "hf_root": HAWAII_HF_ROOT,
                "annotations": HAWAII_ANN_FPATH,
                "include_polylines": False,
            },
            "beetlepalooza": {
                "hf_root": BEETLEPALOOZA_HF_ROOT,
                "annotations": BEETLEPALOOZA_ANN_FPATH,
                "include_polylines": False,
                "go": False,
            },
            "biorepo": {
                "root": BIOREPO_HF_ROOT,
                "annotations": BIOREPO_ANN_FPATH,
                "split": "train",
                "training_annotations": BIOREPO_ROUND2_ANN_FPATH,
            },
            "aug_hawaii": {"go": True, "normalize": True, "crop": False},
            "aug_beetlepalooza": {"go": True, "normalize": True, "crop": False},
            "aug_biorepo": {"go": True, "normalize": True, "crop": False},
        }
    ]

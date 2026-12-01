"""How much does BeetlePalooza supervision actually help?

BeetlePalooza is ~90% of the training beetles (10,777 of 11,918 without the active learning annotations) and supervises elytra length only; its width labels are documented as unreliable and are masked out. Meanwhile elytra width -- which gets no BeetlePalooza supervision at all -- is measured *more* accurately on BioRepo val than length is (median 1.465% vs 1.978%), despite being the shorter segment, where equal pixel error would imply a larger relative error. That is a hint that BeetlePalooza length supervision is saturated, or that its annotation convention differs from BioRepo's and is pulling predictions off.

Three arms, identical except for how much BeetlePalooza is in the mix:

    bp-000   beetlepalooza.go = False   (no BeetlePalooza at all)
    bp-050   fraction = 0.5             (half the annotations)
    bp-100   fraction = 1.0             (current setup; rerun, not reused)

The 100% arm is rerun rather than reusing exp-011 `1ykzeqat`, because that run predates both the spread-elytra change to biorepo.py and the split-determinism fix, so its train and val sets differ from what these arms will see.

n_steps is held at 60,000 for every arm. Fixed compute isolates the effect of the data: the smaller arms simply make more passes over what remains.

Recipe otherwise matches exp-011 `1ykzeqat` (ViT-S, lr 1e-2, wsd, round-2 annotations).

Run with:
    uv run launch.py train --sweep docs/experiments/020-beetlepalooza-ablation/sweeps/train.py --slurm-acct PAS2136 --slurm-partition nextgen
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

ARMS = [("bp-000", 0.0), ("bp-050", 0.5), ("bp-100", 1.0)]


def _make_run(tag: str, bp_fraction: float) -> dict:
    beetlepalooza = {
        "hf_root": BEETLEPALOOZA_HF_ROOT,
        "annotations": BEETLEPALOOZA_ANN_FPATH,
        "include_polylines": False,
        "go": bp_fraction > 0.0,
    }
    if bp_fraction > 0.0:
        beetlepalooza["fraction"] = bp_fraction

    return {
        "ckpt_dpath": "checkpoints/exp020",
        "seed": 17,
        "learning_rate": 1e-2,
        "schedule": "wsd",
        "n_steps": 20_000,
        "warmup_steps": 1_000,
        "decay_steps": 2_000,
        "n_hours": 9.0,
        "tags": ["exp-020-beetlepalooza-ablation", tag],
        "objective": btx.objectives.Heatmap(heatmap_size=64, sigma=1.0),
        "model": btx.modeling.heatmap.Heatmap(dinov3_ckpt=DINO_CKPT_FPATH),
        "hawaii": {
            "hf_root": HAWAII_HF_ROOT,
            "annotations": HAWAII_ANN_FPATH,
            "include_polylines": False,
        },
        "beetlepalooza": beetlepalooza,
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


def make_cfgs() -> list[dict]:
    return [_make_run(tag, frac) for tag, frac in ARMS]

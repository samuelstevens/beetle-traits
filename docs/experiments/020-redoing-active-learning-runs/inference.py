"""Inference for the two round-1 active-learning arms on BioRepo val.

Training only logs aggregate cm errors, so percent length error (`length_line_err_cm / gt_length_cm`) is not recoverable from wandb: it needs per-beetle `gt_length_cm`. This scores both arms on the same 670-beetle val split so rows can be joined on beetle_id.

    9cq18h6m  round1    trained with active_learning_round1 annotations (1128 total, 458 train)
    95o81a04  no-anns   trained without them (804 total, 134 train)

Both are ViT-B, seed 17, 60k steps, and differ only in `training_annotations`. Appended training annotations are always tagged `train`, so the val split is identical for both.

Run with:
    uv run launch.py inference --sweep docs/experiments/020-redoing-active-learning-runs/inference.py --slurm-acct PAS2136 --slurm-partition nextgen
"""

import pathlib

ESS = pathlib.Path("/fs/ess/PAS2136/cain429/beetles")
BIOREPO_HF_ROOT = ESS / "Subset-Exp"
BIOREPO_ANN_FPATH = ESS / "biorepo-formatted/annotations.json"
BIOREPO_ROUND1_ANN_FPATH = ESS / "active_learning_round1/round1/annotations.json"

OUT_DPATH = pathlib.Path("docs/experiments/020-redoing-active-learning-runs/results")

# wandb run id -> arm label
RUNS = {"9cq18h6m": "round1", "95o81a04": "no-anns"}


def make_cfgs() -> list[dict]:
    return [
        {
            "ckpt_fpath": f"checkpoints/exp020/{run_id}/model.eqx",
            "out_fpath": str(OUT_DPATH / f"{arm}_{run_id}.parquet"),
            "hawaii": {"go": False},
            "beetlepalooza": {"go": False},
            "biorepo": {
                "root": BIOREPO_HF_ROOT,
                "annotations": BIOREPO_ANN_FPATH,
                "training_annotations": BIOREPO_ROUND1_ANN_FPATH,
                "split": "val",
            },
            "n_hours": 1.0,
        }
        for run_id, arm in RUNS.items()
    ]

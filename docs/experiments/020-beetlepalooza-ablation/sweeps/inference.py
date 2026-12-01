"""Inference for the three BeetlePalooza-ablation arms on BioRepo val.

The aggregate wandb metric (`val/biorepo/length_line_err_cm`) separates the arms by ~8%, but within-run wobble over the final five validations is 5-12%, so the ordering is not resolvable from those scalars. This produces per-beetle predictions on the fixed 656-beetle val split so the arms can be compared pairwise on the same specimens.

    5q18p4fr  bp-000  no BeetlePalooza
    fi5tlma6  bp-050  half
    e6nrrdws  bp-100  full

All three ran on the deterministic split (maintain_order fix), so every arm sees an identical val set and rows can be joined on beetle_id.

Run with:
    uv run launch.py inference --sweep docs/experiments/020-beetlepalooza-ablation/sweeps/inference.py --slurm-acct PAS2136 --slurm-partition nextgen
"""

import pathlib

ESS = pathlib.Path("/fs/ess/PAS2136/cain429/beetles")
BIOREPO_HF_ROOT = ESS / "Subset-Exp"
BIOREPO_ANN_FPATH = ESS / "biorepo-formatted/annotations.json"
BIOREPO_ROUND2_ANN_FPATH = ESS / "active_learning_round2/round2/annotations.json"

OUT_DPATH = pathlib.Path("docs/experiments/020-beetlepalooza-ablation/results")

# wandb run id -> (arm label, checkpoint dir). zl0jp66x is the exp-014 ViT-B run, scored
# here only to put it on the same val set as the arms. It is not a fourth arm: it differs in
# backbone (ViT-B), steps (60k), and schedule params, and it predates the split-determinism
# fix, so 82 of the 656 val beetles belong to two-tray species whose train/val assignment it
# drew independently and may have trained on.
RUNS = {
    "5q18p4fr": ("bp-000", "exp020"),
    "fi5tlma6": ("bp-050", "exp020"),
    "e6nrrdws": ("bp-100", "exp020"),
    "zl0jp66x": ("exp014-vitb", "exp014"),
}


def make_cfgs() -> list[dict]:
    return [
        {
            "ckpt_fpath": f"checkpoints/{ckpt_dir}/{run_id}/model.eqx",
            "out_fpath": str(OUT_DPATH / f"{arm}_{run_id}.parquet"),
            "hawaii": {"go": False},
            "beetlepalooza": {"go": False},
            "biorepo": {
                "root": BIOREPO_HF_ROOT,
                "annotations": BIOREPO_ANN_FPATH,
                "training_annotations": BIOREPO_ROUND2_ANN_FPATH,
                "split": "val",
            },
            "n_hours": 1.0,
        }
        for run_id, (arm, ckpt_dir) in RUNS.items()
    ]

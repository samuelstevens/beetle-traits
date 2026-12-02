"""Keypoint inference over only the re-cropped trays (experiment 019).

Same checkpoint and settings as inference.py, but the unlabeled CSV is restricted
to the trays listed in results/recrop_groups.txt (re-cropped and re-ordered on
2026-08-14, so their rows in the June parquet are stale). Build that CSV with:

    uv run python -m btx.scripts.format_unlabeled_biorepo --crops-dpath /fs/ess/PAS2136/CarabidImaging/Output-Finalized/Cropped/cropped --group-images-dpath None --keep-without-metadata --groups-fpath docs/experiments/019-full-measurements/results/recrop_groups.txt --out-fpath /fs/ess/PAS2136/cain429/beetles/beetle-traits/finalized_beetles_recrop.csv

convert_to_cm.py reads this parquet after the full one; any group present here
replaces all of its rows from the earlier parquet.

Run with:
    uv run launch.py inference --sweep docs/experiments/019-full-measurements/sweeps/inference_recrop.py
"""

import pathlib

# Unused for the "unlabeled" split (only unlabeled_annotations is read) but kept
# to satisfy the BioRepo config shape.
BIOREPO_ROOT = pathlib.Path("/fs/ess/PAS2136/cain429/beetles/Subset-Exp")
BIOREPO_ANN_FPATH = pathlib.Path(
    "/fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json"
)
UNLABELED_ANN_FPATH = pathlib.Path(
    "/fs/ess/PAS2136/cain429/beetles/beetle-traits/finalized_beetles_recrop.csv"
)

RUN_ID = "zl0jp66x"
CKPT_FPATH = f"checkpoints/exp014/{RUN_ID}/model.eqx"
# On ess, not scratch: the original exp019 parquet was purged from scratch.
OUT_FPATH = pathlib.Path(
    "/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp019/zl0jp66x_recrop.parquet"
)

SLURM = {
    "slurm_acct": "PAS2136",
    "slurm_partition": "nextgen",
    "n_hours": 1.0,
}


def make_cfgs() -> list[dict]:
    return [
        {
            "ckpt_fpath": CKPT_FPATH,
            "out_fpath": str(OUT_FPATH),
            "batch_size": 256,
            "n_workers": 8,
            "hawaii": {"go": False},
            "beetlepalooza": {"go": False},
            "biorepo": {
                "root": BIOREPO_ROOT,
                "annotations": BIOREPO_ANN_FPATH,
                "unlabeled_annotations": UNLABELED_ANN_FPATH,
                "split": "unlabeled",
            },
            **SLURM,
        }
    ]

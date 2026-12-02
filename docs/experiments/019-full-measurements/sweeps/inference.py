"""Keypoint inference over every finalized beetle crop (experiment 019).

Runs the exp014 base checkpoint zl0jp66x (ViT-B, trained with spread elytra) on
the full finalized beetle set, via the BioRepo "unlabeled" split fed by a CSV of every finalized crop. Output parquet holds pred_coords_px (width +
length endpoints in original-image pixels) per beetle; cm conversion happens in
convert_to_cm.py using the 018 px_per_cm table.

Build the CSV with:
    uv run python -m btx.scripts.format_unlabeled_biorepo --crops-dpath /fs/ess/PAS2136/CarabidImaging/Output-Finalized/Cropped/cropped --group-images-dpath None --keep-without-metadata --out-fpath /fs/ess/PAS2136/cain429/beetles/beetle-traits/finalized_beetles.csv

Run with:
    uv run launch.py inference --sweep docs/experiments/019-full-measurements/sweeps/inference.py
"""

import pathlib

# Unused for the "unlabeled" split (only unlabeled_annotations is read) but kept
# to satisfy the BioRepo config shape.
BIOREPO_ROOT = pathlib.Path("/fs/ess/PAS2136/cain429/beetles/Subset-Exp")
BIOREPO_ANN_FPATH = pathlib.Path(
    "/fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json"
)
UNLABELED_ANN_FPATH = pathlib.Path(
    "/fs/ess/PAS2136/cain429/beetles/beetle-traits/finalized_beetles.csv"
)

RUN_ID = "zl0jp66x"
CKPT_FPATH = f"checkpoints/exp014/{RUN_ID}/model.eqx"
OUT_FPATH = pathlib.Path(
    "/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp019/zl0jp66x.parquet"
)

SLURM = {
    "slurm_acct": "PAS2136",
    "slurm_partition": "nextgen",
    "n_hours": 2.0,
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

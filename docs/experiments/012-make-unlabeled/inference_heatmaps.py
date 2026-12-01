"""Heatmap-saving inference sweep for experiment 012.

Like inference.py but with save_heatmaps=True, which adds per-channel softmax
probability maps (4x64x64) and per-channel entropy to the output parquet.

Run with:
    uv run launch.py inference --sweep docs/experiments/012-make-unlabeled/inference_heatmaps.py
"""

import pathlib

BIOREPO_ROOT = pathlib.Path("/fs/scratch/PAS2136/cain429/Subset-Exp")
BIOREPO_ANN_FPATH = pathlib.Path(
    "/fs/scratch/PAS2136/cain429/biorepo-formatted/annotations.json"
)
BIOREPO_UNLABELED_ANN_FPATH = pathlib.Path(
    "/fs/scratch/PAS2136/cain429/unlabeled_with_scalebar.csv"
)

RUN_IDS = ["1ykzeqat"]

OUT_DPATH = pathlib.Path("/fs/scratch/PAS2136/cain429/beetle-traits/exp-12-heatmap-outputs")

SLURM = {
    "slurm_acct": "PAS2136",
    "slurm_partition": "nextgen",
    "n_hours": 2.0,
}


def make_cfgs() -> list[dict]:
    cfgs = []
    for run_id in RUN_IDS:
        cfgs.append({
            "ckpt_fpath": f"checkpoints/{run_id}/model.eqx",
            "out_fpath": str(OUT_DPATH / f"{run_id}.parquet"),
            "save_heatmaps": True,
            "hawaii": {"go": False},
            "beetlepalooza": {"go": False},
            "biorepo": {
                "root": BIOREPO_ROOT,
                "annotations": BIOREPO_ANN_FPATH,
                "unlabeled_annotations": BIOREPO_UNLABELED_ANN_FPATH,
                "split": "unlabeled",
            },
            **SLURM,
        })

    return cfgs



import pathlib

BIOREPO_ROOT = pathlib.Path("/fs/ess/PAS2136/cain429/beetles/Subset-Exp")
BIOREPO_ANN_FPATH = pathlib.Path(
    "/fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json"
)
BIOREPO_UNLABELED_ANN_FPATH = pathlib.Path("/fs/ess/PAS2136/cain429/beetles/unlabeled_with_scalebar.csv")

RUN_IDS = ["zl0jp66x"]

OUT_DPATH = pathlib.Path("/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp014")

SLURM = {
    "slurm_acct": "PAS2136",
    "slurm_partition": "nextgen",
    "n_hours": 1.0,
}


def make_cfgs() -> list[dict]:
    cfgs = []
    for run_id in RUN_IDS:
        cfgs.append({
            "ckpt_fpath": f"checkpoints/exp014/{run_id}/model.eqx",
            "out_fpath": str(OUT_DPATH / f"{run_id}.parquet"),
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

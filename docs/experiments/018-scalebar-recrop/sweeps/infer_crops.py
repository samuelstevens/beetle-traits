"""Scalebar px_per_cm over the full set of pre-made scalebar crops.

Consumes the cropped scalebar PNGs (one per group image, corrections baked in)
and runs the exp013 heatmap checkpoint to get px_per_cm for every crop.

Run with:
    uv run python docs/experiments/018-scalebar-recrop/sweeps/infer_crops.py

    # With Slurm:
    uv run python docs/experiments/018-scalebar-recrop/sweeps/infer_crops.py \
        --slurm-acct PAS2136 \
        --slurm-partition gpu
"""

import logging
import pathlib

import beartype
import tyro

import btx.scalebar_infer

log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
logging.basicConfig(level=logging.INFO, format=log_format)
logger = logging.getLogger("infer-crops-018")

_CKPT_FPATH = pathlib.Path(
    "/users/PAS2136/cain429/projects/beetle-traits/checkpoints/exp013/u39iaei2/model.eqx"
)
_CROPS_DPATH = pathlib.Path(
    "/fs/ess/PAS2136/CarabidImaging/Output-Finalized/Cropped/scalebars"
)
_OUT_FPATH = pathlib.Path("docs/experiments/018-scalebar-recrop/results/px_per_cm.json")


@beartype.beartype
def main(slurm_acct: str = "", slurm_partition: str = "", n_hours: float = 1.0) -> None:
    cfg = btx.scalebar_infer.CropsConfig(
        ckpt_fpath=_CKPT_FPATH,
        crops_dpath=_CROPS_DPATH,
        out_fpath=_OUT_FPATH,
        slurm_acct=slurm_acct,
        slurm_partition=slurm_partition,
        n_hours=n_hours,
    )

    import submitit

    if slurm_acct:
        executor = submitit.SlurmExecutor(folder=cfg.log_to)
        executor.update_parameters(
            job_name="beetle-scalebar-crops",
            time=int(n_hours * 60),
            partition=slurm_partition,
            gpus_per_node=1,
            ntasks_per_node=1,
            cpus_per_task=1,
            account=slurm_acct,
            mem="16GB",
            stderr_to_stdout=True,
            setup=[
                "unset SLURM_CPUS_PER_TASK",
                "export CUDA_VISIBLE_DEVICES=0",
                "export XLA_PYTHON_CLIENT_PREALLOCATE=false",
            ],
        )
    else:
        executor = submitit.DebugExecutor(folder=cfg.log_to)

    job = executor.submit(btx.scalebar_infer.run_crops, cfg)
    logger.info("Submitted job %s.", job.job_id)
    job.result()


if __name__ == "__main__":
    tyro.cli(main)

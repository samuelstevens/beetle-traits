"""Merge model and manual px_per_cm tables into the final table used downstream.

The model table (px_per_cm.json, from btx.scalebar_infer.run_crops) covers every
image with a scalebar crop. The manual table (px_per_cm_manual.json, from
annotate_edge_cases.py) covers the handful that the model got wrong or that had
no crop at all. Manual always wins, and manual-only stems are added.

Downstream (019-full-measurements/convert_to_cm.py) only needs px_per_cm and
source, so that is all the final table carries.

USAGE:
------
  uv run python docs/experiments/018-scalebar-recrop/merge_px_per_cm.py
"""

import dataclasses
import json
import logging
import pathlib

import beartype
import tyro

log_format = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"
logger = logging.getLogger("merge-px-per-cm")

_RESULTS_DPATH = pathlib.Path("docs/experiments/018-scalebar-recrop/results")


@beartype.beartype
@dataclasses.dataclass(frozen=True)
class Config:
    model_fpath: pathlib.Path = _RESULTS_DPATH / "px_per_cm.json"
    """Model predictions, keyed by group image stem."""
    manual_fpath: pathlib.Path = _RESULTS_DPATH / "px_per_cm_manual.json"
    """Manual corrections, keyed by group image stem. Override the model."""
    out_fpath: pathlib.Path = _RESULTS_DPATH / "px_per_cm_final.json"
    """Merged table: stem -> {px_per_cm, source}."""


@beartype.beartype
def main(cfg: Config) -> None:
    logging.basicConfig(level=logging.INFO, format=log_format)
    assert cfg.model_fpath.exists(), f"Model table not found: '{cfg.model_fpath}'"
    assert cfg.manual_fpath.exists(), f"Manual table not found: '{cfg.manual_fpath}'"

    with cfg.model_fpath.open() as fd:
        model: dict[str, dict] = json.load(fd)
    with cfg.manual_fpath.open() as fd:
        manual: dict[str, dict] = json.load(fd)
    logger.info("Loaded %d model and %d manual measurements", len(model), len(manual))

    final = {
        k: {"px_per_cm": v["px_per_cm"], "source": "model"} for k, v in model.items()
    }
    for stem, rec in manual.items():
        final[stem] = {"px_per_cm": rec["px_per_cm"], "source": "manual"}

    assert len(final) == len(model | manual), f"{len(final)} != {len(model | manual)}"
    n_manual = sum(v["source"] == "manual" for v in final.values())
    assert n_manual == len(manual), f"{n_manual} != {len(manual)}"

    with cfg.out_fpath.open("w") as fd:
        json.dump(final, fd, indent=2)
    logger.info(
        "Wrote %d entries (%d manual) to '%s'", len(final), n_manual, cfg.out_fpath
    )


if __name__ == "__main__":
    tyro.cli(main)

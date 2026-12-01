# Where this repo is at (2026-12-01)

## What this project did

We trained a model that measures ground beetle elytra length and width from NEON Biorepository tray images, then used it to measure every beetle in the collection (about 64,000). A second, smaller model reads the 1 cm scale bar on each tray so pixel lengths can be converted to centimeters.

Getting there took about 20 experiments: hyperparameter sweeps, the switch to a heatmap objective, two rounds of active learning to pick which trays to annotate, and finally the full measurement run. Each experiment has a folder in `docs/experiments/`.

## The two models that matter

| | elytra model | scalebar model |
|---|---|---|
| run | `zl0jp66x` | `u39iaei2` |
| checkpoint | `checkpoints/exp014/zl0jp66x/model.eqx` | `checkpoints/exp013/u39iaei2/model.eqx` |
| trained by | `docs/experiments/014-include-spread-elytra/sweeps/train.py` | `docs/experiments/013-scalebar-training/sweeps/train.py` |
| result | 2.29% mean length error | ~0.5% scale error |

The final measurements came from experiments 018 (scale bars) and 019 (lengths), ending in `docs/experiments/019-full-measurements/results/beetle_lengths_cm_clean.csv`.

## Where things stand

- **Done:** both models trained, full collection measured, write-up (`docs/research/writeup-v4.md`), model card drafted (`model_card.md`).
- **Not reproducible yet:**
  - The final model was trained with code changes that were never committed (spread-elytra handling in `src/btx/data/biorepo.py`).
  - Its train/val split was random per run, so the exact split can't be recovered. That's fixed now, but also uncommitted.
  - Configs point at `/fs/scratch` paths that have been purged. Copies of every input exist in `/fs/ess/PAS2136/cain429/beetles/`.
- **Not usable outside OSC yet:** loading a checkpoint needs a DINOv3 file at an OSC path, even though the checkpoint already contains those weights.

Full trace of data, code and runs: [provenance.md](provenance.md).

## What's in the repo, and what's needed

**Needed:** the code that trains and runs the models, plus the experiments that produced the paper's numbers.

| needed | what it is |
|---|---|
| `src/btx/` | models, losses, data loaders, metrics, scalebar code |
| `train.py`, `train_scalebar.py`, `launch.py`, `inference.py`, `rank.py` | entry points: train, run inference, pick trays to annotate |
| `src/btx/scripts/download_*`, `format_*`, `detect_scalebar_bboxes.py`, `make_scalebar_clips.py` | building the datasets |
| `data/*-formatted/annotations.json` | Hawaii and BeetlePalooza annotations (the BioRepo ones are on ess) |
| experiments 007, 008, 009, 011 | baseline and active-learning rounds (the 2.92 -> 2.55 -> 2.29% table) |
| experiments 013, 014 | the two released models |
| experiments 018, 019 | the final measurements |
| `tests/`, `pyproject.toml`, `uv.lock`, `README.md`, `model_card.md` | the usual |

**Not needed for the paper (can be archived):**

| not needed | what it is |
|---|---|
| experiments 001-004, 006 | early hyperparameter and objective exploration |
| experiment 010 | side study on targeted annotations for 3 genera |
| experiments 015-017 | DINOv2 body-size probing, a different project |
| experiment 012 results (850 MB) | inference dumps; too big for git anyway |
| `notebooks/`, `docs/row_template_rename_demo.py`, rename scripts in `src/btx/scripts/` | early exploration and one-off file-renaming fixes |
| `docs/research/writeup-v1..v3.md`, `docs/api/` | old drafts, generated docs |
| `BodySizeMeasuremntsForManualReorder.csv`, `beetle keypoint estimation-1.pdf`, `slurm-*.out` | stray files at the root |

**Unclear, your call:** experiment 005 (round-1 selection analysis), the two experiments numbered 020 (BeetlePalooza ablation and active-learning reruns), Sam's logbook.

**Local only, never in git (already ignored):** `.wandb/` 38 GB, `wandb/` 13 GB, `logs/` 11 GB, `.venv/` 9 GB, `checkpoints/` 3 GB. Keep the two released checkpoints until they're on Hugging Face.

Path-by-path detail: [repo-cleanup.md](repo-cleanup.md).

## To-do, in order

1. Snapshot everything to an archive branch (commands in `repo-cleanup.md`).
2. Commit the uncommitted `src/btx/` changes, which the final model depends on.
3. Remove the "not needed" list from `main`.
4. Point the 013/014/018/019 configs at the ess copies instead of scratch.
5. Fix checkpoint loading so it doesn't need the OSC DINOv3 file, and add a simple "folder of crops -> CSV of measurements" script.
6. Upload both checkpoints with the model card.

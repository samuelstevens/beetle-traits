# Experiments

Each folder is one experiment: sweep configs (`sweeps/`), an analysis notebook (marimo, `uv run marimo edit notebook.py`), helper scripts, and small results. Folder numbers match the W&B tags and checkpoint folders of the runs (`exp-014-...`, `checkpoints/exp014/`), so they are kept even though some numbers are missing.

If you only want to use or retrain the released models, you do not need anything here: see the top-level README (`measure.py`, `configs/`).

## Behind the released models and measurements

| folder | what it is | key runs and outputs |
|---|---|---|
| `014-include-spread-elytra` | **Released elytra model.** ViT-B/16, base + both active-learning rounds, spread-elytra annotations included. Same settings as `configs/train_elytra.py`. | `zl0jp66x` |
| `013-scalebar-training` | **Released scale-bar model**, trained on 73 scale-bar clips (58 train, 15 val). Same settings as `configs/train_scalebar.py`. | `u39iaei2` |
| `018-scalebar-recrop` | Pixels per cm for every tray: scale-bar crops (bad automatic boxes redrawn by hand), scale-bar model inference, a few manual measurements, merged. | `results/px_per_cm_final.json` (3,597 trays) |
| `019-full-measurements` | Elytra model on every beetle crop, converted to cm, flagged and reviewed by hand. Also the prediction figures. | `results/beetle_lengths_cm_clean.csv` (63,927 beetles) |
| `021-redoing-active-learning-runs` | Same recipe as `zl0jp66x`, trained without the active-learning annotations and with round 1 only, scored on the same 656-beetle validation split. W&B tags still say `020-...`. | `95o81a04` (2.92% mean length error), `9cq18h6m` (2.55%) |
| `020-beetlepalooza-ablation` | How much the BeetlePalooza data helps (0%, 50%, 100%), plus `zl0jp66x` scored on the 656-beetle split (2.28%). | `analyze.py` |

## How the active-learning annotations were chosen

| folder | what it is |
|---|---|
| `005-active-learning` | First models trained on the base annotations, and the ranking that picked the round-1 trays (`sweeps/rank.py`, runs `gxdlfrgd`, `egqr97d7`, `v1t5i5tq`). Design notes in `plan.md` and `rank-spec.md`. |
| `009-round2-training` | Model trained with round-1 annotations, and the ranking that picked the round-2 trays (`sweeps/rank.py`). |

## History (superseded, kept for reference)

| folder | what it is |
|---|---|
| `007-biorepo-split` | Adding BioRepo to training, not just validation. ViT-S baseline `um3ukq2x`. |
| `008-round1` | Round-1 results with ViT-S (`9a7jk34w`). |
| `011-round2-results` | Round-2 runs `1ykzeqat` (ViT-S) and `7wdeiefc` (ViT-B). `019`'s figure scripts (`make_collage.py`, `make_prediction_previews.py`) read `7wdeiefc`'s predictions from here. |

These earlier runs differ from the released recipe in backbone, learning rate, schedule and steps, so their numbers are not comparable to the rows above.

## Provenance notes

- **Inputs.** The configs point at copies of every input under `/fs/ess/PAS2136/cain429/beetles/` on the Ohio Supercomputer Center (the original `/fs/scratch` copies were purged). Each run's exact config, git commit and hardware are in W&B (project `beetle-traits`).
- **Code state for `zl0jp66x`.** W&B records commit `096c3b7`, but the run also used the spread-elytra handling in `src/btx/data/biorepo.py`, which was only committed later (`dc205de`).
- **Validation split.** `zl0jp66x` was trained before the train/val split was made deterministic (`dc205de`), so its exact split cannot be recovered and a few of the 656 validation beetles used by `020` and `021` may have been in its training trays. Runs in `020` and `021` use the deterministic split.
- **Base annotations.** Rerunning `btx.scripts.format_biorepo` on the base set gives 667 beetles; the annotation file the models used has 666 (one Calosoma affine specimen was removed by hand; see the script's docstring).

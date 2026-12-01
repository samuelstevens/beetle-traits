# Repo cleanup plan

Goal: keep everything as it is on an archive branch, then leave `main` with only what's needed to reproduce the paper (training the elytra model, training the scalebar model, and producing the final measurements).

Sizes are on disk as of 2026-12-01. Most of the bulk (about 70 GB) is already gitignored, so it can never be pushed. The real decisions are about which source files and experiment folders belong on `main`.

## 1. Suggested workflow

```sh
# 1. Snapshot everything, including uncommitted work, on an archive branch.
git switch -c archive/pre-cleanup
git add -A            # .gitignore already keeps out .wandb, checkpoints, logs, etc.
git status            # check nothing huge got staged (see section 5)
git commit -m "Snapshot of all work before cleanup"
git push -u origin archive/pre-cleanup

# 2. Back to main, bring over the snapshot, then delete what isn't needed.
git switch main
git merge archive/pre-cleanup   # fast-forward
git rm -r <paths from section 3>
git commit -m "Remove exploratory experiments and one-off scripts"
git push
```

Check `git status` after `git add -A` in step 1: `docs/experiments/012-make-unlabeled/results/` holds 850 MB of CSV and Parquet that is **not** gitignored, and GitHub rejects files over 100 MB (see section 5).

## 2. Keep on `main` (needed for the paper and model card)

### Core code

| path | why |
|---|---|
| `src/btx/` (except the scripts listed in section 3) | models, objectives, data loaders, metrics, and scalebar training/inference |
| `train.py`, `train_scalebar.py`, `launch.py`, `inference.py`, `rank.py` | entry points for training, inference, and active-learning selection |
| `pyproject.toml`, `uv.lock`, `.python-version`, `justfile` | environment |
| `tests/` | unit and integration tests |
| `README.md`, `CLAUDE.md`, `AGENTS.md` | docs and agent instructions. Update the README's getting-started command, which uses old flags. |
| `model_card.md` | the Hugging Face model card |
| `data/*-formatted/annotations.json` (20 MB) | training annotations for Hawaii, BeetlePalooza, and BioRepo. Alternatively, publish them with the data and remove them here. |

### Data-pipeline scripts (`src/btx/scripts/`)

| script | role |
|---|---|
| `download_hawaii.py`, `download_beetlepalooza.py`, `download_biorepo.py` | get the source datasets |
| `format_hawaii.py`, `format_beetlepalooza.py`, `format_biorepo.py`, `format_biorepo_v2.py`, `format_unlabeled_biorepo.py` | build the annotation files and the unlabeled pool |
| `detect_scalebar_bboxes.py`, `make_scalebar_clips.py` | scalebar crops for training and inference |
| `visualize_scalebar_predictions.py`, `validate_beetlepalooza_annotations.py` | QA. Optional, but small. |

### Experiments behind reported results

| experiment | what it backs |
|---|---|
| `007-biorepo-split` | baseline run `um3ukq2x` ("base annotations", 2.92% error) |
| `008-round1` | round-1 active-learning run `9a7jk34w` (2.55%) |
| `005-active-learning` | round-1 selection analysis (only if the paper discusses it) |
| `009-round2-training`, `011-round2-results` | round-2 training and results (`1ykzeqat`) |
| `012-make-unlabeled` | inference over the unlabeled pool for round-2 selection. **Code only, not `results/`.** |
| `013-scalebar-training` | scalebar model `u39iaei2` |
| `014-include-spread-elytra` | final elytra model `zl0jp66x` |
| `018-scalebar-recrop` | final `px_per_cm` table |
| `019-full-measurements` | final measurements over about 64,000 beetles, plus the paper figures (collages, previews) |

### Research docs

| path | note |
|---|---|
| `docs/research/paper-methods.md` | methods reference. Note: sections 2 and 6 describe ViT-S runs, not the final ViT-B model. |
| `docs/research/writeup-v4.md` | latest write-up |
| `docs/research/beetle keypoint estimation.pdf` | write-up PDF. There's also a different copy at the repo root (see section 3). |

## 3. Candidates to delete from `main` (kept on the archive branch)

### Exploratory experiments, not in the paper

| path | size | what it was |
|---|---|---|
| `docs/experiments/001-extra-data` | 164K | learning-rate sweep with/without BeetlePalooza |
| `docs/experiments/002-augmentation` | 1.9M | augmentation sweep |
| `docs/experiments/003-lr-scheduling` | 564K | schedule sweep (pre-heatmap) |
| `docs/experiments/004-heatmap` | 4.5M | first heatmap-objective runs |
| `docs/experiments/006-lr-scheduling-with-heatmap` | 1.4M | schedule sweep with heatmap objective |
| `docs/experiments/010-annotation-improvements` | 12M | targeted annotations for 3 genera (side study) |
| `docs/experiments/015-manifold-check`, `016-size-probe`, `017-size-cosine` | 150K | DINOv2 body-size / SAE probing; a different project |

Some of 001-006 may be worth keeping if the paper cites the learning-rate sweep ("we swept learning rates and found 0.01"). The run that justifies that number may be in 009 instead. Check before deleting.

### One-off scripts and stray files

| path | what it is |
|---|---|
| `src/btx/scripts/apply_rename_log.py`, `rollback_renames.py`, `row_template_match_rename.py` | one-off tooling for renaming beetle image files on disk. `format_biorepo.py` has its own template matching and doesn't import these. |
| `src/btx/scripts/visualize_csv_ordering.py`, `docs/row_template_rename_demo.py` | debugging the same renaming issue |
| `src/btx/scripts/visualize_individual_annotations.py` | ad-hoc visualization |
| `notebooks/` (5 marimo notebooks, Feb 2026) | early data exploration |
| `docs/notebooks/heatmap-math.py` | heatmap explainer. Keep if you want it as documentation. |
| `docs/research/writeup-v1.md`, `writeup-v2.md`, `writeup-v3.md` | superseded by v4 |
| `docs/api/` | generated pdoc output. Regenerate instead of committing. |
| `beetle keypoint estimation-1.pdf` (repo root) | a different version from the one in `docs/research/`. Keep whichever is current. |
| `BodySizeMeasuremntsForManualReorder.csv` (repo root) | manual scalebar/reorder notes |

## 4. Your call

| path | question |
|---|---|
| `docs/experiments/020-beetlepalooza-ablation` | BeetlePalooza on/off ablation (August). For the paper or a reviewer response? Then keep. |
| `docs/experiments/020-redoing-active-learning-runs` | rerun of the round-1 active-learning arms. Same question. Also, two experiments share the number 020; renumber one to 021 if both stay. |
| `docs/research/logbooks/sam.md` | Sam's logbook. Ask Sam. |
| `docs/experiments/005-active-learning` | keep only if the paper uses its selection analysis or UMAP figure |

## 5. Never commit (local only)

All of these are already gitignored except where noted. Deleting them from disk is separate from cleaning up git; only do it once you're sure.

| path | size | note |
|---|---|---|
| `docs/experiments/012-make-unlabeled/results/` | 850 MB | **not ignored.** `1ykzeqat.csv` is 583 MB, above GitHub's 100 MB limit. Add `docs/experiments/012-make-unlabeled/results/*.csv` and `*.parquet` to `.gitignore`, or move them to `/fs/ess`. |
| `docs/experiments/019-full-measurements/results/beetle_lengths_cm*.csv` | 64 MB | **not ignored.** These are the final measurements; publish them with the paper's data (e.g. a Hugging Face dataset) rather than in git. |
| `.wandb/` | 38 GB | local W&B runs. The model card's hyperparameters and compute times came from here, for `zl0jp66x` and `u39iaei2`. The same data is on wandb.ai. |
| `wandb/` | 13 GB | older W&B runs |
| `logs/` | 11 GB | Slurm/submitit logs |
| `checkpoints/` | 3.3 GB | **keep the files `exp014/zl0jp66x/model.eqx` and `exp013/u39iaei2/model.eqx` until they're on Hugging Face.** Everything else can go once you're sure. |
| `.venv/` | 8.6 GB | recreated by `uv sync` |
| `calosoma_examples/`, `pascal_examples/` | 49 MB | ad-hoc image dumps |
| `__marimo__/`, `__pycache__/`, `.ruff_cache/`, `.pytest_cache/`, `.hypothesis/` | small | caches |
| `slurm-*.out` | small | stray Slurm logs |

## 6. Uncommitted changes to tracked files

These are modified but not committed. Commit them on the archive branch, and most of them should stay on `main`:

- `src/btx/data/biorepo.py`, `hawaii.py`: deterministic train/val split fix (`maintain_order=True`), and spread-elytra handling in `biorepo.py`. **Keep.**
- `src/btx/data/beetlepalooza.py`: `fraction` option for the experiment 020 BeetlePalooza ablation. Keep if 020 stays.
- `inference.py`: optional heatmap/entropy output and a fixed-size CLS-embedding column. **Keep.**
- `src/btx/scalebar_infer.py`: `run_crops`, the inference on pre-made scalebar crops that 018 uses. **Keep.**
- `src/btx/scripts/visualize_scalebar_predictions.py`, `row_template_match_rename.py`: follow the decision in section 3.
- `pyproject.toml`, `uv.lock`: adds `anywidget`. **Keep.**
- `.gitignore`: ignores run artifacts. **Keep.**
- notebook edits in 004, 010, 011, 013 and `005/results/umap-selection-overlay.png`: follow those experiments.

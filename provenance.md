# How the released models were made

Reconstructed on 2026-12-01 from W&B run metadata (`.wandb/wandb/run-*/files/`), sweep files, and what still exists on disk. "Verified" means checked against a file on disk; "inferred" means the evidence points that way but nothing records it directly.

## Summary

| | elytra model | scalebar model |
|---|---|---|
| W&B run | `zl0jp66x` (2026-04-21) | `u39iaei2` (2026-04-09) |
| checkpoint | `checkpoints/exp014/zl0jp66x/model.eqx` | `checkpoints/exp013/u39iaei2/model.eqx` |
| sweep | `docs/experiments/014-include-spread-elytra/sweeps/train.py` (untracked) | `docs/experiments/013-scalebar-training/sweeps/train.py` |
| launched with | `uv run launch.py train --sweep ...` | `uv run python train_scalebar.py --sweep ...` |
| git commit recorded by W&B | `096c3b7` | `473bdae` |
| code actually used | `096c3b7` **plus uncommitted changes** (see "Code state") | `473bdae` **plus uncommitted scalebar code**, later committed in `096c3b7` |

## Data lineage

All `/fs/scratch` paths in the run configs have been purged. Every one has a copy under `/fs/ess/PAS2136/cain429/beetles/` (verified: every image each file references still resolves).

```
Hawaii-beetles (HF) ---- format_hawaii.py --------> data/hawaii-formatted/annotations.json          (in git)
2018-NEON-beetles (HF) - format_beetlepalooza.py -> data/beetlepalooza-formatted/annotations.json   (in git)

NEON BioRepo trays (Subset-Exp)
  -> annotated in TORAS (base set: 804 beetles, 78 trays)
  -> format_biorepo.py (template-matches crops to tray positions)
  -> biorepo-formatted/annotations.json ............................ "annotations"

Active learning round 1
  exp005 models gxdlfrgd, egqr97d7, v1t5i5tq -> inference on unlabeled pool -> rank.py (50 trays)
  -> TORAS -> format_biorepo_v2.py -> active_learning_round1/round1/annotations.json (324)

Active learning round 2
  exp009 model (trained with round 1) -> inference -> rank.py (exp009/sweeps/rank.py, 50 trays)
  -> TORAS -> format_biorepo_v2.py -> active_learning_round2/round2/annotations.json (941, cumulative: includes round 1)
                                                               ......... "training_annotations"
```

### Inputs to `zl0jp66x`

| config key | path in run config | current location |
|---|---|---|
| `hawaii.annotations` | `data/hawaii-formatted/annotations.json` | same (in git) |
| `hawaii.hf_root` | `/fs/ess/PAS2136/samuelstevens/datasets/hawaii-beetles` | same |
| `beetlepalooza.annotations` | `data/beetlepalooza-formatted/annotations.json` | same (in git) |
| `beetlepalooza.hf_root` | `/fs/ess/PAS2136/samuelstevens/datasets/beetlepalooza-beetles` | same |
| `biorepo.annotations` | `/fs/scratch/PAS2136/cain429/biorepo-formatted/annotations.json` | `/fs/ess/PAS2136/cain429/beetles/biorepo-formatted/annotations.json` |
| `biorepo.root` | `/fs/scratch/PAS2136/cain429/Subset-Exp` | `/fs/ess/PAS2136/cain429/beetles/Subset-Exp` |
| `biorepo.training_annotations` | `/fs/scratch/PAS2136/cain429/active_learning_round2/round2/annotations.json` | `/fs/ess/PAS2136/cain429/beetles/active_learning_round2/round2/annotations.json` |
| `model.dinov3_ckpt` | `/fs/ess/PAS2136/samuelstevens/models/dinov3-jax/dinov3_vitb16.eqx` | same |

Note: 138 of the 804 base rows store an absolute `/fs/ess/PAS2136/CarabidImaging/...` path in `rel_individual_img_path`. They only work because `root / absolute_path` returns the absolute path in pathlib. Round-2 rows store absolute `CarabidImaging` paths throughout.

### Inputs to `u39iaei2`

```
CarabidImaging Output/Scalebar/Plotted (red boxes drawn around each bar)
  -> detect_scalebar_bboxes.py -> scalebar_bboxes.json
  -> make_scalebar_clips.py (scalebar annotations from base + round-2 files)
  -> scalebar_clips/clips.json (73 clips; split = sorted paths, last 20% val -> 58 train / 15 val)
```

| config key | path in run config | current location |
|---|---|---|
| `scalebar.clips_json` | `/fs/scratch/PAS2136/cain429/beetle-traits/scalebar_clips/clips.json` | `/fs/ess/PAS2136/cain429/beetles/beetle-traits/scalebar_clips/clips.json` |
| `model.dinov3_ckpt` | `/fs/ess/PAS2136/samuelstevens/models/dinov3-jax/dinov3_vits16.eqx` | same |

`clips.json` still lists `clip_fpath` values on scratch. The PNGs exist in the ess folder (all 73 verified), so the paths need rewriting to run again. The val split is taken by sorting `clip_fpath`, and rewriting the shared prefix doesn't change that order.

## Code state at training time

- **`zl0jp66x`.** W&B recorded commit `096c3b7` but saved no diff. The spread-elytra handling, which experiment 014 exists to test, is **not** in `096c3b7`. It's in the uncommitted `src/btx/data/biorepo.py`, which keeps 4-point `elytra_width` polylines and reduces them to the outer two points. So the run used uncommitted code (inferred from the experiment's name and purpose; nothing logs it directly).
- The deterministic-split fix (`maintain_order=True` in `biorepo.py` and `hawaii.py`) was saved on 2026-08-06, after training. `zl0jp66x` was therefore trained on a nondeterministic split. Its exact train/val membership can't be recovered, and rerunning the sweep with current code gives a different (now fixed) split.
- **`u39iaei2`.** Recorded commit `473bdae` (2026-03-31). `scalebar_trainer.py`, `train_scalebar.py`, and the scalebar datasets were committed later, in `096c3b7` (2026-04-15, "scalebar training"), so the run used that code before it was committed.

## Producing the final measurements

```
Scale (experiment 018)
  manual CVAT boxes for bad auto-boxes -> recrop_scalebars.py
  -> crops in /fs/ess/PAS2136/CarabidImaging/Output-Finalized/Cropped/scalebars
  -> sweeps/infer_crops.py (u39iaei2, btx.scalebar_infer.run_crops) -> results/px_per_cm.json
  -> annotate_edge_cases.py -> results/px_per_cm_manual.json
  -> merge_px_per_cm.py -> results/px_per_cm_final.json (3,592 model + 5 manual)

Lengths (experiment 019)
  format_finalized_beetles.py -> finalized_beetles.csv (every crop in Output-Finalized/Cropped/cropped)
  -> sweeps/inference.py (zl0jp66x) -> zl0jp66x.parquet          (config says scratch; copy on ess exp019/)
  -> sweeps/inference_recrop.py (zl0jp66x, re-cropped trays) -> /fs/ess/.../exp019/zl0jp66x_recrop.parquet
  -> convert_to_cm.py (+ px_per_cm_final.json) -> results/beetle_lengths_cm.csv, beetle_lengths_cm_clean.csv (63,927 beetles)
  -> manual review -> /fs/ess/PAS2136/cain429/beetles/beetle_lengths_cm_reviewed_clean.csv
```

Both 019 inference parquets survive in `/fs/ess/PAS2136/cain429/beetles/beetle-traits/exp019/` (`zl0jp66x.parquet` and `zl0jp66x_recrop.parquet`), and the 014 validation inference is at `.../exp014/zl0jp66x.parquet`. `convert_to_cm.py` already reads both from there.

## What's needed for reproducibility

1. **Commit the training-time code.** The uncommitted `biorepo.py` changes (spread elytra and the split fix) are what any rerun needs. Commit the experiment 013/014/018/019 folders too.
2. **Point configs at ess, not scratch.** Update the 014 sweep, the 019 sweeps, and `clips.json`, or move the inputs to one stable directory and reference that.
3. **Freeze the split.** Write the train/val beetle IDs to a checked-in manifest, so the reported numbers are auditable and don't depend on code behavior.
4. **Make checkpoints load on their own.** `btx.modeling.load_ckpt` builds the model by reading the DINOv3 file named in the checkpoint header, then overwrites every weight. Building the ViT from its architecture config (the `.eqx` already holds all the weights) would let the released files load anywhere, without the OSC path.
5. **A small public inference entry point.** For example, a script that takes a checkpoint and a folder of crops and writes `length_px`/`width_px` (and `px_per_cm` for scale-bar crops) to CSV, so users don't need the dataset config machinery in `inference.py`.

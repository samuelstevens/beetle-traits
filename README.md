# Beetle Traits

Measure ground beetle (Carabidae) elytra length and width from NEON Biorepository tray images.

A frozen DINOv3 vision transformer with a small heatmap head finds the two endpoints of the elytra length line and the elytra width line on a crop of one beetle. A second, smaller model of the same design finds the ends of each tray's 1 cm scale bar, which converts pixel lengths to centimeters. We used the two models to measure every ground beetle in the NEON Biorepository tray images (63,927 beetles after quality review), with 2.29% mean (1.65% median) error on elytra length for held-out specimens.

- **Models:** https://huggingface.co/imageomics/beetle-elytra-measurement-predictor (see `model_card.md`)
- **Final measurements:** `docs/experiments/019-full-measurements/results/beetle_lengths_cm_clean.csv` (TODO: move to the published dataset)

![Predicted elytra length (yellow) and width (cyan) on six randomly chosen NEON Biorepository beetles](docs/images/example-predictions.png)

*The released elytra model on six randomly chosen beetles from the NEON Biorepository collection.*

## Quickstart: measure your own crops

```sh
git clone https://github.com/samuelstevens/beetle-traits
cd beetle-traits
uv sync   # Python 3.12, JAX with CUDA 12 (runs on CPU too, slowly)
```

```sh
# Folder of single-beetle crops -> length_px, width_px, line endpoints, mean_entropy
uv run measure.py --imgs-dpath beetle_crops/ --out-fpath lengths.csv

# Folder of scale-bar crops -> px_per_cm, bar endpoints
uv run measure.py --kind scalebar --imgs-dpath scalebar_crops/ --out-fpath px_per_cm.csv
```

The first run downloads the released checkpoint from Hugging Face (`imageomics/beetle-elytra-measurement-predictor`; TODO: private until release). Pass `--ckpt-fpath` to use a local checkpoint instead.

Divide a beetle's `length_px` and `width_px` by the `px_per_cm` of its tray to get centimeters.

To check predictions by eye, draw the lines on a random sample of your images (as in the figure above):

```sh
uv run python -m btx.scripts.draw_predictions --preds-fpath lengths.csv --out-fpath sample.png --n 8
```

Add `--title-col <column>` to label each image with a column you joined onto the CSV, such as species.

### What your images need to look like

The models were trained only on NEON Biorepository / CarabidImaging tray photographs, so inputs should match that setting:

- **Beetle crops:** one pinned ground beetle per image, photographed from above (dorsal view) on a plain tray background, with the whole beetle in frame. Any size and any orientation; each crop is resized to 256 x 256 without keeping its aspect ratio, so very elongated crops are squashed.
- **Scale-bar crops:** a tight crop around a scale bar that spans exactly 1 cm. The model assumes the bar's pixel length is the pixels-per-centimeter of the tray.
- **Formats:** png, jpg or tif. `measure.py` searches the folder recursively.
- **Same scale:** a beetle crop and its tray's scale-bar crop must come from the same image at the same resolution, since `px_per_cm` is in the tray image's pixels.

Not suitable: field photos, live beetles, specimens in vials, whole tray images, non-carabid beetles. See the model card for known limitations.

**Getting crops.** These tools start from crops; they do not find beetles in a tray photo. The crops the models were trained on, and the scale-bar crops, came from the imaging and cropping workflow in East et al. (2026), [From collection trays to AI-ready data: An operational framework for automated batch entomological specimen processing](https://doi.org/10.3897/BDJ.14.e213516), *Biodiversity Data Journal* 14: e213516, with code at https://github.com/Imageomics/CarabidImaging. Following that workflow gives crops that match what the models expect.

### Output columns

| `--kind elytra` | meaning |
|---|---|
| `img_fpath` | input image |
| `length_px`, `width_px` | elytra length and width in the input image's pixels |
| `length_x0` ... `width_y1` | endpoints of the two lines, in the input image's pixels |
| `mean_entropy` | heatmap uncertainty; higher means less certain. Useful for picking predictions to check by hand. |

| `--kind scalebar` | meaning |
|---|---|
| `img_fpath` | input image |
| `px_per_cm` | length of the 1 cm bar in pixels |
| `x0`, `y0`, `x1`, `y1` | bar endpoints |
| `entropy` | heatmap uncertainty |

## Retraining

The recipes in `configs/` reproduce the two released models with the same settings as the runs that produced them: `configs/train_elytra.py` (experiment 014) and `configs/train_scalebar.py` (experiment 013). All their inputs come from one data folder, so you set paths once.

**1. Get the DINOv3 weights from Meta.** Using the released checkpoints needs nothing extra, but training starts from the pretrained DINOv3 backbone, which you must download yourself under Meta's DINOv3 License:

1. Request access at https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/. Meta emails you download URLs once approved.
2. Download the ViT-B/16 and ViT-S/16 backbones pretrained on LVD-1689M with `wget` (Meta asks that you not use a browser), keeping Meta's file names, e.g. `dinov3_vitb16_pretrain_lvd1689m-<hash>.pth`. The converter reads the model name from the file name.
3. Convert each to Equinox:
   ```sh
   uv run --with torch src/btx/modeling/dinov3.py --dinov3-ckpt dinov3_vitb16_pretrain_lvd1689m-<hash>.pth --dump-to $BTX_DATA_ROOT/dinov3
   uv run --with torch src/btx/modeling/dinov3.py --dinov3-ckpt dinov3_vits16_pretrain_lvd1689m-<hash>.pth --dump-to $BTX_DATA_ROOT/dinov3
   ```
   This writes `dinov3_vitb16.eqx` and `dinov3_vits16.eqx`.

The DINOv3 weights on Hugging Face (`facebook/dinov3-*`) are in a different format that this converter does not read.

**2. Put the data in one folder** and point `BTX_DATA_ROOT` at it:

```
$BTX_DATA_ROOT/
  hawaii/                       uv run python -m btx.scripts.download --dataset hawaii --dump-to $BTX_DATA_ROOT/hawaii
  beetlepalooza/                uv run python -m btx.scripts.download --dataset beetlepalooza --dump-to $BTX_DATA_ROOT/beetlepalooza
  biorepo/                      NEON BioRepo crops and annotations (TODO: not public yet; will come from the Hugging Face dataset)
    annotations.json            base annotations (804 beetles)
    active_learning.json        active-learning rounds 1 and 2 (941 beetles)
    scalebar_clips/clips.json   scale-bar training clips
  dinov3/                       from step 1
    dinov3_vitb16.eqx
    dinov3_vits16.eqx
```

The Hawaii and BeetlePalooza annotations are already in this repository (`data/`). The NEON BioRepo images and annotations will be published with the dataset; until then the BioRepo step only works on the Ohio Supercomputer Center, where leaving `BTX_DATA_ROOT` unset makes the recipes use the original locations.

**3. Train:**

```sh
export BTX_DATA_ROOT=/path/to/data
uv run launch.py train --sweep configs/train_elytra.py       # about 8.5 h on one A100 (40 GB)
uv run python train_scalebar.py --sweep configs/train_scalebar.py   # about 25 min on one A100
```

Add `--slurm-acct <ACCOUNT> --slurm-partition <PARTITION>` to submit to a Slurm cluster instead of running locally. Checkpoints are written to `checkpoints/elytra/<run id>/model.eqx` and `checkpoints/scalebar/<run id>/model.eqx`, and can be used directly with `measure.py --ckpt-fpath`. Training logs to Weights & Biases (project `beetle-traits`). Any single path can also be overridden on the command line, e.g. `--biorepo.root /other/path`.

A retrained elytra model will not match the released one's numbers to the last digit: the released model was trained before the train/val split was made deterministic, so a retrained model sees a slightly different split.

## Where each result comes from

See [`docs/experiments/README.md`](docs/experiments/README.md) for what each experiment folder contains.

| result | value | produced by |
|---|---|---|
| released elytra model | `zl0jp66x` | `docs/experiments/014-include-spread-elytra/sweeps/train.py` |
| released scale-bar model | `u39iaei2` | `docs/experiments/013-scalebar-training/sweeps/train.py` |
| elytra length error, base annotations only | 2.92% mean | exp 021-redoing-active-learning-runs, run `95o81a04` |
| ... after active-learning round 1 | 2.55% mean | exp 021-redoing-active-learning-runs, run `9cq18h6m` |
| ... after round 2 (released model) | 2.29% mean, 1.65% median | `zl0jp66x`; 2.28% on the fixed 656-beetle validation split used by the 020 runs (`020-beetlepalooza-ablation/results/exp014-vitb_zl0jp66x.parquet`) |
| elytra width error | 1.78% mean, 1.23% median | `zl0jp66x` |
| scale-bar length error | 0.544% mean, 0.544% median, 1.58% max (15 validation clips) | `docs/experiments/013-scalebar-training/eval_length_error.py` |
| BeetlePalooza ablation | | `docs/experiments/020-beetlepalooza-ablation/analyze.py` |
| px per cm for every tray | 3,597 trays | `docs/experiments/018-scalebar-recrop/` (`sweeps/infer_crops.py`, then `merge_px_per_cm.py`) |
| final measurements | 63,927 beetles | `docs/experiments/019-full-measurements/` (`sweeps/inference.py`, `sweeps/inference_recrop.py`, then `convert_to_cm.py`) |

The three error rows come from runs with the same recipe (ViT-B/16, 60k steps, learning rate 0.01) that differ only in which BioRepo annotations they saw. `zl0jp66x` was trained before the train/val split was made deterministic, so its validation numbers may include a few specimens from its own training trays.

## How the models and measurements were made

The released models came out of a loop. A model is trained on every annotated beetle; it then scores the unannotated beetles, and the trays where it is least certain are sent for annotation (active learning, two rounds). A separate scale-bar model converts pixels to centimeters, and the final elytra model plus the scale-bar model then measure every beetle in the collection. The steps below are that full pipeline, including how the annotations were made. To retrain the released models from the finished annotations, see [Retraining](#retraining) instead. The experiment configs point at copies of every input under `/fs/ess/PAS2136/cain429/beetles/` on the Ohio Supercomputer Center; outside OSC, the NEON BioRepo images and annotations are not yet public (TODO: Hugging Face dataset), so steps 1c onward cannot be rerun yet.

1. **Data**
   1. `uv run python -m btx.scripts.download --dataset hawaii`, then `btx.scripts.format_hawaii`. The output is committed as `data/hawaii-formatted/annotations.json`.
   2. `uv run python -m btx.scripts.download --dataset beetlepalooza`, then `btx.scripts.format_beetlepalooza`. Output committed as `data/beetlepalooza-formatted/annotations.json`.
   3. BioRepo: `btx.scripts.format_biorepo` turns TORAS exports into annotation files. Its docstring lists the exact inputs for the base set and both active-learning rounds.
2. **Elytra model:** `uv run launch.py train --sweep configs/train_elytra.py` (the original run used `docs/experiments/014-include-spread-elytra/sweeps/train.py`, with identical settings).
3. **Scale-bar model:** build training clips with `btx.scripts.detect_scalebar_bboxes` and `btx.scripts.make_scalebar_clips`, then `uv run python train_scalebar.py --sweep configs/train_scalebar.py` (originally `docs/experiments/013-scalebar-training/sweeps/train.py`).
4. **Active learning** (how the round 1 and round 2 annotations were chosen): `btx.scripts.format_unlabeled_biorepo` lists the unlabeled pool, `launch.py inference` scores it, and `launch.py rank` picks the trays to annotate (experiments 005 and 009).
5. **Final measurements:** experiment 018 (scale bars for every tray), then experiment 019 (elytra for every beetle and the conversion to centimeters).

Checkpoints from training contain the DINOv3 backbone's architecture in their header and load without the original DINOv3 file. Older checkpoints can be converted with `btx.scripts.add_vit_cfg`.

## Repository layout

| path | contents |
|---|---|
| `src/btx/` | models (`modeling/`), training objectives (`objectives/`), datasets and augmentation (`data/`), scale-bar training and inference |
| `src/btx/scripts/` | data download and formatting, scale-bar clip preparation, checkpoint conversion |
| `train.py`, `inference.py`, `rank.py` | elytra model training, batch inference to Parquet, active-learning tray selection; run through `launch.py` |
| `train_scalebar.py` | scale-bar model training |
| `measure.py` | folder of crops -> CSV, for using the released models |
| `configs/` | training recipes for the two released models; inputs from `BTX_DATA_ROOT` (see `src/btx/paths.py`) |
| `docs/experiments/NNN-name/` | one folder per experiment: sweep configs, analysis notebooks (marimo), results. [`docs/experiments/README.md`](docs/experiments/README.md) says what each one is. |
| `data/` | formatted Hawaii and BeetlePalooza annotations |
| `tests/` | unit and integration tests |

## Development

- `just test` runs fast unit tests; `just test-all` also runs slow integration tests (end-to-end train then infer, real ViT checkpoints). The `.env` file sets `DINOV3_JAX_CKPTS` and `DINOV3_PT_CKPTS` so the tests can find DINOv3 checkpoints.
- `just fmt` and `just lint` format and lint with ruff.
- DINOv3 weights were converted from Meta's PyTorch release to Equinox with `uv run --with torch src/btx/modeling/dinov3.py --dinov3-ckpt <file.pth> --dump-to <dir>`.

## Citation

TODO: BibTeX for the software release (DOI from Zenodo). Please also cite DINOv3 (Simeoni et al., 2025) and the Hawaii-beetles and 2018-NEON-beetles datasets.

## License

TODO: code license. The released checkpoints contain Meta's DINOv3 weights and are subject to the DINOv3 License.

## Acknowledgements

This work was supported by the [Imageomics Institute](https://imageomics.org), which is funded by the US National Science Foundation's Harnessing the Data Revolution (HDR) program under [Award #2118240](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2118240) (Imageomics: A New Frontier of Biological Information Powered by Knowledge-Guided Machine Learning). Any opinions, findings and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the National Science Foundation. Computing resources were provided by the Ohio Supercomputer Center.

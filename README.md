# Beetle Traits

Measure ground beetle (Carabidae) elytra length and width from NEON Biorepository tray images.

A frozen DINOv3 vision transformer with a small heatmap head finds the two endpoints of the elytra length line and the elytra width line on a crop of one beetle. A second, smaller model of the same design finds the ends of each tray's 1 cm scale bar, which converts pixel lengths to centimeters. We used the two models to measure every ground beetle in the NEON Biorepository tray images (63,927 beetles after quality review), with 2.29% mean (1.65% median) error on elytra length for held-out specimens.

- **Models:** TODO: `https://huggingface.co/imageomics/beetle-elytra-length-predictor` (placeholder; see `model_card.md`)
- **Paper:** TODO
- **Final measurements:** `docs/experiments/019-full-measurements/results/beetle_lengths_cm_clean.csv` (TODO: move to the published dataset)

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

The first run downloads the released checkpoint from Hugging Face (TODO: repo not public yet). Pass `--ckpt-fpath` to use a local checkpoint instead.

Divide a beetle's `length_px` and `width_px` by the `px_per_cm` of its tray to get centimeters.

### What your images need to look like

The models were trained only on NEON Biorepository / CarabidImaging tray photographs, so inputs should match that setting:

- **Beetle crops:** one pinned ground beetle per image, photographed from above (dorsal view) on a plain tray background, with the whole beetle in frame. Any size and any orientation; each crop is resized to 256 x 256 without keeping its aspect ratio, so very elongated crops are squashed.
- **Scale-bar crops:** a tight crop around a scale bar that spans exactly 1 cm. The model assumes the bar's pixel length is the pixels-per-centimeter of the tray.
- **Formats:** png, jpg or tif. `measure.py` searches the folder recursively.
- **Same scale:** a beetle crop and its tray's scale-bar crop must come from the same image at the same resolution, since `px_per_cm` is in the tray image's pixels.

Not suitable: field photos, live beetles, specimens in vials, whole tray images, non-carabid beetles. See the model card for known limitations.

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

## How the pieces fit together

```
                 Hawaii-beetles (HF)        2018-NEON-beetles (HF)       NEON BioRepo tray images
                        |                            |                    (CarabidImaging, on OSC; TODO: HF)
          btx.scripts.download + format_hawaii       |                              |
                        |          btx.scripts.download + format_beetlepalooza     |
                        |                            |           TORAS annotations -> btx.scripts.format_biorepo
                        v                            v                              v
                  +------------------------------------------------------------------------+
                  |  launch.py train   (frozen DINOv3 + heatmap head)                       |
                  +------------------------------------------------------------------------+
                        |                                              ^
                        v                                              |  new annotations
         launch.py inference (unlabeled pool) -> launch.py rank -> annotate 50 trays in TORAS
                        |                        (active learning, 2 rounds)
                        v
             released elytra model (exp 014, zl0jp66x)

  scale bars:  detect_scalebar_bboxes -> make_scalebar_clips -> train_scalebar.py -> scale-bar model (exp 013, u39iaei2)
                                                                     |
  final run:   format_unlabeled_biorepo (all crops) -> launch.py inference (exp 019) + scalebar inference (exp 018)
                                                     -> 019/convert_to_cm.py -> beetle_lengths_cm_clean.csv
```

## Where each result comes from

| result | value | produced by |
|---|---|---|
| released elytra model | `zl0jp66x` | `docs/experiments/014-include-spread-elytra/sweeps/train.py` |
| released scale-bar model | `u39iaei2` | `docs/experiments/013-scalebar-training/sweeps/train.py` |
| elytra length error, base annotations only | 2.92% mean | exp 020-redoing-active-learning-runs, run `95o81a04` |
| ... after active-learning round 1 | 2.55% mean | exp 020-redoing-active-learning-runs, run `9cq18h6m` |
| ... after round 2 (released model) | 2.29% mean, 1.65% median | `zl0jp66x`; 2.28% on the fixed 656-beetle validation split used by the 020 runs (`020-beetlepalooza-ablation/results/exp014-vitb_zl0jp66x.parquet`) |
| elytra width error | 1.78% mean, 1.23% median | `zl0jp66x` |
| scale-bar length error | 0.544% | TODO: no script in the repo computes this |
| BeetlePalooza ablation | | `docs/experiments/020-beetlepalooza-ablation/analyze.py` |
| px per cm for every tray | 3,597 trays | `docs/experiments/018-scalebar-recrop/` (`sweeps/infer_crops.py`, then `merge_px_per_cm.py`) |
| final measurements | 63,927 beetles | `docs/experiments/019-full-measurements/` (`sweeps/inference.py`, `sweeps/inference_recrop.py`, then `convert_to_cm.py`) |

The three error rows come from runs with the same recipe (ViT-B/16, 60k steps, learning rate 0.01) that differ only in which BioRepo annotations they saw. `zl0jp66x` was trained before the train/val split was made deterministic, so its validation numbers may include a few specimens from its own training trays.

## Reproducing the paper

Paths in the experiment configs point at copies of every input under `/fs/ess/PAS2136/cain429/beetles/` on the Ohio Supercomputer Center. Outside OSC, the NEON BioRepo images and annotations are not yet public (TODO: Hugging Face dataset), so steps 1c onward cannot be rerun yet.

1. **Data**
   1. `uv run python -m btx.scripts.download --dataset hawaii`, then `btx.scripts.format_hawaii`. The output is committed as `data/hawaii-formatted/annotations.json`.
   2. `uv run python -m btx.scripts.download --dataset beetlepalooza`, then `btx.scripts.format_beetlepalooza`. Output committed as `data/beetlepalooza-formatted/annotations.json`.
   3. BioRepo: `btx.scripts.format_biorepo` turns TORAS exports into annotation files. Its docstring lists the exact inputs for the base set and both active-learning rounds.
2. **Elytra model:** `uv run launch.py train --sweep docs/experiments/014-include-spread-elytra/sweeps/train.py --slurm-acct ... --slurm-partition ...`
3. **Scale-bar model:** build training clips with `btx.scripts.detect_scalebar_bboxes` and `btx.scripts.make_scalebar_clips`, then `uv run python train_scalebar.py --sweep docs/experiments/013-scalebar-training/sweeps/train.py`.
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
| `docs/experiments/NNN-name/` | one folder per experiment: sweep configs, analysis notebooks (marimo), results |
| `data/` | formatted Hawaii and BeetlePalooza annotations |
| `tests/` | unit and integration tests |

## Development

- `just test` runs fast unit tests; `just test-all` also runs slow integration tests (end-to-end train then infer, real ViT checkpoints). The `.env` file sets `DINOV3_JAX_CKPTS` and `DINOV3_PT_CKPTS` so the tests can find DINOv3 checkpoints.
- `just fmt` and `just lint` format and lint with ruff.
- DINOv3 weights were converted from Meta's PyTorch release to Equinox with `uv run --with torch src/btx/modeling/dinov3.py --dinov3-ckpt <file.pth> --dump-to <dir>`.

## Citation

TODO: BibTeX for the paper and the software release (DOI from Zenodo). Please also cite DINOv3 (Simeoni et al., 2025) and the Hawaii-beetles and 2018-NEON-beetles datasets.

## License

TODO: code license. The released checkpoints contain Meta's DINOv3 weights and are subject to the DINOv3 License.

## Acknowledgements

This work was supported by the [Imageomics Institute](https://imageomics.org), which is funded by the US National Science Foundation's Harnessing the Data Revolution (HDR) program under [Award #2118240](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2118240) (Imageomics: A New Frontier of Biological Information Powered by Knowledge-Guided Machine Learning). Any opinions, findings and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the National Science Foundation. Computing resources were provided by the Ohio Supercomputer Center.

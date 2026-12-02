---
# TODO: confirm with the Imageomics Senior Data Scientist. Both checkpoints contain Meta's DINOv3 weights, which can only be redistributed under the DINOv3 License (section 1.b.i), so this assumes the full checkpoints are released under it, with a copy in LICENSE.md.
license: other
license_name: dinov3-license
license_link: LICENSE.md
base_model:
- facebook/dinov3-vitb16-pretrain-lvd1689m
- facebook/dinov3-vits16-pretrain-lvd1689m
language:
- en
tags:
- biology
- CV
- images
- animals
- ground beetles
- carabidae
- keypoint-estimation
- landmark-localization
- morphological-traits
- jax
- equinox
datasets:
- imageomics/Hawaii-beetles
- imageomics/2018-NEON-beetles
metrics:
- mean relative error (%)
model_description: Frozen DINOv3 ViT backbones with deconvolutional heatmap heads that measure ground beetle (Carabidae) elytra length and width from NEON Biorepository tray images, plus a companion scale-bar model that converts pixel measurements to centimeters.
---

# Model Card for beetle-elytra-measurement-predictor

beetle-elytra-measurement-predictor provides elytra length and width measurements of individual ground beetles (Carabidae) from NEON Biorepository tray images. The repository holds two checkpoints that together form one measurement pipeline:

| file | role | backbone | input | output |
|---|---|---|---|---|
| `elytra-keypoints.eqx` (run `zl0jp66x`) | elytra landmark model | DINOv3 ViT-B/16, frozen | 256 x 256 crop of one beetle | endpoints of the elytra length and width lines (pixels) |
| `scalebar.eqx` (run `u39iaei2`) | scale-bar model | DINOv3 ViT-S/16, frozen | 512 x 512 crop around the tray's scale bar | endpoints of the 1 cm scale bar (pixels), i.e. `px_per_cm` |

An elytra measurement in centimeters is the predicted line length in pixels divided by the tray's `px_per_cm`.

![Predicted elytra length (yellow) and width (cyan) on six randomly chosen NEON Biorepository beetles](example-predictions.png)

*The elytra model on six randomly chosen beetles from the NEON Biorepository collection; length in yellow, width in cyan.*

## Model Details

### Model Description

elytra-keypoints.eqx measures elytra length and width for every ground beetle in the NEON Biorepository tray images, about 64,000 specimens, of which only a small fraction had been measured by hand. Given a crop of a single beetle, it predicts the two endpoints of the elytra length line and the two endpoints of the width line. The distance between each pair of endpoints is the trait measurement in pixels.

The scale-bar model is a secondary model. It exists only to convert those pixel measurements to centimeters for trays that have no hand-annotated scale bar. Given a crop around a tray's 1 cm scale bar, it predicts the bar's two endpoints, and their distance gives that tray's pixels per centimeter.

Both models use the same architecture, in the style of ViTPose: a frozen DINOv3 backbone followed by a small trained heatmap head. The head predicts one heatmap per endpoint, and each heatmap is decoded to a pixel coordinate.

- **Developed by:** Nathan Cain and Sam Stevens
- **Model type:** Keypoint / landmark localization (heatmap regression) on a frozen vision transformer
- **License:** [DINOv3 License](LICENSE.md). The checkpoints contain Meta's DINOv3 backbone weights, which may only be redistributed under that license.
- **Fine-tuned from model:** DINOv3 ViT-B/16 (elytra model) and DINOv3 ViT-S/16 (scale-bar model). The backbones are frozen; only the decoder heads were trained.

### Model Sources

- **Repository:** https://github.com/samuelstevens/beetle-traits
- **Model:** https://huggingface.co/imageomics/beetle-elytra-measurement-predictor

## Uses

These models are intended to measure elytra length and width of ground beetles in images taken in the museum-tray style: pinned specimens photographed from above on a tray with a 1 cm scale bar. They were built to measure every ground beetle in the NEON Biorepository tray images.

### Direct Use

- Predicting elytra length and width, in pixels, from single-beetle crops of tray images taken under the same imaging protocol.
- Converting those predictions to centimeters with the scale-bar model, given a crop around the tray's 1 cm scale bar.
- Using the heatmap entropy, which inference also outputs, as a per-specimen uncertainty score for flagging predictions to review.

### Out-of-Scope Use

This model may not provide reliable predictions for:

- ground beetles in a setting other than museum tray collections (e.g. field photos, live animals, ethanol-preserved specimens in vials)
- images with heavy imaging artifacts, such as unusual lighting, a different beetle pose, or poor focus
- whole tray images. The elytra model expects one beetle per crop, and the scale-bar model expects a tight crop around the scale bar, not a full tray.
- scale bars that do not span exactly 1 cm. The conversion assumes the bar's pixel length is `px_per_cm`.

## Bias, Risks, and Limitations

- **Errors are long-tailed.** Median error is well below the mean, and a minority of specimens have much larger errors. Report both statistics when using these measurements.
- **Scale-bar error propagates to every beetle in a tray.** Each centimeter value inherits the error of its tray's `px_per_cm`. For unannotated trays the scale bar is model-predicted, with 0.544% mean bar-length error (up to 1.58%) on the 15 validation clips.
- **Taxonomic coverage is uneven.** Training data are dominated by BeetlePalooza (about 84% of samples; length supervision only) and by a few genera. Many species in the NEON Biorepository have few or no training examples, and errors are higher on species not seen in training.

### Recommendations

Use these models only on images taken under the NEON Biorepository / CarabidImaging tray protocol, and spot-check a sample of predictions visually (overlay the predicted lines) before relying on them for a new collection. Use the heatmap entropy output to prioritize specimens for manual review. For downstream ecological analyses, propagate or at least acknowledge the per-tray scale uncertainty.

## How to Get Started with the Model

The checkpoints are [Equinox](https://github.com/patrick-kidger/equinox) `.eqx` files. Each holds a one-line JSON header (model and objective config) followed by the serialized weights, including the frozen backbone. Loading them requires the `btx` package from the project repository.

```sh
git clone https://github.com/samuelstevens/beetle-traits
cd beetle-traits
uv sync   # Python 3.12; JAX with CUDA 12
```

The released checkpoints are self-contained: no separate DINOv3 download is needed. `measure.py` downloads the checkpoint from this repository on first use; pass `--ckpt-fpath` to use a local file instead.

`measure.py` runs a checkpoint over a folder of images (searched recursively) and writes one CSV row per image:

```sh
# Single-beetle crops -> length_px, width_px, line endpoints, mean_entropy
uv run measure.py --imgs-dpath beetle_crops/ --out-fpath lengths.csv

# Scale-bar crops -> px_per_cm, bar endpoints
uv run measure.py --kind scalebar --imgs-dpath scalebar_crops/ --out-fpath px_per_cm.csv
```

Coordinates are in each input image's own pixels. Divide a beetle's `length_px` and `width_px` by the `px_per_cm` of the tray it came from to get centimeters. Joining beetles to trays depends on how your crops are named, so the script leaves it to you. `mean_entropy` measures heatmap uncertainty: higher means less certain, and it's useful for picking predictions to review by hand.

### Input requirements

- **Beetle crops:** one pinned ground beetle per image, photographed from above on a plain tray background, whole beetle in frame. Any size and orientation; crops are resized to 256 x 256 without keeping the aspect ratio.
- **Scale-bar crops:** a tight crop around a scale bar spanning exactly 1 cm, from the same tray image and at the same resolution as that tray's beetle crops.
- **Formats:** png, jpg or tif.
- **Getting crops:** the models do not find beetles in a tray photo. The training crops and scale-bar crops came from the workflow in East et al. (2026), "From collection trays to AI-ready data", Biodiversity Data Journal 14: e213516 (https://doi.org/10.3897/BDJ.14.e213516); code at https://github.com/Imageomics/CarabidImaging.

The GitHub README describes the output columns in full.

To load a checkpoint directly in Python:

```python
import btx.modeling
model, model_cfg, objective_cfg = btx.modeling.load_ckpt("elytra-keypoints.eqx")
```

For batched inference over a dataset (with per-specimen entropy and CLS embeddings saved to Parquet), see `inference.py` and `src/btx/scalebar_infer.py` in the repository. The sweeps that produced the full-collection measurements are in `docs/experiments/019-full-measurements/sweeps/` and `docs/experiments/018-scalebar-recrop/sweeps/`.

**Retraining** uses the recipes in the repository's `configs/` folder and needs the pretrained DINOv3 backbones, which you must request and download from Meta yourself (https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) and convert to Equinox. The NEON BioRepo training images are not public yet. See "Retraining" in the GitHub README for the full steps.

## Training Details

### Training Data

| dataset | split | beetles | trays | species | genera | traits supervised |
|---|---|---|---|---|---|---|
| NEON Biorepository (base annotations) | train | 132 | 4 | 4 | 4 | length + width |
| NEON Biorepository (base annotations) | val | 656 | 72 | 74 | 48 | length + width |
| NEON Biorepository (active learning, rounds 1 + 2) | train | 923 | 70 | 63 | 34 | length + width |
| [Hawaii-beetles](https://huggingface.co/datasets/imageomics/Hawaii-beetles) | train | 1,030 | 355 | 6 | 2 | length + width |
| [Hawaii-beetles](https://huggingface.co/datasets/imageomics/Hawaii-beetles) | val | 135 | 54 | 14 | 4 | length + width |
| [2018-NEON-beetles](https://huggingface.co/datasets/imageomics/2018-NEON-beetles) (BeetlePalooza) | train | 10,777 | 574 | 83 | 34 | length only |

NEON Biorepository annotations were collected in the Toronto Annotation Suite (TORAS) on whole tray images. Elytra length runs from the top of the scutellum to the bottom of the elytra. For specimens with spread elytra, it is measured along the left elytron and width spans the outer edges of both. The splits are tray-aware: all beetles from one tray go to the same split, so tray-specific properties such as lighting cannot leak into validation. Species with only one tray go entirely to validation; for other species, one tray is held out.

The active-learning annotations come from two rounds. In each round, the current model ran over all unannotated specimens, and 50 trays were chosen for annotation, prioritizing specimens with high heatmap entropy (uncertainty) while spreading picks across K-means clusters (k = 73) of the CLS embeddings. The rounds added 324 and 617 annotations. BeetlePalooza width annotations are unreliable, so width loss is masked out for that dataset, and it is filtered to a single annotator.

The scale-bar model was trained on 58 annotated scale bars and validated on 15. Each is a crop around the bar, taken from NEON Biorepository tray images.

Counts are the beetles the training code loads from the final annotation files, after dropping annotations with malformed measurements (the active-learning file holds 941 annotations from 71 trays; 923 from 70 trays remain), using the deterministic tray-level split that the current code draws. The released elytra model was trained before that split was made deterministic, so its own split differed slightly (for example 676 rather than 656 BioRepo validation beetles).

### Training Procedure

#### Preprocessing

Crops are resized to 256 x 256 (512 x 512 for the scale-bar model) with bilinear interpolation, without preserving the aspect ratio, and normalized with ImageNet mean and standard deviation. During training, augmentation includes a random horizontal and vertical flip (p = 0.5 each), a random rotation by a uniform 0-360 degree angle (p = 0.75), and color jitter (brightness, contrast and saturation +/-20%, hue +/-10%). Each spatial augmentation is tracked as an affine matrix, so predictions are mapped back to original-image coordinates before any metric is computed. Validation and inference use only resize and normalization.

Ground-truth endpoints are rendered as 2-D Gaussians on the heatmap grid (sigma = 1 heatmap pixel for the elytra model, 2 for the scale-bar model). The loss is per-channel spatial softmax cross-entropy, invariant to the order of the two endpoints of each line.

#### Training Hyperparameters

| | elytra model (`zl0jp66x`) | scale-bar model (`u39iaei2`) |
|---|---|---|
| backbone | DINOv3 ViT-B/16, frozen | DINOv3 ViT-S/16, frozen |
| input / heatmap size | 256 / 64 | 512 / 128 |
| trainable parameters (decoder) | 3,671,684 | 2,098,820 |
| optimizer | AdamW, weight decay 0.05 | AdamW, weight decay 0.05 |
| learning rate | 1e-2 | 1e-3 |
| schedule | warmup-stable-decay (3,000 warmup, 6,000 decay) | warmup-stable-decay (1,000 warmup, 1,000 decay) |
| steps | 60,000 | 5,000 |
| batch size | 256 | 32 |
| seed | 17 | 17 |

- **Training regime:** fp32

#### Speeds, Sizes, Times

| | elytra model | scale-bar model |
|---|---|---|
| checkpoint size | 386 MB | 102 MB |
| training time | about 8.5 h | about 24 min |
| trained | 2026-04-21 | 2026-04-09 |

## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

The elytra model is evaluated on the held-out NEON Biorepository validation trays (594 specimens in this run's validation draw at training time; 656 in the fixed split used to compare annotation rounds), which do not share trays with the training data. The scale-bar model is evaluated on 15 held-out scale bars.

#### Factors

Errors vary by genus and are higher for species not seen in training (see Bias, Risks, and Limitations).

#### Metrics

Relative error of the measured trait, in percent:

```
length error % = |predicted_length_cm - ground_truth_length_cm| / ground_truth_length_cm * 100
```

We report the mean and the median because the error distribution is long-tailed.

### Results

| model | trait | mean error | median error |
|---|---|---|---|
| elytra model | elytra length | 2.29% | 1.65% |
| elytra model | elytra width | 1.78% | 1.23% |
| scale-bar model | scale-bar length | 0.544% | 0.544% |

Effect of the active-learning annotations on elytra length error:

| annotations | mean length error |
|---|---|
| base annotations | 2.92% |
| after round 1 | 2.55% |
| after round 2 | 2.29% |

All three runs use the same recipe (ViT-B/16, 60,000 steps, learning rate 0.01) and differ only in which BioRepo annotations they saw, evaluated on the same 656-specimen validation split (the released model scores 2.28% on it). Two caveats: there is no random-selection control, so the gain cannot be attributed to active learning rather than to having more annotations; and the released model was trained before the split was made deterministic, so a few of these validation specimens may have been in its training trays.

#### Summary

On held-out NEON Biorepository trays, the elytra model measures elytra length to within 2.29% on average (1.65% median), and the scale-bar model recovers the 1 cm scale to within 0.544% on average (`docs/experiments/013-scalebar-training/eval_length_error.py`).

## Environmental Impact

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://doi.org/10.48550/arXiv.1910.09700).

- **Hardware Type:** NVIDIA A100 (PCIe, 40 GB)
- **Hours used:** about 9 GPU-hours for the two released checkpoints (excluding hyperparameter sweeps and earlier active-learning rounds)
- **Cloud Provider:** None (on-premises, Ohio Supercomputer Center)
- **Compute Region:** Ohio, USA
- **Carbon Emitted:** about 1.1 kg CO2eq (estimate: about 8.9 GPU-hours at the A100 PCIe's 250 W rated power is about 2.2 kWh, at roughly 0.5 kg CO2eq/kWh for the Ohio grid, EPA eGRID subregion RFC West; GPU power only, released runs only)

## Technical Specifications

### Model Architecture and Objective

Frozen DINOv3 ViT (patch size 16) -> patch tokens reshaped to a D x 16 x 16 map -> two ConvTranspose2d(k=4, s=2) + GroupNorm(32) + ReLU blocks (256, 128 channels) -> 1x1 Conv2d to 4 heatmaps. Heatmap channels are ordered `[width_p0, width_p1, length_p0, length_p1]`. The scale-bar model reuses the same 4-channel head and supervises only the first pair, so its last two channels are unused. Objective: per-channel spatial softmax cross-entropy against Gaussian targets with UDP coordinate encoding. Decoding uses a spatial soft-argmax.

### Compute Infrastructure

#### Hardware

Training used one NVIDIA A100 40 GB GPU per run on OSC Ascend. Inference fits on any CUDA GPU with a few GB of memory, and also runs (slowly) on CPU.

#### Software

Python 3.12, JAX (CUDA 12), Equinox, Optax, and Grain, with dependencies managed by `uv` (see `pyproject.toml` and `uv.lock` in the repository).

## Citation

TODO: add the DOI once generated.

```
@software{TODO,
  author = {Cain, Nathan and Stevens, Samuel},
  title = {beetle-elytra-measurement-predictor},
  year = {2026},
  doi = {TODO},
  url = {https://huggingface.co/imageomics/beetle-elytra-measurement-predictor}
}
```

Please also cite DINOv3 (Simeoni et al., 2025, https://doi.org/10.48550/arXiv.2508.10104) and the training datasets: Hawaii-beetles (doi:10.57967/hf/7272) and 2018-NEON-beetles (doi:10.57967/hf/6890).

## Acknowledgements

This work was supported by the [Imageomics Institute](https://imageomics.org), which is funded by the US National Science Foundation's Harnessing the Data Revolution (HDR) program under [Award #2118240](https://www.nsf.gov/awardsearch/showAward?AWD_ID=2118240) (Imageomics: A New Frontier of Biological Information Powered by Knowledge-Guided Machine Learning). Any opinions, findings and conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the National Science Foundation.

Computing resources were provided by the Ohio Supercomputer Center.

## Model Card Authors

Nathan Cain and Sam Stevens

## Model Card Contact

cain.429@osu.edu

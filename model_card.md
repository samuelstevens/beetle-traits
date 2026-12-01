---
license: other # TODO: pick with PI/co-authors. Both checkpoints contain DINOv3 backbone weights, which are under Meta's DINOv3 License; the license chosen here must be compatible with it.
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

# Model Card for beetle-elytra-length-predictor

beetle-elytra-length-predictor provides elytra length and width measurements of individual ground beetles (Carabidae) from NEON Biorepository tray images. The repository holds two checkpoints that together form one measurement pipeline:

| file | role | backbone | input | output |
|---|---|---|---|---|
| `elytra-keypoints.eqx` (run `zl0jp66x`) | elytra landmark model | DINOv3 ViT-B/16, frozen | 256 x 256 crop of one beetle | endpoints of the elytra length and width lines (pixels) |
| `scalebar.eqx` (run `u39iaei2`) | scale-bar model | DINOv3 ViT-S/16, frozen | 512 x 512 crop around the tray's scale bar | endpoints of the 1 cm scale bar (pixels), i.e. `px_per_cm` |

An elytra measurement in centimeters is the predicted line length in pixels divided by the tray's `px_per_cm`.

TODO: add figure of predicted length/width lines over example crops (e.g. `docs/experiments/019-full-measurements/results/beetle_predictions_5.png`).

## Model Details

### Model Description

The elytra model is the main model. We built it to measure elytra length and width for every ground beetle in the NEON Biorepository tray images, about 64,000 specimens, of which only a small fraction had been measured by hand. Given a crop of a single beetle, it predicts the two endpoints of the elytra length line and the two endpoints of the width line. The distance between each pair of endpoints is the trait measurement in pixels.

The scale-bar model is a secondary model. It exists only to convert those pixel measurements to centimeters for trays that have no hand-annotated scale bar. Given a crop around a tray's 1 cm scale bar, it predicts the bar's two endpoints, and their distance gives that tray's pixels per centimeter.

Both models use the same architecture, in the style of ViTPose: a frozen DINOv3 backbone followed by a small trained heatmap head. The head predicts one heatmap per endpoint, and each heatmap is decoded to a pixel coordinate.

- **Developed by:** Nathan Cain and Sam Stevens
- **Model type:** Keypoint / landmark localization (heatmap regression) on a frozen vision transformer
- **License:** TODO (see note in metadata)
- **Fine-tuned from model:** DINOv3 ViT-B/16 (elytra model) and DINOv3 ViT-S/16 (scale-bar model). The backbones are frozen; only the decoder heads were trained.

### Model Sources

- **Repository:** https://github.com/samuelstevens/beetle-traits
- **Paper:** TODO (link once available)

## Uses

These models are intended to measure elytra length and width of ground beetles in images taken in the museum-tray style: pinned specimens photographed from above on a tray with a 1 cm scale bar. They were built to produce the trait measurements analyzed in the associated paper; we release them mainly so those measurements can be reproduced and audited.

### Direct Use

- Predicting elytra length and width, in pixels, from single-beetle crops of tray images taken under the same imaging protocol.
- Converting those predictions to centimeters with the scale-bar model, given a crop around the tray's 1 cm scale bar.
- Using the heatmap entropy, which inference also outputs, as a per-specimen uncertainty score for flagging predictions to review.

### Out-of-Scope Use

This model may not provide reliable predictions for:

- ground beetles in a setting other than museum tray collections (e.g. field photos, live animals, ethanol-preserved specimens in vials)
- non ground beetles
- images with heavy imaging artifacts, such as unusual lighting, a different beetle pose, or poor focus
- whole tray images. The elytra model expects one beetle per crop, and the scale-bar model expects a tight crop around the scale bar, not a full tray.
- scale bars that do not span exactly 1 cm. The conversion assumes the bar's pixel length is `px_per_cm`.
- other traits or body parts. The output heatmaps encode only the two elytra lines.

## Bias, Risks, and Limitations

- **Errors are long-tailed.** Median error is well below the mean, and a minority of specimens have much larger errors. Report both statistics when using these measurements.
- **Scale-bar error propagates to every beetle in a tray.** Each centimeter value inherits the error of its tray's `px_per_cm`. For unannotated trays the scale bar is model-predicted, with about 0.55-0.61% error.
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

Download an DINOv3 Equinox checkpoint.

Measuring one beetle crop:

```python
import jax, numpy as np
from PIL import Image
import btx.modeling, btx.objectives.heatmap as hm

MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

def load(fpath, size):
    im = Image.open(fpath).convert("RGB")
    arr = np.asarray(im.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    return (arr / 255.0 - MEAN) / STD, im.size  # resize ignores aspect ratio, as in training

def predict(model, obj_cfg, fpath):
    x, (w, h) = load(fpath, obj_cfg.image_size)
    pts = np.asarray(hm.heatmaps_to_coords(model(jax.numpy.asarray(x, dtype=jax.numpy.float32)), cfg=obj_cfg))
    return pts * np.array([w / obj_cfg.image_size, h / obj_cfg.image_size])  # [line, endpoint, (x, y)] in original pixels

elytra, _, elytra_cfg = btx.modeling.load_ckpt("elytra-keypoints.eqx")
scalebar, _, scalebar_cfg = btx.modeling.load_ckpt("scalebar.eqx")

beetle = predict(elytra, elytra_cfg, "beetle_crop.png")    # line 0 = width, line 1 = length
bar = predict(scalebar, scalebar_cfg, "scalebar_crop.png")  # line 0 = scale bar; line 1 is unused
px_per_cm = np.linalg.norm(bar[0, 1] - bar[0, 0])
width_cm, length_cm = np.linalg.norm(beetle[:, 1] - beetle[:, 0], axis=-1) / px_per_cm
```

For batched inference over a dataset (with per-specimen entropy and CLS embeddings saved to Parquet), see `inference.py` and `src/btx/scalebar_infer.py` in the repository. The sweeps that produced the paper's measurements are in `docs/experiments/019-full-measurements/sweeps/` and `docs/experiments/018-scalebar-recrop/sweeps/`.

## Training Details

### Training Data

| dataset | split | beetles | trays | species | genera | traits supervised |
|---|---|---|---|---|---|---|
| NEON Biorepository (base annotations) | train | 112 | 4 | 4 | 4 | length + width |
| NEON Biorepository (base annotations) | val | 676 | 72 | 74 | 48 | length + width |
| NEON Biorepository (active learning, rounds 1 + 2) | train | 941 | TODO | 64 | 35 | length + width |
| [Hawaii-beetles](https://huggingface.co/datasets/imageomics/Hawaii-beetles) | train | 1,029 | 354 | 6 | 2 | length + width |
| [Hawaii-beetles](https://huggingface.co/datasets/imageomics/Hawaii-beetles) | val | 136 | 55 | 14 | 4 | length + width |
| [2018-NEON-beetles](https://huggingface.co/datasets/imageomics/2018-NEON-beetles) (BeetlePalooza) | train | 10,777 | 574 | 83 | 34 | length only |

NEON Biorepository annotations were collected in the Toronto Annotation Suite (TORAS) on whole tray images. Elytra length runs from the top of the scutellum to the bottom of the elytra. For specimens with spread elytra, it is measured along the left elytron and width spans the outer edges of both. The splits are tray-aware: all beetles from one tray go to the same split, so tray-specific properties such as lighting cannot leak into validation. Species with only one tray go entirely to validation; for other species, one tray is held out.

The active-learning annotations come from two rounds. In each round, the current model ran over all unannotated specimens, and 50 trays were chosen for annotation, prioritizing specimens with high heatmap entropy (uncertainty) while spreading picks across K-means clusters (k = 73) of the CLS embeddings. The rounds added 324 and 617 annotations. BeetlePalooza width annotations are unreliable, so width loss is masked out for that dataset, and it is filtered to a single annotator.

The scale-bar model was trained on 58 annotated scale bars and validated on 15. Each is a crop around the bar, taken from NEON Biorepository tray images.

TODO: fill in the active-learning tray count, and check all counts against the frozen annotation files the paper uses.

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

The elytra model is evaluated on the held-out NEON Biorepository validation trays (594 specimens in this run's validation draw), which do not share trays with the training data. The scale-bar model is evaluated on 15 held-out scale bars.

#### Factors

The paper's analyses also break errors down by genus and by whether a species appeared in training.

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
| scale-bar model | scale-bar length | 0.544% | TODO |

Effect of the active-learning annotations on elytra length error:

| annotations | mean length error |
|---|---|
| base annotations | 2.92% |
| after round 1 | 2.55% |
| after round 2 | 2.29% |

These runs also differ in learning rate, schedule, and number of training steps, so they are not a controlled ablation, and the improvement cannot be attributed to active learning rather than to the extra annotations.

#### Summary

On held-out NEON Biorepository trays, the elytra model measures elytra length to within 2.29% on average (1.65% median), and the scale-bar model recovers the 1 cm scale to within about 0.5%.

## Environmental Impact

Carbon emissions can be estimated using the [Machine Learning Impact calculator](https://mlco2.github.io/impact#compute) presented in [Lacoste et al. (2019)](https://doi.org/10.48550/arXiv.1910.09700).

- **Hardware Type:** NVIDIA A100 (PCIe, 40 GB)
- **Hours used:** about 9 GPU-hours for the two released checkpoints (excluding hyperparameter sweeps and earlier active-learning rounds)
- **Cloud Provider:** None (on-premises, Ohio Supercomputer Center)
- **Compute Region:** Ohio, USA
- **Carbon Emitted:** TODO

## Technical Specifications

### Model Architecture and Objective

Frozen DINOv3 ViT (patch size 16) -> patch tokens reshaped to a D x 16 x 16 map -> two ConvTranspose2d(k=4, s=2) + GroupNorm(32) + ReLU blocks (256, 128 channels) -> 1x1 Conv2d to 4 heatmaps. Heatmap channels are ordered `[width_p0, width_p1, length_p0, length_p1]`. The scale-bar model reuses the same 4-channel head and supervises only the first pair, so its last two channels are unused. Objective: per-channel spatial softmax cross-entropy against Gaussian targets with UDP coordinate encoding. Decoding uses a spatial soft-argmax.

### Compute Infrastructure

#### Hardware

Training used one NVIDIA A100 40 GB GPU per run on OSC Ascend. Inference fits on any CUDA GPU with a few GB of memory, and also runs (slowly) on CPU.

#### Software

Python 3.12, JAX (CUDA 12), Equinox, Optax, and Grain, with dependencies managed by `uv` (see `pyproject.toml` and `uv.lock` in the repository).

## Citation

TODO: add BibTeX for the paper and for this model (with DOI once generated).

```
@software{TODO,
  author = {Cain, Nathan and Stevens, Samuel},
  title = {beetle-elytra-length-predictor},
  year = {2026},
  doi = {TODO},
  url = {https://huggingface.co/imageomics/TODO}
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

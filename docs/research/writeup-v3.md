# Automated elytra measurement from museum tray images

## Overview

Elytra length is a standard body-size proxy in carabid ecology, and measuring it by hand is the bottleneck that keeps large imaged collections out of comparative analyses. We built a model that measures it automatically from museum tray photographs of ground beetles (Carabidae) held in the NEON biorepository. Given a cropped image of one pinned specimen, the model locates the two ends of the elytra; the trait value is the distance between them, converted from pixels to centimeters using a scale bar photographed alongside the specimens.

The model pairs a frozen pretrained vision backbone (DINOv3) with a small decoder that we train to localize landmarks, following the heatmap approach standard in human pose estimation. We report accuracy as relative error:

```
percent error = |predicted_length_cm - true_length_cm| / true_length_cm * 100
```

Three sources supply training data: two existing datasets of tray-imaged beetles with elytra measurements, plus new annotations we collected on the biorepository specimens themselves. We ran two rounds of active learning to decide which specimens were most worth annotating next, and we trained a second model to read scale bars, which is what lets us convert pixel predictions to centimeters on trays no one has annotated.

Our best model reaches **2.26% mean relative error** (1.64% median) on held-out biorepository specimens. Measurements become ecologically useful at roughly 0.3% relative error, so the model sits about 8x above that target. We present it as a strong baseline, not a solved problem.

## Data

| dataset | specimens used | traits supervised | role |
|---|---|---|---|
| BeetlePalooza (2018 NEON) | ~10,800 | length only | training only |
| Hawaii beetles | ~1,040 train / ~130 val | length and width | training, monitored in validation |
| NEON biorepository | ~1,000 train / ~600 val | length and width | training and reported evaluation |

All three datasets photograph pinned specimens laid out together on trays, and we crop individual beetles out of each tray image. BeetlePalooza's elytra-width annotations are documented as unreliable, so we exclude width from its training signal; we also restrict it to a single annotator and to exactly two measurements per individual, which removes between-annotator variation.

Two properties of this mixture deserve stating plainly. We mix datasets in proportion to their size, so BeetlePalooza supplies roughly 84% of all training samples while supervising length alone. And we report results on biorepository validation specimens only. The model therefore trains overwhelmingly on one collection and is scored on another.

**Splitting.** Every beetle from a given tray goes entirely to training or entirely to validation, never split across the two. Beetles in one tray share species, lighting, camera distance, and scale, so splitting within a tray would let the model score well on validation specimens that are near-duplicates of ones it trained on. Species represented by a single tray go entirely to validation; species with more have exactly one tray held out. This grouped, leave-one-tray-out split is what makes the validation number a measure of generalization to unseen trays rather than a measure of memorization.

## Annotation

We uploaded whole tray images to the Toronto Annotation Suite (TORAS), where an annotator drew the elytra length, the elytra width, and the scale bar for every specimen. Elytra length runs from the top of the scutellum to the posterior tip of the elytra. When a specimen has its wings spread, we measure length along the left wing and record width as a three-segment polyline whose outer two points span the separated wings.

Annotators worked through each tray left to right and top to bottom, and annotated the scale bar last. That fixed order is what lets us map annotations back onto individual specimen crops programmatically, with no manual matching step. Before active learning we held 804 annotations across 78 trays and 76 species.

## The model

### What it does, in plain terms

The model reads one cropped photograph of one specimen and returns four points: the two ends of the length line and the two ends of the width line. It gets there in three steps.

**First, it describes the image.** DINOv3 is a vision model pretrained on a very large collection of photographs with no labels attached. It does not read the crop pixel by pixel. It divides the crop into a grid of 16-by-16-pixel tiles and produces a numerical description of each tile, informed by the rest of the image. What comes out is a 16-by-16 map of the specimen, rich in anatomical information but far too coarse to place a measurement endpoint on: one tile spans roughly a twentieth of the beetle's length. We hold DINOv3 completely fixed and never update it. That choice makes the study a test of a specific claim, namely that a general-purpose pretrained model already encodes enough morphological structure that only a small readout has to be learned.

**Second, a decoder converts that description into a location.** The decoder is the only part we train. It enlarges the coarse map in two stages, to 32-by-32 and then to 64-by-64, and emits four images, one per endpoint. Each is a heatmap over the specimen: bright where the model believes that endpoint lies, dark elsewhere. The useful way to picture it is as a suitability surface for a single anatomical landmark, rather than a single guessed coordinate.

**Third, we read a coordinate off each heatmap.** We take the brightness-weighted average position over the whole map rather than simply the brightest cell. Averaging is why the 64-by-64 grid does not cap our precision at its 4-pixel cell size: the weighted average lands between cells, so the model resolves endpoint positions well below one grid cell. Finally we take the pixel distance between a line's two endpoints and divide by the scale bar's pixel length to get centimeters.

Predicting a heatmap instead of predicting coordinates directly buys two things. The prediction stays anchored to visible image structure, since every cell of the output corresponds to a specific place on the beetle. And the sharpness of the heatmap is itself a usable confidence measure: a tight bright peak means the model has found one location it is sure of, a diffuse smear means it has not. The active-learning loop uses that second property directly.

The same averaging has a consequence worth naming. Because the average runs over the entire map rather than over a window around the peak, a diffuse or two-peaked heatmap pulls the estimate toward the middle of the crop. An uncertain prediction is therefore not merely noisy, it is biased inward, which is one reason low-confidence specimens carry disproportionate error.

### Technical specification

**Input.** We resize each specimen crop to 256 x 256 pixels and normalize it with ImageNet channel statistics, matching the preprocessing DINOv3 was pretrained under. The input side must divide evenly by the backbone's patch size, and the heatmap side is fixed at one quarter of the input side.

**Backbone.** DINOv3 ViT-B/16, self-supervised on LVD-1689M, with patch size 16 and embedding dimension 768. A 256 x 256 crop therefore yields 256 patch tokens on a 16 x 16 grid. The backbone is frozen twice over: the optimizer's trainable filter masks every ViT leaf, and the forward pass applies `stop_gradient` to the patch tokens. The three earlier runs used ViT-S/16 (embedding dimension 384); nothing else about the architecture changes between them.

**Decoder.** We reshape the patch tokens from `(256, 768)` into a `768 x 16 x 16` feature map and upsample it with two transposed-convolution blocks, then project to endpoint channels:

| stage | operation | out channels | spatial |
|---|---|---|---|
| input | patch tokens reshaped | 768 | 16 x 16 |
| block 1 | ConvTranspose2d k=4 s=2 p=1, GroupNorm(32), ReLU | 256 | 32 x 32 |
| block 2 | ConvTranspose2d k=4 s=2 p=1, GroupNorm(32), ReLU | 128 | 64 x 64 |
| output | Conv2d 1x1 | 4 | 64 x 64 |

The four output channels are ordered `[width_p0, width_p1, length_p0, length_p1]`. The decoder holds 2.1M trainable parameters and the backbone contributes none, so training is cheap: a single GPU for a few hours. This is a deconvolutional pose-estimation head of the standard "simple baseline" design, mounted on a frozen self-supervised backbone; describing it as linear-probe-style transfer is accurate.

**Supervision.** We render each true endpoint as an unnormalized 2-D Gaussian on the 64 x 64 grid with sigma = 1 heatmap pixel, normalize it to a probability distribution over the grid, and train against it with per-channel spatial softmax cross-entropy. Three details affect accuracy enough to state:

- *Endpoint order is arbitrary.* Which end of the elytra counts as "first" carries no meaning, so we evaluate the loss under both possible assignments within a line and keep the better one. Lines do not permute with each other; width and length keep fixed channel identity.
- *Grid-to-continuum conversion is unbiased.* We encode coordinates with the UDP convention, `h = (p + 0.5)/s - 0.5` at stride `s = 4`, and decode with its exact inverse. Naive integer-grid encoding carries a systematic half-pixel bias, which matters directly at the sub-pixel accuracy we need.
- *Datasets annotate different traits.* Each specimen carries a per-line binary mask marking which traits are supervised for it, and the batch loss averages over active lines only. Length-only and length-and-width data therefore train one model without either contaminating the other.

**Decoding and uncertainty.** We decode with spatial soft-argmax: softmax over the flattened 64 x 64 grid, then the probability-weighted expectation of each coordinate axis, mapped back to image space by the inverse UDP transform. We quantify confidence as the Shannon entropy of that same softmax distribution, averaged over channels; its maximum is log(64 x 64) = 8.32 nats, and a channel above 98% of maximum is flagged as collapsed.

**Augmentation.** We flip images horizontally and vertically with probability 0.5 each, and rotate about the center with probability 0.75 through a uniformly random angle, using bilinear resampling and black fill. Specimens have no canonical orientation in a tray, and without rotation augmentation a model can learn to lean on the fact that most photographed beetles stand upright, then fail on one pinned sideways. We also jitter brightness, contrast, and saturation by up to 20% and shift hue by up to 0.1. Validation images receive resizing and normalization only.

We track every spatial transformation as a 3 x 3 affine matrix and invert it before computing any measurement, so all errors are reported in the coordinates of the original photograph rather than of the augmented crop.

## Active learning

The biorepository is far more taxonomically diverse than our initial 804 annotations, so *which* specimens to annotate next matters as much as how many. After training an initial model, we ran it across the full unlabeled pool of 53,790 beetle crops, recording a prediction and a confidence for each specimen. We then selected trays, annotated them, and retrained, twice.

Selection weighs three things.

**Uncertainty.** We convert each specimen's heatmap entropy to a percentile rank within the pool. Ranking rather than using the raw value makes scores comparable across models trained under different settings, so we can combine several. When we do, a specimen's score is the *lowest* uncertainty any model assigns it, which requires every model to be uncertain rather than just one.

**Diversity.** Uncertainty alone concentrates on a single odd-looking morphotype. To prevent that, we cluster specimens into 73 groups by visual similarity, matching the number of genera in the pool, give each cluster a quota proportional to its size, and mark the least confident specimens within each cluster as priority.

**Cost.** Annotation happens a tray at a time, so we select trays, not beetles. We add trays one at a time, each step taking the tray with the greatest total uncertainty among its priority beetles not already covered, divided by the number of beetles it holds, which is what it costs to annotate. We stop at 50 trays. Dividing by tray size keeps us from paying for large trays; recomputing coverage after each pick keeps us from choosing 50 trays that all cover the same few individuals. This is a greedy weighted set cover.

| | annotations | genera | species |
|---|---|---|---|
| biorepository base | 804 | 49 | 76 |
| active-learning round 1 | 324 | 22 | 30 |
| active-learning round 2 (new) | 617 | 22 | 37 |

**A unit mismatch sits at the center of this design.** Round 2 identified 108 priority beetles, which lived in 50 trays holding 888 beetles between them, of which we annotated 617. Only 68 of those 617 new annotations, about 11%, are specimens the acquisition function actually chose; the rest are tray co-residents that came along with them. Selection itself worked as intended, in that priority beetles sit at the 98.8th percentile of pool uncertainty. But trays are close to species-homogeneous, so the procedure's effective granularity is species-level, not specimen-level. What we are really doing is finding species the model handles poorly and labeling more of them, which is a defensible strategy but a different one from what "active learning" usually implies.

## Scale calibration

Converting a pixel measurement to centimeters requires knowing the scale of the photograph. Annotated trays carry a human-drawn scale bar that by convention spans exactly 1 cm, so its pixel length is the conversion factor directly. Unlabeled trays carry no such annotation, so we trained a second model to find the bar.

It works in two stages. We first recover the bar's approximate location from a pre-existing annotation layer in the CarabidImaging archive, in which a red rectangle was drawn around each bar, and we redrew by hand the boxes that were wrong. We then crop that region and pass it to a model with the same architecture and objective as the trait model, run at higher resolution (512-pixel input, 128 x 128 heatmap, sigma 2), which predicts the bar's two endpoints. Roughly 75 annotated bars were available for training.

The deployed model localizes scale-bar endpoints to within 0.61% of bar length on average (0.55% median, 1.40% worst case), and produced calibrations for 3,597 tray images. Two caveats belong with that number and are taken up under Limitations: it is not quite the quantity that matters, and it already exceeds the trait accuracy target.

## Results

All four runs are scored on the 550 biorepository validation specimens common to every run's validation split.

| run | backbone | annotations | mean % err | median % err | p90 % err |
|---|---|---|---|---|---|
| `um3ukq2x` | ViT-S/16 | base only | 3.38 | 2.07 | 6.30 |
| `9a7jk34w` | ViT-S/16 | + round 1 | 2.97 | 2.01 | 5.51 |
| `1ykzeqat` | ViT-S/16 | + round 2 | 2.72 | 1.99 | 5.07 |
| **`zl0jp66x`** | **ViT-B/16** | **+ round 2** | **2.26** | **1.64** | **4.48** |

Scored instead on its own full validation draw of 594 specimens, the best model reaches 2.29% mean and 1.65% median error on elytra length, and 1.78% mean (1.23% median) on elytra width. We quote the 550-specimen intersection throughout because it is the only set on which the four runs are comparable.

Two patterns in this table are worth reading off explicitly rather than leaving to the reader.

**Additional annotations shorten the error tail; they do not improve typical accuracy.** Across the three ViT-S runs, median error stays essentially flat, 2.07 to 1.99, while mean error falls 20% and the 90th percentile falls 19%. The annotations are fixing specimens the model was getting badly wrong rather than making ordinary specimens more accurate. That distinction matters, because 0.3% is a typical-case target and by that measure none of the annotation effort has moved us toward it. Reporting the mean alone would hide this, so we report both.

**Backbone capacity bought more than either round of annotation.** Moving from ViT-S to ViT-B, holding the annotation set and every training setting fixed, improved mean error by more than rounds 1 and 2 combined, and it is the only change that moved the median at all. That is a cheaper lever than annotation, and we have taken exactly one step along it.

## Limitations

These are real, and a careful reader will find them. We state them here rather than leave them to be discovered.

**The three ViT-S runs are not a controlled ablation and should not be read as one.** Learning rate differs by 33x between the baseline and the two active-learning runs (3e-4 against 1e-2), the schedule differs, and the step budget varies by 3x. Any difference among them confounds the annotation set with the optimization recipe. The ViT-B comparison is clean, because that run matches `1ykzeqat` in everything but the backbone.

**No random-selection control exists.** Showing that active learning helped requires training an otherwise identical model on the same number of *randomly chosen* annotations. Without it we can say that more annotations helped, but not that our selection procedure beat picking trays arbitrarily. This is the single highest-value experiment still missing.

**The train/validation split is not deterministic.** It is redrawn on every process start, because taxa are iterated in an unstable order, so the three ViT-S runs were scored on validation sets of 595, 627, and 594 specimens with different members, which is why we report the 550-specimen intersection. More seriously, the split drawn at training time differs from the one drawn at evaluation time, so specimens the model trained on can appear in its evaluation set. We must fix this and repeat the runs before the numbers are publishable.

**Known leakage exists in the active-learning path.** Thirteen validation specimens, 2.2% of the validation set, appear in the active-learning training annotations, because rows from those files are marked as training data unconditionally with no check against the held-out trays.

**Most of the annotation effort cannot be measured.** 34% of active-learning labels went to genera with no validation representation at all, and 78% to species with none. The validation set is simply not positioned to detect improvement on most of what we paid to annotate.

**Scale-bar error propagates multiplicatively and is not properly characterized.** Every centimeter measurement inherits the scale error of its tray. For annotated trays, human scale-bar error is unmeasured. For unlabeled trays the bar is model-predicted, and the 0.61% we report is endpoint displacement, not error in the bar's *length*, which is the quantity that actually propagates. The two are related but unequal: endpoint errors in the same direction largely cancel in the length, opposite ones compound. On present evidence, scale calibration rather than landmark localization is plausibly the dominant error term for unlabeled specimens, and it deserves direct measurement rather than assumption. Note also that any comparison between labeled and unlabeled populations confounds trait-model error with scale-model error, since only one of them rests on a predicted bar.

**Only the trait value is scored.** Our metric compares predicted length to true length. It does not ask whether the endpoints sit in the right place: a prediction with both endpoints shifted by the same amount scores perfectly. We compute per-endpoint localization error during training but do not analyze it, so a systematic positional bias would be invisible in the headline number.

## Appendix: configuration

| | trait model | scale-bar model |
|---|---|---|
| backbone | DINOv3 ViT-B/16, frozen (ViT-S/16 for the three earlier runs) | DINOv3 ViT-S/16, frozen |
| input resolution | 256 x 256 | 512 x 512 |
| decoder | 2 transposed-conv blocks (256, then 128 channels; GroupNorm 32, ReLU), then 1x1 conv to 4 channels | same |
| heatmap resolution | 64 x 64 | 128 x 128 |
| target blob width (sigma) | 1.0 heatmap px | 2.0 heatmap px |
| loss | per-channel spatial softmax cross-entropy, endpoint-permutation invariant | same |
| decoding | spatial soft-argmax with inverse UDP transform | same |
| optimizer | AdamW, weight decay 0.05, decoder parameters only | same |
| learning rate | 1e-2 (3e-4 for the no-AL baseline) | 1e-3 |
| schedule | warmup-stable-decay, 3,000 warmup / 6,000 decay | WSD, 1,000 / 1,000 |
| batch size | 256 | 32 |
| steps | 60,000 (20,000 for the no-AL baseline) | 5,000 |
| trainable parameters | 2.1M | 2.1M |
| hardware | 1 GPU, OSC Ascend | 1 GPU, ~1 h |

We implemented the pipeline in JAX with Equinox and Optax, load data with Grain, handle dataframes in Polars, cluster with scikit-learn, track experiments in Weights and Biases, and submit jobs to Slurm through submitit. Python 3.12, environment managed by uv. Checkpoints are Equinox files carrying model and objective configuration alongside the weights.

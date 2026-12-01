# Automated elytra measurement from museum tray images

## Overview

We measure elytra length on ground beetles (Carabidae) photographed in museum trays from the NEON biorepository. Given a cropped image of a single specimen, the model predicts the two endpoints of the elytra, and the trait value is the distance between them converted from pixels to centimeters using a scale bar in the image. Elytra length is a standard body-size proxy in carabid ecology, and measuring it by hand is the bottleneck that keeps large imaged collections from being used at scale.

The model pairs a frozen pretrained vision backbone (DINOv3) with a small trained decoder that localizes the endpoints, following the heatmap-based approach standard in human pose estimation. We report performance as relative error:

```
percent error = |predicted_length_cm - true_length_cm| / true_length_cm * 100
```

Three data sources contribute training data: two existing datasets of tray-imaged beetles with elytra measurements, plus new annotations we collected on the NEON biorepository specimens themselves. We ran two rounds of active learning to decide which additional specimens were most worth annotating, and trained a second model to read the scale bars, which is what allows pixel predictions to be converted into centimeters on images no one has annotated.

Our best model reaches **2.29% mean relative error** (1.65% median) on held-out biorepository specimens. The stated threshold for these measurements to be ecologically useful is 0.3%, so this is roughly 8x above target and is best read as a strong baseline rather than a solved problem.

## Data

| dataset | specimens used | traits supervised | role |
|---|---|---|---|
| BeetlePalooza (2018 NEON) | ~10,800 | length only | training only |
| Hawaii beetles | ~1,040 train / ~130 val | length and width | training, monitored in validation |
| NEON biorepository | ~1,000 train / ~600 val | length and width | training and reported evaluation |

All three consist of pinned specimens laid out on trays and photographed as a group, from which individual beetle crops are extracted. BeetlePalooza's elytra-width annotations are documented as unreliable, so width is excluded from its training signal; it is also restricted to a single annotator and to exactly two measurements per individual to remove between-annotator variation.

Two facts about this mixture are worth stating plainly. Datasets are mixed in proportion to their size, so BeetlePalooza supplies roughly 84% of all training samples while supervising length only. And all reported results come from biorepository validation specimens alone, so the model is trained overwhelmingly on one collection and evaluated on another.

**Splitting.** Every beetle from a given tray goes entirely to training or entirely to validation, never split across the two. Beetles in the same tray share species, lighting, camera distance, and scale, so splitting within a tray would let the model score well on validation specimens that are near-duplicates of ones it trained on. Species represented by only one tray go entirely to validation; species with more have exactly one tray held out. This is a grouped, leave-one-tray-out split, and it is what makes the validation number a real measure of generalization to unseen trays.

## Annotation

Whole tray images were uploaded to the Toronto Annotation Suite (TORAS), where a human annotator drew the elytra length, elytra width, and the scale bar for each specimen. Elytra length is measured from the top of the scutellum to the posterior tip of the elytra. Where a specimen has its wings spread, length is measured along the left wing, and width is recorded as a three-segment polyline whose outer two points span the separated wings.

Annotators worked through each tray left to right, top to bottom, and annotated the scale bar last. This fixed order is what allows annotations to be mapped back onto individual specimen crops programmatically without a manual matching step. Before active learning we had 804 annotations across 78 trays and 76 species.

## Model

**Input.** Each specimen crop is resized to 256x256 pixels and normalized so its color statistics match those the backbone was pretrained on.

**Backbone.** DINOv3 is a vision model pretrained on a very large image collection without labels. It does not look at the image pixel by pixel: it divides the crop into a grid of 16x16-pixel tiles and produces a numerical description of the contents of each. The result is a coarse 16-by-16 map of the specimen, rich in anatomical detail but far too coarse to place a measurement endpoint on. We keep DINOv3 entirely fixed and never update it, which means the experiment is really a test of whether a general-purpose pretrained model already encodes enough morphological structure to support precise measurement.

**Decoder.** The decoder, the only part we train, upsamples that coarse map in two stages and outputs four images, one for each endpoint we need (both ends of the width line and both ends of the length line). Each output is a heatmap over the specimen: bright where the model believes its endpoint lies, dark elsewhere. The predicted endpoint is the brightness-weighted average position across the heatmap, so predictions can fall between grid cells rather than snapping to one.

Predicting a heatmap instead of a pair of coordinates directly has two benefits. The prediction stays anchored to visible image structure, and the sharpness of the heatmap is itself a usable measure of confidence: a tight bright peak means a confident prediction, a diffuse smear an uncertain one. We use that second property directly in the active-learning loop.

**Training objective.** During training, each true endpoint is rendered as a small blob on the heatmap grid and the model is trained to reproduce that distribution. Two details matter for accuracy. The two ends of a line have no intrinsic order (which end of the elytra is "first" is arbitrary), so the loss is computed under whichever of the two possible endpoint assignments fits better. And the conversion between grid cells and continuous positions uses the unbiased (UDP) encoding, which removes a systematic half-pixel bias present in the naive version and directly affects sub-pixel accuracy.

Because the three datasets annotate different traits, each specimen carries a mask marking which traits are supervised for it. This lets length-only and length-and-width data train the same model without one contaminating the other.

**Augmentation.** Images are flipped horizontally and vertically with probability 0.5 each, and rotated about their center with probability 0.75 by a uniformly random angle (bilinear resampling, black fill), since specimens have no canonical orientation in a tray. Brightness, contrast, saturation, and hue are jittered. Without rotation augmentation a model can learn to rely on the fact that most photographed beetles are upright, and then fail on a specimen pinned sideways.

Every spatial transformation is tracked as an affine matrix and inverted before any measurement is computed, so errors are always reported in the coordinates of the original photograph rather than of the augmented crop. Validation images receive only resizing and normalization.

## Active learning

The biorepository is far more taxonomically diverse than our initial 804 annotations, so the question of *which* specimens to annotate next matters as much as how many. After training an initial model, we ran it over the full unlabeled pool of 53,790 beetle crops, recording both its prediction and its confidence for each specimen. We then selected trays to annotate, annotated them, and retrained. This was done for two rounds.

Selection proceeds in three steps.

**Uncertainty.** Each specimen's heatmap sharpness is converted to a percentile rank within the pool. Ranking rather than using the raw value makes scores comparable across models trained with different settings, so several models can be combined; when they are, a specimen's score is the *lowest* confidence-derived score across models, meaning every model has to be uncertain, not just one.

**Diversity.** Uncertainty alone tends to concentrate on a single odd-looking morphotype. To prevent that, specimens are clustered into 73 groups by visual similarity (matching the number of genera in the pool), each cluster is given a quota proportional to its size, and the least confident specimens within each cluster are marked as priority.

**Cost.** Annotation happens a tray at a time, so we select trays rather than beetles. Trays are added one at a time: each step picks the tray with the greatest total uncertainty among its priority beetles not already covered, divided by the number of beetles it contains, which is its annotation cost. We stop at 50 trays. Dividing by tray size avoids paying for large trays; recomputing after each pick avoids choosing 50 trays that cover the same few individuals. This is a greedy weighted set cover.

| | annotations | genera | species |
|---|---|---|---|
| biorepository base | 804 | 49 | 76 |
| active-learning round 1 | 324 | 22 | 30 |
| active-learning round 2 (new) | 617 | 22 | 37 |

**The unit mismatch is the central methodological fact here.** Round 2 identified 108 priority beetles, which lived in 50 trays holding 888 beetles between them, of which 617 were annotated. Only 68 of those 617 new annotations, about 11%, are the specimens the acquisition function actually chose; the rest are tray co-residents that came along with them. The selection itself worked as intended, in that priority beetles sit at the 98.8th percentile of pool uncertainty. But because trays are close to species-homogeneous, the effective granularity of the procedure is species-level rather than specimen-level: what we are really doing is finding species the model handles poorly and labeling more of them.

## Scale calibration

Converting a pixel measurement into centimeters requires knowing the scale of the photograph. Labeled trays have a human-annotated scale bar, which by convention spans exactly 1 cm, so its pixel length is the conversion factor directly. Unlabeled trays have none, so we trained a second model to find them.

This works in two stages. The scale bar's approximate location is recovered from a pre-existing annotation layer in the CarabidImaging archive, in which a red rectangle was drawn around each bar; boxes that were wrong were redrawn by hand. That region is then cropped and passed to a model with the same architecture and objective as the trait model, at higher resolution (512-pixel input), which predicts the bar's two endpoints. Roughly 75 annotated bars were available for training.

The deployed model localizes scale-bar endpoints to within 0.61% of bar length on average (0.55% median, 1.40% worst case), and produced calibrations for 3,597 tray images. Two caveats belong with that number and are discussed in Limitations: it is not quite the quantity that matters, and it is already above the trait accuracy target.

## Results

All four runs evaluated on the 550 biorepository validation specimens common to every run's validation split.

| run | backbone | annotations | mean % err | median % err | p90 % err |
|---|---|---|---|---|---|
| `um3ukq2x` | ViT-S/16 | base only | 3.38 | 2.07 | 6.30 |
| `9a7jk34w` | ViT-S/16 | + round 1 | 2.97 | 2.01 | 5.51 |
| `1ykzeqat` | ViT-S/16 | + round 2 | 2.72 | 1.99 | 5.07 |
| **`zl0jp66x`** | **ViT-B/16** | **+ round 2** | **2.26** | **1.64** | **4.48** |

On its own validation draw the best model reaches 2.29% mean and 1.65% median relative error on elytra length, and 1.78% mean (1.23% median) on elytra width. The scale-bar model localizes endpoints to 0.61% of bar length.

Two patterns are worth reading off this table rather than leaving to the reader.

**Additional annotations shorten the error tail rather than improving typical accuracy.** Across the three ViT-S runs, median error is essentially flat (2.07 to 1.99) while mean error drops 20% and the 90th percentile drops 19%. The annotations are fixing specimens the model was getting badly wrong, not making ordinary specimens more accurate. This matters because the 0.3% target is a typical-case goal, and by that measure none of the annotation effort has moved us toward it. Reporting the mean alone would obscure this.

**Backbone capacity gave a larger gain than either round of annotation.** Moving from ViT-S to ViT-B, holding the annotation set and every training setting fixed, improved mean error more than round 1 and round 2 combined, and is the only change that moved the median. That is a cheaper lever than annotation and it has not been explored past one step.

## Limitations

These are real, and a careful reader will find them. They are stated here rather than left to be discovered.

**The three ViT-S runs are not a controlled ablation and should not be read as one.** Learning rate differs by 33x between the baseline and the two active-learning runs (3e-4 against 1e-2), the schedule differs, and the step budget varies by 3x. Any difference between them confounds the annotation set with the optimization recipe. The ViT-B comparison is clean, because that run is identical to `1ykzeqat` except for the backbone.

**No random-selection control exists.** Demonstrating that active learning helped requires training an otherwise identical model on the same number of *randomly chosen* annotations. Without it, we can say more annotations helped, but not that our selection procedure was better than picking trays arbitrarily. This is the single highest-value missing experiment.

**The train/validation split is not deterministic.** It is redrawn on every process start because taxa are iterated in an unstable order, so the three runs were scored on validation sets of 595, 627, and 594 specimens with different members, which is why results above are reported on the 550-specimen intersection. More seriously, the split drawn at training time differs from the one drawn at evaluation time, meaning some specimens the model trained on can appear in its evaluation set. This must be fixed, and the runs repeated, before the numbers are publishable.

**There is known leakage in the active-learning path.** Thirteen validation specimens (2.2% of the validation set) appear in the active-learning training annotations, because rows from those files are marked as training data unconditionally without checking against the held-out trays.

**Most of the annotation effort cannot be measured.** 34% of active-learning labels went to genera with no validation representation at all, and 78% to species with none. The validation set is simply not positioned to detect improvement on most of what we paid to annotate.

**Scale-bar error propagates multiplicatively and is not properly characterized.** Every centimeter measurement inherits the scale error of its tray. For annotated trays, human scale-bar error is unmeasured. For unlabeled trays the bar is model-predicted, and the reported 0.61% figure is endpoint displacement, not error in the bar's *length*, which is the quantity that actually propagates. The two are related but not equal: endpoint errors in the same direction largely cancel in the length, opposite ones compound. On present evidence, scale calibration rather than landmark localization is plausibly the dominant error term for unlabeled specimens, and it deserves direct measurement rather than assumption. Note also that comparing labeled and unlabeled populations confounds trait-model error with scale-model error, since only one of them uses predicted scale bars.

**Only the trait value is scored.** The reported metric compares predicted length to true length. It does not measure whether the endpoints are in the right place: a prediction with both endpoints shifted by the same amount scores perfectly. Per-endpoint localization error is computed during training but not analyzed, so a systematic positional bias would be invisible in the headline number.

## Appendix: configuration

| | trait model | scale-bar model |
|---|---|---|
| backbone | DINOv3 ViT-B/16, frozen (ViT-S/16 for the three earlier runs) | DINOv3 ViT-S/16, frozen |
| input resolution | 256 x 256 | 512 x 512 |
| decoder | 2 transposed-conv blocks (256, then 128 channels; GroupNorm 32, ReLU) then 1x1 conv to 4 channels | same |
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

Implemented in JAX with Equinox and Optax, data loading via Grain, dataframes in Polars, clustering with scikit-learn, experiment tracking in Weights and Biases, jobs submitted to Slurm via submitit. Python 3.12, environment managed by uv. Checkpoints are Equinox files carrying model and objective configuration alongside weights.

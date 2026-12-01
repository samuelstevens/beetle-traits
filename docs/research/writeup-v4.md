# Automated elytra length measurement from museum tray images

Rebuilt from `beetle keypoint estimation.pdf`. Scope, section order, numbers, and references follow that draft; `writeup-v2.md` and `writeup-v3.md` are a separate lineage and are superseded. Length only: width annotations exist and the model head predicts them, but this paper does not analyze them.

## Overview

We measure elytra length on ground beetles (Carabidae) photographed in the NEON biorepository tray images. Given an image crop of one specimen, our model predicts the two endpoints that define the length. We use the pretrained foundation model DINOv3 [2] as a frozen backbone and train a heatmap-based landmark localization head on top of it, in the style of ViTPose [1]. Three data sources contribute: two existing datasets of tray-imaged beetles carrying elytra length measurements, plus new annotations we collected on the NEON biorepository specimens themselves. We report accuracy as relative length error:

```
length error % = |predicted_length_cm - ground_truth_length_cm| / ground_truth_length_cm * 100
```

We also run an active learning loop to choose which specimens to annotate next, so that each round of annotation effort buys as much accuracy as possible. Finally, we train a second model to locate the scale bar, which is what converts pixel lengths into centimeters. Our best model reaches 2.29% mean relative error (1.65% median) on held-out biorepository specimens.

## Annotations

We uploaded whole tray images to the Toronto Annotation Suite (TORAS) [3], where an annotator measured the elytra length and the scale bar for every specimen. Elytra length runs from the top of the scutellum to the bottom of the elytra wings. When a specimen has its wings spread, we measure from the tip of the left wing.

Annotators worked through each tray left to right and top to bottom, and annotated the scale bar last. That fixed order is what lets us map annotation data onto individual specimen crops programmatically, with no manual matching step. Before active learning we held 804 annotations across 78 trays and 76 species.

## Data

Two existing datasets support training: Hawaii-beetles [4-7] and 2018-NEON-beetles [8,9], both of which photograph ground beetles laid out on trays and carry elytra length annotations. Most trays hold a single species, a few hold two.

We split tray-wise rather than beetle-wise: every individual beetle image from a tray goes to the same split. Beetles in one tray share lighting, camera distance, and scale, so splitting within a tray would let the model score well on validation specimens that are near-duplicates of ones it trained on. A species represented by only one tray goes entirely to validation. For a species with several trays, one is held out for validation and the rest go to training. We apply the same rule to Hawaii-beetles. All 2018-NEON-beetles images go to training.

| dataset | split | beetles | trays | species | genera |
|---|---|---|---|---|---|
| BioRepo (AL excluded) | train | 112 | 4 | 4 | 4 |
| BioRepo (AL excluded) | val | 676 | 72 | 74 | 48 |
| Hawaii | train | 1,029 | 354 | 6 | 2 |
| Hawaii | val | 136 | 55 | 14 | 4 |
| BeetlePalooza | train | 10,777 | 574 | 83 | 34 |

Two consequences of this split are worth stating rather than leaving in the table. Because the biorepository holds 76 species across only 78 trays, nearly every species has just one tray and therefore lands wholly in validation: before active learning, only 112 biorepository beetles were available for training against 676 for validation. Almost all of the model's biorepository training signal arrives through the active learning rounds. Separately, 2018-NEON-beetles supplies roughly 84% of all training samples, so the model trains overwhelmingly on one collection and is evaluated on another.

## Model training

### Preprocessing

We resize images to 256 by 256 pixels, which the 16-by-16-pixel patch size of DINOv3 requires the input to divide evenly by. We then normalize with ImageNet mean and standard deviation, because DINOv3 was pretrained on images normalized to ImageNet statistics and our images must match that distribution to yield quality embeddings.

We also apply random transformations during training to increase the variation in the data the model sees, which reduces overfitting to incidental image properties. A model that learned to rely on vertical orientation, for instance, would fail on a horizontally rotated specimen. The transformations are a horizontal flip (50%), a vertical flip (50%), and a rotation about the image center through a random angle (75%, bilinear resampling, black fill). We jitter brightness, contrast, and saturation within a +/-20% range and shift hue within +/-10%. Validation images receive only the resize and normalization.

Rather than apply these operations one at a time and lose track of where the annotation went, we compose them into a single matrix, which also lets us transform predictions back to the original image form. Every error we report is therefore measured in the coordinates of the original photograph, not the augmented crop.

### Model architecture and objective

DINOv3 is a foundation model pretrained on a very large collection of photographs with no labels attached, and it learns rich visual information from them. It does not read an image pixel by pixel: it divides the crop into a grid of 16-by-16-pixel tiles and produces a 768-number description of each tile, informed by the rest of the image. A 256-pixel crop therefore becomes a 16-by-16 grid of tile descriptions, rich in anatomical information but far too coarse to place a measurement endpoint on, since one tile spans roughly a twentieth of the beetle. We used DINOv3-ViT-base and did not opt for a larger size, given satisfactory results at the base size and the additional computing time and cost a larger model incurs. The backbone remains frozen, and its weights do not update during training.

The decoder head, the only part we train, converts that coarse grid into a location. It enlarges the grid in two stages, to 32 by 32 and then to 64 by 64, and outputs one image per endpoint. Each output is a heatmap over the specimen: bright where the model believes that endpoint lies, dark elsewhere. The useful way to picture it is as a suitability surface for a single anatomical landmark rather than a single guessed coordinate. In training, the target is the endpoint's location expressed as a probability distribution over that upsampled grid.

Predicting a heatmap is more informative than regressing the coordinate directly, for two reasons. The prediction stays anchored to visible image structure, since every cell of the output corresponds to a specific place on the beetle. And the sharpness of the heatmap is itself a confidence measure: a tight bright peak means the model found one location it is sure of, a diffuse smear means it did not. Our active learning loop uses that second property directly.

Concretely, the decoder reshapes the 256 patch descriptions into a 768-channel 16-by-16 feature map and passes it through two deconvolution (transposed convolution) blocks, each using GroupNorm with 32 groups and ReLU, which bring it to 256 channels at 32 by 32 and then 128 channels at 64 by 64. A final 1-by-1 convolution projects to one heatmap logit map per endpoint. The head predicts two line segments, elytra length and elytra width, giving four endpoint channels in total; this paper analyzes the length line only. The trained head holds 2.1M parameters and the frozen backbone contributes none, so a full training run needs a single GPU for a few hours.

For our ground truth annotations, we convert each endpoint to an unnormalized 2-D Gaussian with a sigma of 1 heatmap pixel, and the loss function is per-channel spatial softmax cross entropy against it. We use the Unbiased Data Processing (UDP) transform for precision when moving between the heatmap grid and continuous coordinates: naive integer-grid encoding carries a systematic half-pixel bias, which matters directly at the sub-pixel accuracy we need. Because the two ends of a line have no intrinsic order, we evaluate the loss under both possible endpoint assignments and keep the better one. And because the three datasets annotate different traits, each specimen carries a mask marking which traits are supervised for it, so datasets with different annotation coverage can train one model without either contaminating the other.

To get the coordinate prediction, we take a soft-argmax, the brightness-weighted average position over the heatmap, and map it back through the inverse UDP transform. Averaging rather than taking the brightest cell is why the 64-by-64 grid does not cap precision at its 4-pixel cell size: the weighted average lands between cells. It also has a consequence worth naming, which is that the average runs over the whole map, so a diffuse or two-peaked heatmap pulls the estimate toward the middle of the crop. An uncertain prediction is not merely noisy, it is biased inward.

Finally, we take the per-channel Shannon entropy of the spatial softmax distribution as our uncertainty metric. It is low when the heatmap concentrates on one location and high when it spreads out, and it is the quantity the active learning loop ranks on.

### Training

We implemented the model in JAX, using Equinox and Optax, with Grain for data loading. We swept learning rates and found 0.01 optimal, on a warmup-stable-decay schedule, with AdamW at weight decay 0.05. Only the decoder parameters are optimized.

## Scale bar model

Converting a pixel measurement into centimeters requires the scale of the photograph. Annotated trays carry a human-drawn scale bar, which by convention spans exactly 1 cm, so its pixel length is the conversion factor directly. Trays we never annotated carry no such measurement, so we trained a second model to supply one.

That model follows the same architecture and objective as the elytra length model, at a higher heatmap resolution of 128 by 128 rather than 64 by 64, and predicts the two endpoints of the bar. We trained it on 58 annotated scale bars and validated on 15.

## Active learning annotations

Given the diversity of the NEON biorepository, ensuring our model generalizes across the collection was critical. After training an initial model, we ran inference over the full dataset, which gave us a length prediction and an uncertainty for every beetle. We then set aside the beetles already annotated, selected and annotated the trays the model was most uncertain about, and used the resulting annotations to train a stronger model. We repeated this for two rounds.

Selection weighs three things. First, uncertainty: we convert each beetle's per-channel Shannon entropy to a percentile rank, which makes scores comparable across models trained under different settings and lets us combine several. Second, diversity: uncertainty alone concentrates on a single odd-looking morphotype, so we cluster the CLS embeddings with K-means at k = 73, matching the number of genera, give each cluster a quota proportional to its size, and mark the least confident beetles within each cluster as priority. Third, cost: annotation happens a tray at a time, so we select trays rather than beetles, adding them one at a time, each step taking the tray with the greatest total priority score not yet covered divided by the number of beetles it holds. We stop at 50 trays. Dividing by tray size keeps us from paying for large trays, and recomputing coverage after each pick keeps us from choosing 50 trays that cover the same few individuals.

This procedure produced 324 new annotations in round 1 and 617 in round 2. Only 68 of the 617 were themselves flagged as high uncertainty; the rest are tray co-residents that came along with them. Since trays are close to species-homogeneous, the effective granularity of the procedure is species-level rather than specimen-level: what it really does is find species the model handles poorly and label more of them.

## Results

On the key metric of length % error, our model achieved 2.29% (1.65% median) on our validation set of biorepository beetles after two rounds of active learning. For the scale bar model, the length error was 0.544% on the validation set, allowing successful conversion from pixels to centimeters.

| annotations | mean length % error |
|---|---|
| base annotations | 2.92% |
| after round 1 | 2.55% |
| after round 2 | 2.29% |

On the benefit of active learning, it is hard to separate the intended effect, that labeling a tray produces better predictions for similar-looking beetles, from the simple fact that more annotations reduce model error. Separating them requires training an otherwise identical model on the same number of randomly chosen annotations, which we have not yet done.

## Limitations

Kept short and separable; fold into Results or drop as the venue requires.

**The three runs are not a controlled ablation.** Learning rate, schedule, and step budget differ across them alongside the annotation set, so any difference between rows of the results table confounds annotations with optimization recipe.

**Most of the annotation effort cannot be measured.** 34% of active learning labels went to genera with no validation representation, and 78% to species with none. The validation set is not positioned to detect improvement on most of what we annotated.

**Scale error propagates multiplicatively.** Every centimeter measurement inherits the scale error of its tray. Human scale-bar error on annotated trays is unmeasured, and the model's 0.544% already exceeds the 0.3% relative error at which these measurements become ecologically useful, so scale calibration rather than landmark localization may be the dominant error term on unannotated trays.

**Only the trait value is scored.** Our metric compares predicted length to true length, not whether the endpoints sit in the right place, so a prediction with both endpoints shifted by the same amount scores perfectly and a systematic positional bias would be invisible.

## References

1. Xu, Y., Zhang, J., Zhang, Q. & Tao, D. ViTPose++: Vision Transformer for Generic Body Pose Estimation. Preprint at https://doi.org/10.48550/arXiv.2212.04246 (2023).
2. Simeoni, O. et al. DINOv3. Preprint at https://doi.org/10.48550/arXiv.2508.10104 (2025).
3. Kar, A. et al. Toronto Annotation Suite. (2021).
4. Rayeed, S. M. et al. Hawaii Beetles (Revision a6a3ee5). (2025) doi:10.57967/hf/7272.
5. Bernice Pauahi Bishop Museum. NEON biorepository Carabid collection (pinned vouchers, ID: b33569cb-c4aa-4acd-83d6-d6d1e04c4c90). (2025).
6. National Ecological Observatory Network (NEON). Ground beetles sampled from pitfall traps (DP1.10022.001), provisional data. (2025).
7. Rayeed, S. M. et al. A continental-scale dataset of ground beetles with high-resolution images and validated morphological trait measurements. (2026).
8. Fluck, I. E. et al. 2018 NEON Ethanol-preserved Ground Beetles (Revision a596e65). (2025) doi:10.57967/hf/6890.
9. NEON Biorepository Portal. NEON biorepository Carabid collection (trap sorting). doi:https://doi.org/10.15468/mjtykf.

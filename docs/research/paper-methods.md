# Methods reference for the beetle trait-measurement model

Everything needed to write the methods and experiments sections of a paper: architecture, objective, data, training, evaluation, and the active-learning loop, with the terminology each component should be called. Line references point at the implementation.

## 1. Task definition

**Task.** Automated morphological trait measurement from museum specimen photographs. Given an image of a single pinned carabid beetle, predict the physical length (in centimeters) of two morphological traits.

**Traits.** `elytra_length` and `elytra_width`. The elytra are the hardened forewings; their maximum length and maximum width are standard body-size proxies in carabid ecology.

**Formulation.** Landmark (keypoint) regression, not direct scalar regression. Each trait is represented as a **line segment defined by two endpoints**, so the model predicts 4 keypoints total. The trait value is the Euclidean distance between a line's two endpoints, converted from pixels to centimeters using a scale bar.

Call this **two-line endpoint localization** or **trait-landmark localization**. Avoid "object detection" and "segmentation" — neither is what happens.

**Tensor contract.** Targets are `points_px` with shape `[2, 2, 2]` = `[line, endpoint, (x, y)]`, line order `[width, length]` ([utils.py:32](../../src/btx/data/utils.py#L32)). Heatmap channels are ordered `[width_p0, width_p1, length_p0, length_p1]` ([heatmap.py:20](../../src/btx/objectives/heatmap.py#L20)).

**Metric.** Relative trait error, reported as percent:

```
percent error = |predicted_length_cm - ground_truth_length_cm| / ground_truth_length_cm * 100
```

Computed at [inference.py:189](../../inference.py#L189) as `|pred_line_len - tgt_line_len| / px_per_cm`, stored as `length_line_err_cm`, divided by `gt_length_cm` at analysis time. Note this scores the **scalar trait value**, not landmark localization accuracy — a prediction with both endpoints displaced by the same vector scores perfectly. The complementary landmark metric (mean per-endpoint Euclidean distance, `point_err_cm`) is computed during training ([train.py:211](../../train.py#L211)) but is not the headline number.

**Target accuracy.** 0.3% relative error, the stated threshold for the measurements to be ecologically useful.

## 2. Architecture

**Name.** Frozen DINOv3 ViT backbone with a deconvolutional heatmap decoder head. Implemented at [modeling/heatmap.py](../../src/btx/modeling/heatmap.py).

**Backbone.** DINOv3 ViT-S/16 (`dinov3_vits16.eqx`), self-supervised pretraining on LVD-1689M. Patch size 16, embedding dimension 384. **Completely frozen** — [`get_trainable_filter_spec`](../../train.py#L361) masks every ViT leaf to non-trainable, and the forward pass applies `jax.lax.stop_gradient` to the patch tokens ([heatmap.py:171](../../src/btx/modeling/heatmap.py#L171)). Only the decoder is optimized.

Note: the default `dinov3.Config` in the repo is ViT-B geometry (embed_dim 768, depth 12, heads 12); the actual dimensions come from the loaded checkpoint. All three runs discussed use ViT-S/16 (384-d), confirmed by the embedding-shape assertion in [rank.py:118](../../rank.py#L118).

**Decoder head.** Patch tokens are reshaped from `(N, D)` to a `D x 16 x 16` spatial feature map, then upsampled by two transposed-convolution blocks:

| stage | op | out channels | spatial |
|---|---|---|---|
| input | patch tokens reshaped | 384 | 16 x 16 |
| deconv1 | ConvTranspose2d k=4 s=2 p=1 → GroupNorm(32) → ReLU | 256 | 32 x 32 |
| deconv2 | ConvTranspose2d k=4 s=2 p=1 → GroupNorm(32) → ReLU | 128 | 64 x 64 |
| out_conv | Conv2d 1x1 | 4 | 64 x 64 |

An optional third deconv block exists (`deconv3_channels`, default 0 = disabled) and was not used. Output is **4 heatmap logit maps at 64 x 64**, one per endpoint.

This is the standard "simple baseline"/deconvolutional-head design from human-pose estimation, applied to a frozen self-supervised ViT. Framing it as *linear-probe-style transfer from a frozen foundation model* is accurate and is the honest description of what is being tested.

**Input.** 256 x 256 RGB, ImageNet normalization (mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`). Image size must be divisible by the patch size; heatmap size is `image_size / 4`.

## 3. Objective

Implemented at [objectives/heatmap.py](../../src/btx/objectives/heatmap.py).

**Target construction.** Each ground-truth endpoint is rendered as an **unnormalized 2-D Gaussian** on the 64 x 64 grid, `sigma = 1.0` heatmap pixels (config default is 2.0; all three runs used 1.0). [`_gaussian_targets`](../../src/btx/objectives/heatmap.py#L139).

**Coordinate encoding.** **UDP (Unbiased Data Processing)** continuous coordinate encoding, `h = (p + 0.5)/s - 0.5` with `s = 4`, and its exact inverse for decoding ([heatmap.py:65-95](../../src/btx/objectives/heatmap.py#L65-L95)). This avoids the systematic quantization bias of naive integer-grid heatmap encoding — worth one sentence in the paper since it directly affects sub-pixel accuracy.

**Loss.** Per-channel **spatial softmax cross-entropy**, not MSE. The Gaussian target is normalized to a probability distribution over the 64x64 grid and cross-entropy is taken against `log_softmax` of the flattened predicted logits ([`_channel_ce_loss`](../../src/btx/objectives/heatmap.py#L219)). An MSE variant (`heatmap_loss`) exists in the file but **is not the one used** — `HeatmapObj.get_loss_aux` calls `heatmap_ce_loss` ([heatmap.py:453](../../src/btx/objectives/heatmap.py#L453)). Do not describe the loss as MSE.

**Permutation invariance.** The two endpoints of a line have no intrinsic order (which end of the elytra is "p0" is arbitrary). The loss takes the **minimum over the two endpoint assignments within each line**, independently for width and length ([`_line_ce_loss_permutation_invariant`](../../src/btx/objectives/heatmap.py#L238)). Lines are not permuted with each other — width and length keep fixed channel identity. The same matching is applied at evaluation time via [`choose_endpoint_matching`](../../src/btx/metrics.py#L27), which picks the assignment minimizing total endpoint distance.

**Masking.** A per-line binary `loss_mask` of shape `[2]` selects which traits are supervised for each sample, enabling training on datasets with different annotation coverage. The batch loss is the per-sample loss weighted by the number of active lines, divided by the total active count ([heatmap.py:452-461](../../src/btx/objectives/heatmap.py#L452-L461)).

**Decoding.** **Spatial soft-argmax** — full softmax over the 64x64 grid, then the probability-weighted expectation of the coordinate axes ([`_softargmax_points`](../../src/btx/objectives/heatmap.py#L112)). Logits are max-subtracted for numerical stability. Decoded heatmap coordinates are mapped back to image space by the inverse UDP transform. Note this is soft-argmax over the *entire* map, not a windowed refinement, so a diffuse or bimodal heatmap pulls the estimate toward the map center.

**Uncertainty measure.** Per-channel **Shannon entropy of the spatial softmax distribution**, `H = -sum p log p`, averaged over the 4 channels to give `mean_entropy` ([inference.py:169-172](../../inference.py#L169-L172)). Maximum possible value is `log(64*64) = 8.32` nats. A `near_uniform` diagnostic flags channels whose normalized entropy exceeds 0.98 — a heatmap-collapse detector ([heatmap.py:412](../../src/btx/objectives/heatmap.py#L412)). This entropy is the acquisition function for active learning (section 6).

## 4. Data

Three datasets are mixed. All share the `Sample` contract in [data/utils.py](../../src/btx/data/utils.py).

| dataset | records (raw) | used | supervised traits (`loss_mask`) | role |
|---|---|---|---|---|
| Hawaii | 1,601 | ~1,037 train / ~131 val | `[1, 1]` width + length | train **and** validation |
| BeetlePalooza | 11,637 | 10,777 | `[0, 1]` **length only** | train only |
| BioRepo (NEON / CarabidImaging) | 804 base + 941 AL | ~998 train / ~690 val | `[1, 1]` width + length | train + validation + reported evaluation |

Both Hawaii and BioRepo contribute a validation loader during training ([train.py:679](../../train.py#L679)); each is logged under its own namespace (`val/hawaii`, `val/biorepo`) and BioRepo val is mandatory (asserted). BeetlePalooza has no val split and is train-only. The **reported** results in section 7 come from BioRepo val alone, because the inference sweeps set `hawaii.go=False` and `beetlepalooza.go=False`. Hawaii val was monitored during training but never used for the headline numbers.

Counts are given as approximate because the split is not currently deterministic — see caveat 2.

Counts in the "used" column were measured by instantiating each dataset against the current annotation files in `/fs/ess/PAS2136/cain429/beetles/` (BioRepo train includes the cumulative round-2 AL set). The runs themselves read now-purged `/fs/scratch` copies, and the val-size discrepancy in caveat 2 shows those differed — so treat these as current-state figures, and regenerate them from the frozen annotations file the paper ends up using.

BeetlePalooza's elytra-width annotations are documented as unreliable, so width is masked out of its loss while retaining tensor-shape compatibility ([beetlepalooza.py:241](../../src/btx/data/beetlepalooza.py#L241)). It is additionally filtered to a single trusted annotator (`IsaFluck`) to remove inter-annotator variance, and to exactly 2 measurements per individual.

**Image unit.** Specimens are photographed in **group images** (also called *trays* — physical drawers holding many pinned specimens, named by species in the CarabidImaging archive). Individual beetle crops are extracted per specimen; the model operates on single-beetle crops. The distinction matters for both the split and the annotation cost model.

**Scale calibration.** A **scale bar** annotated as a two-point line segment accompanies each image. `px_per_cm` is its pixel length ([`get_scalebar_mask`](../../src/btx/metrics.py#L43)); the annotation convention is that the scale bar spans exactly 1 cm. Samples with a missing or degenerate scale bar (`px_per_cm <= 1e-6` or non-finite) have `scalebar_valid = False` and produce NaN for all centimeter metrics rather than being silently wrong. This is the single largest source of systematic risk in the pipeline: **every reported centimeter error inherits the scale-bar error multiplicatively**. Labeled specimens use human-annotated scale bars; unlabeled specimens use scale bars predicted by a separate model — see section 5.

**Split.** **Group-aware (tray-level) split** — every beetle in a group image goes entirely to train or entirely to val, never split across ([`_grouped_split`](../../src/btx/data/biorepo.py#L44)). This prevents leakage from near-duplicate specimens photographed in the same tray under identical lighting and scale. Species with fewer than 2 group images go entirely to validation; species with more get exactly one group held out. Call this a **grouped / leave-one-tray-out split**, and say explicitly that it prevents same-tray leakage — reviewers will ask.

**Data quality filter.** Annotations whose measurements have an unexpected number of polyline points are dropped, with one exception: `elytra_width` with 4 points is kept and reduced to its outer two, which is the spread-elytra case where the middle segment spans the gap between separated wings ([biorepo.py:211-225](../../src/btx/data/biorepo.py#L211-L225)).

**Augmentation** ([data/transforms.py](../../src/btx/data/transforms.py)). Applied per-dataset. Pipeline order: `DecodeRGB → InitAugState → RandomResizedCrop | Resize → RandomFlip → RandomRotation → ColorJitter → FinalizeTargets → Normalize`.

| parameter | BioRepo | Hawaii / BeetlePalooza |
|---|---|---|
| random resized crop | disabled (`crop=False`, plain resize) | disabled (`crop=False`) |
| crop scale / ratio range (unused) | 0.5-1.0 / 0.75-1.333 | 0.9-1.0 / 0.95-1.067 |
| horizontal / vertical flip | p = 0.5 each | p = 0.5 each |
| rotation | p = 0.75, uniform 0-360 deg | p = 0.75, uniform 0-360 deg |
| color jitter (brightness/contrast/saturation/hue) | 0.2 / 0.2 / 0.2 / 0.1, p = 1.0 | same |

All three runs set `crop=False`, so `RandomResizedCrop` never fires and the crop-scale parameters logged in the configs are inert. Full 360-degree rotation is the notable choice: specimens have no canonical orientation in the tray.

Every spatial augmentation is tracked as a **3x3 affine matrix**, composed into `t_orig_from_aug` and applied to move predictions back to original-image coordinates before any metric is computed ([`apply_affine`](../../src/btx/metrics.py#L10)). Errors are therefore always reported in original-image space, not augmented space.

**Out-of-bounds policy.** `supervise_oob` — endpoints pushed outside the frame by augmentation are still supervised (the alternatives `mask_any_oob` / `mask_all_oob` drop them). `oob_points_frac` is logged as a batch-level data-quality metric.

**Mixing.** Datasets are combined with `grain.MapDataset.mix` using weights **proportional to dataset size** ([data/__init__.py:93-103](../../src/btx/data/__init__.py#L93-L103)). BeetlePalooza therefore dominates (~10.8k of ~12.8k samples, i.e. ~84%), and it supervises length only. This is worth stating plainly — the model is trained overwhelmingly on length-only supervision from one dataset while being evaluated on a different one.

## 5. Scale calibration model (scalebar localization)

A **second, separate model** whose only job is to recover `px_per_cm` for group images that lack a human scale-bar annotation. Needed because the unlabeled pool (53,790 beetles) has no measurements of any kind, so trait predictions on it cannot be converted to centimeters without an estimated scale.

**Ground-truth convention.** The scale bar spans **exactly 1 cm**, so its pixel length *is* `px_per_cm`. This is stated explicitly at [scalebar_trainer.py:212](../../src/btx/scalebar_trainer.py#L212) ("GT scalebar = 1cm, so gt_length_px == px_per_cm") and is the assumption the entire centimeter pipeline rests on.

**Two-stage pipeline.**

1. **Region localization.** The CarabidImaging archive ships a `Output/Scalebar/Plotted/` folder in which a red rectangle has been drawn around each scale bar. [`detect_scalebar_bboxes.py`](../../src/btx/scripts/detect_scalebar_bboxes.py) recovers those rectangles by connected-component analysis on a red mask (`R > 150`, `G,B < 80`, min area 200 px) and maps them back onto the clean originals in `plotted_trays/`. This is image processing against a pre-existing annotation layer, **not** a learned detector, and it does not generalize to archives without that layer. Experiment 018 replaced boxes that were wrong or flagged with manually redrawn CVAT boxes ([recrop_scalebars.py](../experiments/018-scalebar-recrop/recrop_scalebars.py)).
2. **Endpoint regression.** The bbox is cropped and a model predicts the two scale-bar endpoints; `px_per_cm = ||p1 - p0||`. Outputs go to a JSON keyed by group image ([scalebar_infer.py](../../src/btx/scalebar_infer.py)).

**Data.** [`ScalebarClipDataset`](../../src/btx/data/scalebar_clip.py) — roughly **75 annotated clips**, tight crops in which the bar fills most of the frame. A full-image variant, [`ScalebarGroupDataset`](../../src/btx/data/scalebar.py), also exists and is the harder formulation. Scale-bar annotations are pooled from the base BioRepo file and the AL round-2 file, deduplicated by image path. Split is 80/20 by **sorting paths and taking the last 20% as val** — deterministic, but since paths begin with the species name this makes validation an alphabetical taxonomic slice rather than a random one.

Both scalebar datasets reuse the main `Sample` contract by putting the bar's endpoints in the *width* slot (`points_px[0]`) with `loss_mask = [1.0, 0.0]`, and marking `scalebar_px` zeroed and invalid — the scale bar is the target here, not the calibration.

**Model — same architecture as the trait model, at higher resolution.** The deployed checkpoint is `u39iaei2`, and its config confirms the `Heatmap` model and `Heatmap` objective: frozen DINOv3 ViT-S/16 backbone, two deconvolution blocks (256 then 128 channels, GroupNorm 32), 1x1 output conv to 4 channels, and spatial softmax cross-entropy with soft-argmax decoding. Only two things differ from the trait model:

| | trait model | scalebar model |
|---|---|---|
| input / heatmap | 256 -> 64 | **512 -> 128** (same `s = 4`) |
| Gaussian `sigma` | 1.0 heatmap px | **2.0** heatmap px |

Only the first heatmap channel pair is supervised (`loss_mask = [1.0, 0.0]`), so two of the four channels are unused. Trainable parameter count is the same 2,098,820 as the trait decoder.

A second formulation exists in the repo but **was not used for the deployed results**: [`sweeps/train2.py`](../experiments/013-scalebar-training/sweeps/train2.py) configures `btx.modeling.frozen.Frozen` (frozen ViT + a `384 -> 384 -> 8` GELU MLP on the `[CLS]` token) with the `Coords` objective (masked pointwise MSE directly on coordinates) — direct coordinate regression with no spatial head. Neither `u39iaei2` nor `fdpj3qnm` came from it. Mention it only as an unexplored alternative, if at all.

**Training config (`u39iaei2`, deployed).** Batch 32, 5,000 steps, LR 1e-3, WSD (warmup 1,000, decay 1,000), weight decay 0.05, AdamW, augmentation at size 512 with `crop=False` (random cropping would cut the bar out of frame), 1 GPU, ~1 h. `fdpj3qnm` is the same recipe at batch 16 for 15,000 steps.

Note the trainer always builds `ScalebarClipDataset` ([scalebar_trainer.py:312-313](../../src/btx/scalebar_trainer.py#L312-L313)) — the `scalebar.go` flag is never consulted, so the `go=False` appearing in both run configs is inert and training was on clips regardless.

**Validation accuracy.** Reported as mean endpoint displacement normalized by true bar length, i.e. as a fraction of 1 cm ([scalebar_trainer.py:212-224](../../src/btx/scalebar_trainer.py#L212-L224)):

| run | step | batch | mean err | median err | max err |
|---|---|---|---|---|---|
| **`u39iaei2` (deployed)** | 5,000 | 32 | **0.61%** | **0.55%** | **1.40%** |
| `fdpj3qnm` | 14,200 | 16 | 0.64% | 0.54% | 1.25% |

Tripling the step count and halving the batch changed nothing meaningful, which given ~75 training clips suggests the model saturates almost immediately.

**Deployment outputs.**

| stage | images | median px/cm | min | max | CV |
|---|---|---|---|---|---|
| exp-013, auto bboxes | 3,413 | 337.7 | **13.8** | **5,760.9** | 86.9% |
| exp-018, manual recrop | 3,595 | 335.2 | 20.6 | 1,120.1 | 31.5% |
| exp-018 final | 3,597 | 335.2 | 210.1 | 1,120.1 | 31.4% |

The final file is 3,592 model predictions plus 5 manual measurements (`source` field). The exp-013 range spans a factor of 400, which is physically impossible across trays and indicates outright localization failures; the manual recrop and subsequent filtering removed them.

**Feedback into the main pipeline.** [`add_scalebar_to_unlabeled.py`](../experiments/013-scalebar-training/add_scalebar_to_unlabeled.py) joins `px_per_cm` and the predicted endpoints onto the unlabeled annotation CSV as `px_per_cm`, `scalebar_x0/y0/x1/y1`. [biorepo.py:245-255](../../src/btx/data/biorepo.py#L245-L255) reads those columns when `split="unlabeled"` and sets `scalebar_valid` accordingly; rows whose group image is missing from the JSON keep `scalebar_valid = False` and yield NaN centimeter metrics.

**Caveats specific to this model.**

- **The reported metric is not the one that matters.** `err_cm` is endpoint localization error. What propagates into every trait measurement is the error in the *bar length*, `| ||pred_p1 - pred_p0|| - ||gt_p1 - gt_p0|| | / ||gt_p1 - gt_p0||`, which is never computed. These are related but not equal — correlated endpoint displacements largely cancel in the length, anticorrelated ones compound. Compute the length error directly before quoting any accuracy figure.
- **Even the optimistic number exceeds the trait target.** Endpoint error of ~0.5-0.6% of bar length sits well above the 0.3% relative-error goal for traits, and scale error enters *multiplicatively* into every specimen in that tray. On current evidence, scale calibration — not landmark localization — is plausibly the dominant error term for unlabeled specimens. This deserves a direct measurement rather than an assumption.
- **~75 training clips** is a very small training set, and the val split is a taxonomic slice rather than a random one.
- **Output filename is misleading, not the checkpoint.** Both [013/sweeps/infer.py](../experiments/013-scalebar-training/sweeps/infer.py) and [018/sweeps/infer.py](../experiments/018-scalebar-recrop/sweeps/infer.py) load `checkpoints/exp013/u39iaei2/model.eqx`, so **`u39iaei2` produced all deployed `px_per_cm` values**. The file `fdpj3qnm_px_per_cm.json` is named after a different run and should be renamed before anyone else reads this tree.
- **Labeled specimens use human scale bars, unlabeled ones use predicted scale bars.** Any comparison between the two populations confounds trait-model error with scale-model error.

## 6. Training

[train.py](../../train.py). JAX + Equinox + Optax; data loading via Grain; experiment tracking via Weights & Biases; job submission via submitit to Slurm.

**Optimizer.** AdamW, weight decay 0.05, applied only to decoder parameters ([train.py:734](../../train.py#L734)).

**Schedules.** Three options ([train.py:713-732](../../train.py#L713-L732)): `cosine` (linear warmup + cosine decay), `wsd` (**Warmup-Stable-Decay**: linear warmup → constant plateau → linear decay to zero, [`wsd_schedule`](../../train.py#L616)), and `none` (constant).

**Configurations of the three runs discussed.** Shared: seed 17, batch size 256, weight decay 0.05, DINOv3 ViT-S/16 frozen, heatmap objective (`heatmap_size=64`, `sigma=1.0`), identical augmentation, 1 GPU.

| | `um3ukq2x` | `9a7jk34w` | `1ykzeqat` |
|---|---|---|---|
| condition | BioRepo train, no AL | + AL round 1 | + AL round 2 |
| `training_annotations` | none | `round1/annotations.json` | `round2/annotations.json` |
| learning rate | 3e-4 | 1e-2 | 1e-2 |
| schedule | none (constant) | wsd | wsd |
| total steps | 20,000 | 35,000 | 60,000 |
| warmup / decay steps | 2,000 / 18,000 | 1,750 / 3,500 | 3,000 / 6,000 |
| wall clock budget | 4 h | 6 h | 9 h |

**These three runs are not a controlled ablation** and must not be presented as one. Learning rate differs by 33x between the baseline and the AL runs, the schedule differs, and step count varies by 3x. Any difference in outcome confounds annotation set with optimization recipe. See section 8.

**Validation during training.** Every 1,000 steps, on Hawaii val and BioRepo val separately ([train.py:679](../../train.py#L679)). Logs 5 fixed images (same indices throughout training, for qualitative progress), 1 random image, and 1 worst-error image per dataset per step. Metrics are additionally split by **seen vs. unseen species** — species present in the training set vs. not — via [`get_training_species`](../../train.py#L588). Note that `seen_species` is populated **only for BioRepo**; Hawaii gets an empty set, so the seen/unseen breakdown is a BioRepo-only metric. That breakdown is the right generalization framing for the paper.

**Checkpointing.** Every 200 steps to `{ckpt_dpath}/{wandb_run_id}/model.eqx`; the checkpoint stores model config and objective config alongside weights so inference can reconstruct the model without a separate config file.

## 7. Active learning loop

This is the contribution the experiments are probing. Terminology matters here — it is a **hybrid uncertainty-diversity batch acquisition with a cost-aware set-cover reduction**, not plain uncertainty sampling.

**Pipeline** (documented in the repo README, implemented in [rank.py](../../rank.py)):

1. Train a model on the current labeled set L.
2. Run inference over the **unlabeled pool** U (53,790 beetle crops from CarabidImaging with no measurement annotations — see [data/biorepo.py:193](../../src/btx/data/biorepo.py#L193) for the `split="unlabeled"` path, which returns NaN targets and a zero `loss_mask` so the images are inference-only). Record `mean_entropy` and the ViT `[CLS]` embedding per beetle.
3. Rank and select a batch to annotate.
4. Annotate, append to L, retrain. Repeat.

**Selection algorithm**, in four stages:

- **Entropy normalization.** `mean_entropy` is converted to a **percentile rank in (0, 1]** via `scipy.stats.rankdata` ([rank.py:91](../../rank.py#L91)). This makes scores comparable across models with different logit scales, so an ensemble of runs can be combined.
- **Diversity via clustering.** K-means (k = 73, chosen to match the number of genera; `n_init=5`, `random_state=42`) on the `[CLS]` embeddings. Each cluster gets a **quota proportional to its size** (`max(1, round(csize/n * k * n_avg))`, `n_avg = 10`), and the highest-entropy members within each cluster are taken. This prevents the batch from collapsing onto one visually anomalous morphotype. The union across runs forms the **priority set** ([`select_priority`](../../rank.py#L104)).
- **Ensemble scoring.** When several models are available, a priority beetle's score is the **minimum** normalized entropy across runs ([`compute_scores`](../../rank.py#L150)) — a conservative rule requiring every model to be uncertain, not just one.
- **Cost-aware batch reduction.** Because annotation happens per tray, not per beetle, a **greedy weighted set cover** over group images selects the annotation batch: at each step pick the tray maximizing `sum(scores of uncovered priority beetles) / (n_beetles_in_tray ^ cost_alpha)` with `cost_alpha = 1.0`, i.e. normalizing fully by tray size to avoid paying for large trays ([`greedy_set_cover`](../../rank.py#L160)). Budget: `n_groups = 50` trays.

**The annotation-unit mismatch is the key methodological fact.** Round 2 selected 108 priority beetles, which lived in 50 trays containing 888 beetles total, of which 617 were annotated. Only **68 of the 617 new annotations (11%) are the uncertainty-selected beetles**; the rest are tray co-residents. The selection itself worked — priority beetles sit at the 98.8th percentile of pool entropy (median 3.762 vs. pool median 3.246) — but the realized label set is dominated by beetles chosen only by tray adjacency. Since trays are species-homogeneous, the effective granularity of the acquisition function is roughly **species-level, not specimen-level**. State this explicitly; it reframes what the experiment can conclude.

**Round composition.**

| | annotations | genera | species |
|---|---|---|---|
| BioRepo train base | 804 | 49 | 76 |
| AL round 1 | 324 | 22 | 30 |
| AL round 2 (new) | 617 | 22 | 37 |
| AL cumulative (round 2 file) | 941 | 35 | 64 |

Round 2's annotation file is **cumulative** — round 1's 324 records are a strict subset. So `9a7jk34w` trained on 804 + 324 = 1,128 BioRepo annotations and `1ykzeqat` on 804 + 941 = 1,745 (before the point-count validity filter).

Largest allocations: round 1 — Amara 47, Calosoma 45, Carabus 30, Pterostichus 29, Sphaeroderus 23, Dicaelus 20. Round 2 new — Pterostichus 159, Pasimachus 101, Cratacanthus 66, Cymindis 38, Dicaelus 35, Harpalus 34.

## 8. Inference and outputs

[inference.py](../../inference.py). Evaluation runs with augmentation disabled (deterministic resize + normalize only). A single fused forward pass produces, per specimen:

- `pred_coords_px`, `gt_coords_px` — endpoints in original-image space (8 floats each, flattened)
- `pred_length_cm`, `pred_width_cm`, `gt_length_cm`, `gt_width_cm`
- `length_line_err_cm`, `width_line_err_cm` — absolute trait error
- `sample_loss` — per-sample heatmap CE, reusing the training objective code
- `mean_entropy`, optionally per-channel entropy and full 4x64x64 softmax maps
- `cls_embedding` — frozen ViT `[CLS]` token, 384-d, used for the AL clustering

Written to Parquet with a fixed schema ([inference.py:36-75](../../inference.py#L36-L75)). Note the schema uses fixed-size `pl.Array` rather than `pl.List` deliberately, because Arrow LargeList is unreadable by most Parquet viewers.

## 9. Caveats to disclose

These are real and a careful reviewer will find them. Better to state them.

1. **The three runs confound annotations with optimization.** Learning rate, schedule, and step budget all differ alongside the annotation set. No causal claim about active learning is supported without a matched control: same recipe as `1ykzeqat`, 941 **randomly selected** BioRepo annotations instead of AL-selected ones. This is the single highest-value missing experiment.

2. **The train/val split is nondeterministic — it is redrawn differently on every process start.** This is the most serious issue in the pipeline and it invalidates cross-run comparison as currently performed. Three consecutive instantiations of the *same* config in a *single* process gave BioRepo val sizes 700, 700, 689 and Hawaii val sizes 131, 134, 130, with different member sets each time.

   Root cause: `_grouped_split` iterates over taxa from a `polars.group_by` result ([biorepo.py:58](../../src/btx/data/biorepo.py#L58), [hawaii.py:122](../../src/btx/data/hawaii.py#L122)). Polars does not guarantee group ordering unless `maintain_order=True`; five identical `group_by` calls produced four distinct taxon orderings. Because `val_group_imgs` accumulates across the loop and later taxa skip groups already claimed, the split depends on that ordering. The `seed=cfg.seed` on `.sample()` only fixes the shuffle *within* a taxon, not the order taxa are visited.

   Consequences: (a) the three runs were evaluated on different val sets (595 / 627 / 594 rows), which is why analyses here intersect to the 550 beetles common to all three; (b) the split drawn at training time differs from the one drawn at inference time, so **specimens trained on can appear in the evaluation set** — an uncontrolled leakage channel independent of caveat 3; (c) no run is reproducible from its config.

   Fix before rerunning: pass `maintain_order=True` to the `group_by` calls, or sort taxa explicitly before iterating, then assert the split hash matches a committed reference. Freezing the split to a checked-in manifest of beetle IDs per split is the more robust option and makes the paper's numbers auditable.

3. **Train/val leakage in the AL path.** 13 validation `beetle_id`s appear as `individual_id`s in the AL training annotations. [`_just_training_split`](../../src/btx/data/biorepo.py#L114) marks every AL row `split="train"` unconditionally with no check against the grouped val split. 2.2% of val — small, but it is a genuine defect, not a coincidence of IDs, and it should be fixed and re-run rather than disclosed.

4. **Evaluation coverage is thin relative to the labeling effort.** 34% of AL labels went to genera with zero val representation, and 78% went to species with zero val representation. Most of the annotation investment cannot be measured by the current val set.

5. **Scale-bar error propagates multiplicatively into every centimeter metric and is not properly characterized.** For labeled specimens the human annotation error is unmeasured. For unlabeled specimens the scale bar is model-predicted, and the only reported accuracy (~0.5-0.6% endpoint error, section 5) is both above the 0.3% trait target and not the quantity that actually propagates. Measure `px_per_cm` length error directly.

6. **Only relative trait error is reported.** Localization quality (per-endpoint distance) is computed but not analyzed, so a systematic translational bias in the predicted line would be invisible.

7. **Effects live in the mean, not the median.** Across every cut of the data, median percent error is essentially flat between runs while mean and p90 improve. Whatever the annotations are doing, they are shortening the error tail rather than improving typical accuracy — which matters because the 0.3% target is a typical-case goal. Report both statistics.

## 10. Software and reproducibility

| component | choice |
|---|---|
| framework | JAX + Equinox (`eqx.Module`, `eqx.filter_jit`, `eqx.partition` for freezing) |
| optimizer library | Optax (`adamw`, `join_schedules`) |
| data loading | Grain (`MapDataset`, `.mix`, `.random_map`, multiprocess prefetch) |
| dataframes | Polars |
| clustering | scikit-learn `KMeans` |
| config / CLI | tyro dataclass configs |
| runtime typing | beartype + jaxtyping (`@jaxtyped(typechecker=beartype.beartype)`) |
| cluster | Slurm via submitit, 1 GPU per job (OSC Ascend, `nextgen` partition) |
| tracking | Weights & Biases, project `beetle-traits` |
| Python | 3.12, environment managed by `uv` |

Model checkpoints are Equinox `.eqx` files containing weights plus model and objective configs.

## 11. Suggested figures

1. **Pipeline schematic** — tray photo → beetle crop → frozen ViT → deconv decoder → 4 heatmaps → soft-argmax → two line segments → cm via scale bar.
2. **Qualitative predictions** — GT vs. predicted segments overlaid, spanning the error range (code exists in [011 notebook](../experiments/011-round2-results/notebook.py#L393)).
3. **Per-genus error distribution** — box plots sorted by median, with a marker for genera present in training and a rule at the 0.3% target.
4. **Seen vs. unseen species generalization** — already computed during training.
5. **Entropy vs. error** — the AL premise, honestly plotted. Spearman rho ~= 0.12 on val; top-decile-entropy specimens carry ~1.4-1.7x the median error of bottom-decile.
6. **Active-learning curve** — error vs. number of annotations, with the random-selection control from caveat 1 as the comparison line.

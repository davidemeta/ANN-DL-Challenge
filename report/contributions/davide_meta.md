# Contribution report: Davide Meta (Kaggle `davidemeta04`)

Input for the team report (`report/main.tex`). Every item is backed by a notebook or a results file in the
repository (branch `davide/model`), with its path given. Offline scores are weighted F1 on the out-of-fold (OOF)
predictions of the 2,995 clean training images, on Elia's 5 folds unless stated, written **clean / shifted**
(shifted = the test-like validation copy: hue rotation on ~28% of images, blur on ~20%). Public = Kaggle public
leaderboard. Where given, ± is the standard deviation of the weighted F1 over the validation folds
(5 folds, run 6: 2 folds; `fold_std.py`, `fold_std.csv`); single-fold rows (fold 0) and Fatemeh's D (per-fold
scores not available locally) have none. Comparisons are paired (same folds and seeds): the fold std is much
larger than the paired differences, which are judged with the 0.005 margin and the bootstrap. Ready-to-paste LaTeX subsections: `davide_meta_sections.tex`.

## 1. What I worked on

1. **Family B, EfficientNetV2-S** (`tf_efficientnetv2_s.in21k_ft_in1k`): a pure-CNN family, different from the
   team's ConvNeXt and DINOv2 models, meant as a source of diverse errors for the ensemble. Runs 1-6, including the
   work on class 0 (*disturbed*).
2. **DINOv2 model D recipe checks**: 364 px and lower regularisation (E33), split-1 confirmation (E34): not confirmed.
3. Side checks on the team ensemble: *disturbed* analysis and inference-time corrections (sections 4-5).

## 2. Family B: EfficientNetV2-S (runs 1-6)

Shared recipe: AdamW lr 3e-4, weight decay 0.05, 1-epoch warm-up + cosine, batch 32, label smoothing 0.1,
dropout 0.2, drop-path 0.1, EMA of the weights (0.998), last-epoch weights (no best-epoch picking), any-angle
rotation + flips, D4 test-time augmentation (8 views), fp16.

Decision rules, fixed before each run: on fold 0 a step is kept if it gains >= 0.01 shifted and loses <= 0.01
clean; on 5 folds a variant must win by >= 0.005 (measured run-to-run noise: 0.004 clean / 0.002 shifted).
Sources: `families/B_effnetv2/DECISIONS.md`, `families/B_effnetv2/README.md`.

### Run 1: augmentation chosen by measured test shift (2026-11-27, T4, 125 min)
`notebooks/run1_augmentation_study.ipynb`, `results/run1_ablation.csv`. Greedy study on fold 0, 256 px, 30 epochs;
each step targets a shift measured on the test set (hue rotation, blur, brightness / off-centre targets).

| variant | offline | public |
|---|---|---|
| fold 0: rotation + flip (control) | 0.826 / 0.796 | -- |
| fold 0: + hue rotation (full circle, p 0.5) | 0.828 / 0.807 | -- |
| fold 0: + Gaussian blur (sigma 0.3-1.3, p 0.3) | 0.853 / 0.847 | -- |
| fold 0: + photometric + translation (kept as "no harm") | 0.845 / 0.838 | -- |
| 5-fold OOF, run 1 recipe | 0.827 ± 0.014 / 0.8285 ± 0.007 | 0.8475 |

- Blur is the largest single gain (+0.040 shifted). The clean/shifted gap closes (Elia's ConvNeXt-T baseline: 0.844 / 0.820).
- Validation F1 peaks at epochs 18-22 of 30: 30 epochs is too many.
- Hue-view TTA (image + its two RGB channel shifts) adds +0.002 for 3x test time: dropped.
- Confident learning on the OOF flags 128 images (4.3%) as likely mislabelled, 40 of them *disturbed*
  (`results/run1_label_noise.csv`).

### Run 2: resolution, label cleaning, MixUp (2026-11-28, RTX 5070 Ti, 39 min)
`notebooks/run2_resolution_cleaning_mixup.ipynb`, `results/run2_ablation.csv`. 20 epochs, fold-0 greedy study.

| variant | offline | public |
|---|---|---|
| fold 0: run 1 recipe, 20 epochs (control) | 0.835 / 0.8365 | -- |
| fold 0: + 320 px (upsampled from 256) | 0.854 / 0.857 | -- |
| fold 0: + drop the 128 flagged images (rejected) | 0.8645 / 0.860 | -- |
| fold 0: + MixUp 0.2 (rejected) | 0.855 / 0.848 | -- |
| 5-fold OOF, 320 px | 0.840 ± 0.010 / 0.8365 ± 0.013 | 0.8489 |

### Run 3: paired 5-fold comparison (2026-11-28, T4, 253 min)
`notebooks/run3_384px_5folds.ipynb`, `results/run3_comparison.csv`. The open effects (~0.005) are below fold-0
noise, so three variants are trained on all 5 folds with the same seeds and compared on the same 2,995 OOF images.

| variant | offline | public |
|---|---|---|
| 320 px (control, repeats run 2) | 0.8365 ± 0.014 / 0.8381 ± 0.009 | -- |
| 320 px, without the 128 flagged images | 0.8389 ± 0.014 / 0.8375 ± 0.012 | 0.8498 |
| **384 px, without the flagged images** | **0.8458 ± 0.021 / 0.8434 ± 0.023** | **0.8528** |
| average of the three | 0.8458 ± 0.013 / 0.8455 ± 0.015 | -- |

- Label cleaning does nothing on 5 folds: the fold-0 gain of run 2 was noise.
- 384 px gains +0.007 (uneven across folds: +0.030, -0.003, -0.022, +0.025, +0.007).
- The control repeats run 2 within 0.004 / 0.002, which sets the 0.005 margin.
- Public scores of runs 1-3 follow the OOF order (0.8475 < 0.8489 < 0.8528), with smaller gaps.
- **Final family B model**: `v2_384_clean` (`submissions/submission_run3.csv`). Shared with the team as the private
  Kaggle dataset `family-b-effnetv2s-run3` (OOF and test probabilities).

### Run 4: binary *disturbed* specialist (2026-11-30, T4, 79 min)
`notebooks/run4_disturbed_specialist.ipynb`, `analysis/eval_disturbed_specialist.py`, `results/run4_specialist.json`.
Why: with *disturbed* perfect, family B would go from 0.8458 to 0.898, the largest lever left. One binary
EfficientNetV2-S per fold (disturbed vs merging / in-between / barred / tight / loose, 384 px), combined with team
ensemble #1 as `log p0 += a * logit + b` (a, b by nested CV). Rule: >= +0.005 with a 90% bootstrap interval > 0.

| variant | offline | public |
|---|---|---|
| team ensemble #1 (V4 + E15 + D) | 0.8657 ± 0.019 / 0.8611 ± 0.015 | 0.8731 |
| + disturbed specialist | 0.8634 ± 0.020 / 0.8607 ± 0.015 | -- |

Gain -0.0014, CI [-0.0034, +0.0004]: rejected. The specialist ranks disturbed worse than the 10-class models (AUC
vs spirals 0.827 vs 0.913 for the team's p0): with ~145 positives per fold a binary model learns less than a
10-class one, where the other classes also teach what disturbed is not.

### Run 5: lower regularisation and layer-wise LR decay (2026-11-30, RTX 5070 Ti, 118 min)
`notebooks/run5_lowreg_llrd.ipynb`, `results/run5_comparison.csv`, `results/run5_config.json`. Why: in run 3 the
train loss (0.65) stays above the validation loss (0.52), a sign of too much regularisation. Against the run 3
recipe at 384 px (all 2,995 images), 5 folds, same seed.

| variant | offline | public |
|---|---|---|
| 384 px, run 3 recipe (control) | 0.8376 ± 0.009 / 0.8369 ± 0.011 | -- |
| label smoothing 0, dropout 0, drop-path 0.05 | 0.8330 ± 0.015 / 0.8339 ± 0.017 | -- |
| layer-wise LR decay (head lr 1e-3, decay 0.8 per depth) | 0.8284 ± 0.012 / 0.8295 ± 0.009 | -- |
| both | 0.8307 ± 0.010 / 0.8305 ± 0.012 | -- |

Both changes lower the OOF score, alone and together (LLRD the most, -0.008): rejected, family B closed. The
control is ~0.008 below run 3's 0.8458 / 0.8434 with the same recipe (run 3 showed label cleaning has no effect),
so at 384 px run-to-run variation can reach this size.

### Run 6: resolution and contrast stretch for *disturbed* (2026-12-01, T4, 151 min)
`notebooks/run6_disturbed_resolution_asinh.ipynb`, `results/run6_comparison.csv`. Why: tidal features are faint and
a few pixels wide. Folds 0-1 (72 disturbed). asinh stretch = per-image sky median subtracted, then
`asinh(10x)/asinh(10)`. Rule: AUC of p0 (disturbed vs rest) must rise by >= 0.02 on both views with no loss of
weighted F1.

| variant | offline | AUC p0 | public |
|---|---|---|---|
| folds 0-1: 384 px (control) | 0.8464 ± 0.012 / 0.8383 ± 0.010 | 0.929 / 0.932 | -- |
| folds 0-1: 512 px | 0.8395 ± 0.003 / 0.8443 ± 0.005 | 0.928 / 0.925 | -- |
| folds 0-1: 384 px + asinh | 0.8419 ± 0.015 / 0.8401 ± 0.026 | 0.925 / 0.930 | -- |
| folds 0-1: 512 px + asinh | 0.8444 ± 0.002 / 0.8472 ± 0.006 | 0.920 / 0.920 | -- |

No variant passes: neither more detail nor lifting faint features helps the model rank disturbed.

### Family B in the team blend
Adding B to team ensemble #1: about +0.0025 OOF, 90% CI [-0.0015, +0.0066], below the margin. Sajad's E27 found
the same (B3: -0.0006 / +0.0011). Family B is not in the final blend (C3).

## 3. DINOv2 model D: higher resolution and lower regularisation

### E33 (run on Kaggle as "E30", 2026-12-02, T4 x2, 253 min)
`families/dinov2_checks/E33_dinov2_r364_lowreg.ipynb`, `families/dinov2_checks/README.md`. Fatemeh's D recipe
(`vit_base_patch14_dinov2.lvd142m`, 252 px, 25 epochs, layer decay 0.75, lr 1e-4, label smoothing 0.1, drop-path
0.1, 8-view TTA), one change per variant, 5 folds of Elia's split, compared with D on the same folds (paired
bootstrap, 1000 resamples).

Why: DINOv2 is pre-trained up to 518 px while D trains at 252 px, and resolution was the only lever that helped
family B. Lower regularisation hurt EfficientNetV2-S (run 5) but D is a larger model, so it was tested too.

| variant | offline | public |
|---|---|---|
| D (Fatemeh, 252 px) | 0.8547 / 0.8507 | -- |
| **E33a: 364 px (26 x 26 patches)** | **0.8607 ± 0.016 / 0.8590 ± 0.013** | -- |
| E33b: label smoothing 0, drop-path 0.05 | 0.8581 ± 0.011 / 0.8559 ± 0.009 | -- |

- E33a vs D: +0.0061 / +0.0084, positive in 93% / 97% of bootstrap resamples; above the 0.005 margin on both views.
  Best single D variant of the team so far (E28a, arcsinh + EMA: 0.8600 / 0.8547).
- E33b vs D: +0.0034 / +0.0051, 79% / 89%: beats D on both views, below the margin on clean.
- Disturbed F1 unchanged (0.53-0.55).
- Cost: 364 px ~36 min train + 22 min test per fold (10.2 GB, no gradient checkpointing); low-reg ~17 + 12 min.

### E34: split-1 confirmation (2026-12-02, T4 x2, 212 min)
`families/dinov2_checks/E34_dinov2_r364_lowreg_split1.ipynb`. Same code on split 1 (StratifiedKFold seed 1),
compared with D on split 1 (E25), because E28a's +0.005 on Elia's split vanished on split 1. Rule: confirmed only
if it beats D split 1 on both views.

| variant (split 1) | offline | public |
|---|---|---|
| D split 1 (E25) | 0.8571 / 0.8557 | -- |
| 364 px | 0.8568 ± 0.015 / 0.8557 ± 0.018 | -- |
| label smoothing 0, drop-path 0.05 | 0.8536 ± 0.014 / 0.8541 ± 0.018 | -- |

Neither is confirmed: 364 px vs D -0.0002 / -0.0001 (bootstrap positive 47% / 49%), low-reg -0.0035 / -0.0016.
Averaged over both splits the 364 px gain is ~+0.003 / +0.004, below the margin, at 2.4x the training cost.
The split-0 gain was split luck, as for E28a. D stays at 252 px; no blend check. Lesson for the report: a single
split can show ~0.006 of spurious gain, so the team's two-split confirmation rule is necessary.

## 4. Class 0 *disturbed*: analysis without training

`families/B_effnetv2/analysis/`, `analysis/disturbed_brief.md`, `ensemble/inference_time/`.

- Not random: on the team OOF disturbed has precision 0.66, recall 0.49, F1 0.562, AUC of p0 0.931.
- Threshold / bias on p0: best disturbed F1 0.571; weighted F1 never higher.
- Hand-crafted structure (asymmetry, contour and arm measures, pitch angle, anomaly score) + stacker: at most
  +0.0011 on B, -0.0001 on the team. Frozen-feature local specialists: at most +0.0007 on B, -0.0017 on the team.
- Of the 182 disturbed, 48 look like spirals and 36 like smooth ellipticals (the team finds 3 of these 36).
- Visual check of the team's errors (`ensemble/inference_time/results/sheets/`): images labelled *loose* and
  predicted *disturbed* mostly show tidal tails or one-sided arms; images labelled *disturbed* and predicted
  *loose* mostly look like ordinary symmetric spirals. The two error sets mirror each other: the labels
  (volunteer votes) are noisy in both directions, which is the ceiling on this class.

## 5. Inference-time checks on the team ensemble (2026-12-01, CPU)

`ensemble/inference_time/README.md`. Base: team ensemble #1 (0.8657 / 0.8611, public 0.8731).

| variant | offline | public |
|---|---|---|
| ensemble #1 | 0.8657 ± 0.019 / 0.8611 ± 0.015 | 0.8731 |
| + 10 per-class logit biases (nested CV) | 0.8618 ± 0.014 / 0.8570 ± 0.012 | -- |
| + EM prior correction (Saerens et al., 2002) | -- | 0.8733 |

The biases change sign across folds (overfitting). The test class proportions estimated by EM equal the OOF ones
within ~1 point (146 / 14,736 labels change): the test differs in the images, not in the class proportions.

## 6. Proposal for the 3-page team report

The rules ask for experiments that shaped the final solution, failed ones only if motivated. From my work:
- one subsection on family B (runs 1-3 compressed; runs 5-6 in one sentence);
- one subsection on *disturbed* (specialist + resolution/asinh + label-noise evidence) as a motivated failure;
- one subsection on E33/E34 (364 px DINOv2): gain on split 0, not confirmed on split 1, a motivated failure that shows why the two-split rule matters;
- the inference-time checks as one sentence in the closing comparison.

## 7. For the appendix

- **Team contributions** (one line): *Davide Meta: EfficientNetV2-S family (augmentation study by measured test
  shift, resolution, paired 5-fold comparisons, disturbed specialist; runs 1-6), disturbed-class and
  inference-time analyses, DINOv2 364 px / low-regularisation study (E33, E34).*
- **Use of AI**: mandatory section; the wording is to be agreed by the team.

## 8. Notebooks for the zip

The rules require fully executed notebooks with visible outputs. The repository copies have no outputs (they are
the versions imported into Kaggle), so the executed versions must be downloaded from Kaggle:
- run 3 (`v2_384_clean`, final family B model);
- E33 and E34, only if the DINOv2 subsection stays in the report;
- run 4 and run 6 if the disturbed subsection stays in the report.

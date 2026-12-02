# Family B - EfficientNetV2-S: study and decisions

Notebook: `notebooks/run1_augmentation_study.ipynb` (Kaggle, inputs `an2dl2627-data` + `batchsize4-shared-split`).
Data, folds and shifted validation are the team's shared ones (Elia, `eda/elia/`, branch
`elia/exploration`); nothing here recomputes them.

## 1. What the data is

- 4,328 train + 14,736 test images, 256x256 RGB, 10 galaxy classes. After removing the 1,328 copies
  (996 brightened with swapped labels 2<->3 / 5<->6, 332 with a pasted alien and a random label),
  the empty and the broken image: **2,995 clean images**. 3,000 non-copy train images + 14,736 test
  = 17,736, the size of **Galaxy10 DECaLS**: same image source and the same 10 classes.
- Clean class shares (%): 0 disturbed 6.1, 1 merging 10.5, 2 round smooth 14.9, 3 in-between 11.5,
  **4 cigar 1.9**, 5 barred spiral 11.6, 6 tight spiral 10.3, 7 loose spiral 14.8,
  8 edge-on no bulge 8.0, 9 edge-on bulge 10.6. Weighted F1 -> no class re-weighting.
- 126 clean images (4.2%) have a suspicious label (`review`, linear-probe disagreement), mostly
  classes 0 and 7. Kept; label smoothing 0.1 is the only noise defence.

## 2. How the test differs (Elia's notebooks 00/02 + checks done here)

| difference | evidence | in the shifted validation? |
|---|---|---|
| **hue rotation** about +-120 deg on ~28% of the test | 99.7% of tinted cores restored by a hue rotation; fit of the full hue histogram (Elia 02) | yes (28%, +-100-140 deg) |
| **mild blur** sigma 0.6-1.0 on ~20% | fit of the sharpness distribution (Elia 02) | yes (20%) |
| galaxies look ~6% larger | **explained by the blur**: the same measure on the shifted copy of the clean set reproduces the test quantiles | - (no real size shift: no zoom augmentation) |
| **more off-centre targets** (75th pct offset 8.2 px vs 3.8; 95th 20 vs 16) | not reproduced by the shifted copy (3.9 / 16.7): a real difference | **no** |
| **wider sky level / brightness range** (sky 5th-95th pct 14-34 vs 20-28; mean 5th pct 27 vs 35) | not reproduced by the shifted copy | **no** |
| slightly grainier sky on a few % of the test | upper tail of sky noise 8.3 vs 7.7 | no |

Colour carries some class information (core colour alone: weighted F1 0.22 vs 0.04 for the
majority class; shape features alone 0.39, together 0.47), so colour cannot simply be thrown away.

A hue rotation of exactly +-120 deg **is a cyclic shift of the RGB channels** (checked: max pixel
difference 0.0; +120 = roll channels by +1).

Reference result (Elia, ConvNeXt-Tiny 256, flips/90-degree rotations only, 20 epochs): OOF weighted
F1 **0.844 clean / 0.820 shifted**, Kaggle public **0.832**. The public score falls between the two:
the shifted validation is a slightly pessimistic but good proxy. Weakest classes: 0 disturbed (0.47),
7 loose spiral (0.75), 6 tight spiral (0.77), 4 cigar (0.77).

## 3. Literature (context only: general-purpose weights, no external labels)

- Galaxy10 DECaLS papers report ~87-90% accuracy for fine-tuned EfficientNet / ResNet and up to
  95.5% for D16-equivariant CNNs, but they train on ~14k labelled images; with 2,995 these numbers
  are not a target.
- Rotation equivariance helps on this dataset (D16 > D4 > plain CNN): any-angle rotation in
  training + D4 TTA is the cheap version of it.
- CNNs are not robust to hue shifts; hue augmentation recovers most of it without hurting clean data.

## 4. Decisions

- **Backbone** `tf_efficientnetv2_s.in21k_ft_in1k` (pure CNN, MBConv + SE): different design from the
  ConvNeXt families -> different errors for the team ensemble. Native 256 px.
- **Recipe**: AdamW lr 3e-4, wd 0.05, warmup 1 epoch + cosine, 30 epochs, batch 32, label smoothing
  0.1, drop 0.2 / drop-path 0.1, zero-initialised head, EMA 0.998 with warmup, last-epoch weights
  (no best-epoch picking), fp16 on T4.
- **Augmentation chosen by measurement, not by taste** (stage 1 of the notebook, fold 0): start from
  any-angle rotation + flip, then add one step at a time and keep it only if it passes the team rule:
  1. hue rotation (p 0.5, full circle): keep if shifted F1 +>=0.01 and clean -<=0.01;
  2. Gaussian blur (p 0.3, sigma 0.3-1.3): same rule;
  3. photometric (brightness, contrast, sky offset, light noise) + translation +-4%: these target
     shifts that the shifted validation does **not** contain, so it cannot reward them; keep if they
     cost <=0.01 on both validations ("no harm").
  Differences below ~0.01 on one fold are noise (Elia's folds spread 0.02 clean / 0.03 shifted).
- **Hue-view TTA**: average over the image and its two channel shifts (= +-120 deg hue). It makes the
  prediction exactly invariant to a +-120 deg rotation, at the price of part of the colour cue.
  Per-view logits are saved and three weightings are compared on OOF. Caveat: the shifted validation
  uses the same mechanism, so it flatters this TTA. Both submissions are written (plain D4 and the
  best hue-TTA); the **Kaggle public score decides**.
- **Outputs for the team**: `oof.csv` (Elia's format: `p{c}_clean`, `p{c}_shifted`), `test_probs.npy`
  (folds, 14736, 10), raw per-view logits, `experiments_log.csv` rows in Elia's columns.

## 5. Run 1 results (2026-11-27, T4, 125 min)

Notebook `notebooks/run1_augmentation_study.ipynb`, logs in `results/experiments_log.csv` / `results/run1_ablation.csv`.

| fold-0 step | F1 clean | F1 shifted | decision |
|---|---|---|---|
| control (rotation + flip) | 0.826 | 0.796 | - |
| + hue rotation | 0.828 | 0.807 | kept (+0.011) |
| + blur | 0.853 | 0.847 | kept (+0.040) |
| + photometric + translation | 0.845 | 0.838 | kept as "no harm" (-0.0095) |

5-fold OOF (D4 TTA): **0.827 clean / 0.8285 shifted** (Elia ConvNeXt-T: 0.844 / 0.820). The shift is
handled (shifted ≈ clean); clean is ~0.017 below the ConvNeXt baseline.

Error analysis on the OOF:
- validation F1 peaks at epochs 18-22, then drifts down -> 30 epochs is too many;
- hue-view TTA: +0.002 for 3x test time -> not worth it once hue augmentation is in training;
- main confusions: tight <-> loose spiral (85), disturbed <-> loose (56), barred <-> loose (52),
  disturbed -> in-between smooth (22): fine morphology;
- class 0 is under-predicted (4.5% predicted vs 6.1% true), but nested per-class multipliers gain only
  +0.002 -> no post-processing;
- confident learning on the OOF (p(label) < 0.05, other class > 0.7): **128 images (4.3%)**, 40 of
  them *disturbed* (22% of the class), 31 *loose spiral*; a visual check shows mostly real label errors
  (smooth ellipticals labelled *disturbed*, an edge-on labelled *loose spiral*). List:
  `results/run1_label_noise.csv`. The OOF probabilities come from models that never saw the image; using them
  to drop training images leaks fold labels only at second order (standard practice).

## 6. Run 2 (`notebooks/run2_resolution_cleaning_mixup.ipynb`)

### Plan

20 epochs, no hue-view TTA, run-1 recipe as control. Fold-0 greedy study with the team rule, then the
4 other folds:
1. **resolution 320** (upsampled from 256): EfficientNetV2-S is pretrained at 300-384 px and the
   remaining errors are about small structures (arms, bars);
2. **drop the 128 likely-mislabelled images from training** (validation untouched);
3. **MixUp 0.2**: regularisation against late-epoch overfitting and label noise.

Speed: in run 1, reading the PNGs took 17 of the 125 minutes (468 s for the clean set + shifted copy,
572 s for the test, ~13-26 images/s: `/kaggle/input` is latency-bound). Run 2 reads with 32 threads,
reads each clean image once and builds the shifted copy from it (pixel-identical to `C.load_shifted`,
asserted in the notebook).

Not in run 2, on purpose:
- **pseudo-labelling the test set**: the playbook (Part 0, §0.5b) makes it conditional on a forum
  answer about unlabelled test use, and schedules it at the end (Dec 4-5) with per-fold
  cross-family teachers, calibrated thresholds and soft labels;
- **ensemble with Elia's ConvNeXt** (different errors, likely the largest gain): needs his
  `oof.csv` / `test_probs.npy`, done in the ensemble stage;
- rotation-by-45° TTA: same reasoning as hue TTA, small gains once rotation is in training.

### Run 2 results (2026-11-28, RTX 5070 Ti, 39 min)

| fold-0 step | F1 clean | F1 shifted | decision |
|---|---|---|---|
| control (run-1 recipe, 20 epochs) | 0.835 | 0.8365 | - |
| + resolution 320 | 0.854 | 0.857 | kept (+0.020) |
| + drop the 128 likely-mislabelled images | 0.8645 | 0.860 | rejected (+0.004 shifted, rule needs +0.01; clean +0.010) |
| + MixUp 0.2 | 0.855 | 0.848 | rejected (-0.009) |

5-fold OOF (320 px, D4 TTA): **0.840 clean / 0.8365 shifted** (run 1: 0.827 / 0.8285).
- Gains on every class but one: cigar 0.74 -> 0.81, tight +0.03, merging +0.03, in-between +0.02,
  loose +0.02; tight <-> loose confusions 85 -> 76. Every shift subgroup improves except hue + blur
  together (165 images, 0.80 -> 0.79, noise).
- **Disturbed drops** (0.53 -> 0.50 clean, 0.54 -> 0.49 shifted) and is under-predicted (4.1% of OOF
  and 3.7% of test predictions vs 6.1% true). A class-0 multiplier fitted by nested CV does not help
  (0.8387 vs 0.8401).
- Averaging run 1 and run 2 does not help (0.838): the two agree on 92% of the images.
- Validation F1 (EMA, no TTA) peaks at epochs 10-16; the last epoch is 0.005-0.012 lower.

## 7. Run 3 (`notebooks/run3_384px_5folds.ipynb`)

The open questions (label cleaning, 384 px) are effects of +0.005..0.01, below the fold-0 noise, so
run 3 trains **three variants on all 5 folds** with the same seeds (paired comparison on 2,995 OOF
images) instead of a fold-0 greedy study. 20 epochs (the peak at 10-16 of 20 follows the cosine
schedule: run 1 peaked at 18-22 of 30, and the fold-0 20-epoch control was not better than 30),
validation every epoch.

| variant | resolution | training set |
|---|---|---|
| `v0_320` | 320 | all clean images (control = run-2 recipe, also measures run-to-run noise) |
| `v1_320_clean` | 320 | minus the 128 likely-mislabelled images (validation never filtered) |
| `v2_384_clean` | 384 | minus the 128 likely-mislabelled images |

Read: v1 vs v0 = label cleaning, v2 vs v1 = resolution 384, v0 vs run 2 = seed/run noise.
`submission.csv` = `v0` unless another candidate (the two variants or the average of the three) beats
it by >= 0.005 on the mean of clean and shifted OOF F1 without collapsing class 4; a single variant is
preferred to the average. This replaces the team rule for this choice: +0.01 shifted on one fold was
made for shift augmentations. Every candidate writes its own OOF / test probabilities / submission.

### Run 3 results (2026-11-28, Kaggle T4, 253 min)

Logs in `results/experiments_log.csv` / `results/run3_comparison.csv`; full outputs in `outputs/B_effnetv2s_run3/`.

| candidate | OOF F1 clean | OOF F1 shifted | mean | vs v0 |
|---|---|---|---|---|
| `v0_320` (control) | 0.8365 | 0.8381 | 0.8373 | - |
| `v1_320_clean` | 0.8389 | 0.8375 | 0.8382 | +0.001 (public 0.8498, submitted 2026-12-02) |
| **`v2_384_clean`** | **0.8458** | **0.8434** | **0.8446** | **+0.007** -> `submissions/submission_run3.csv` |
| average of the three | 0.8458 | 0.8455 | 0.8457 | +0.008 |

- **Run-to-run noise**: `v0` repeats run 2 and moves by 0.004 clean / 0.002 shifted (0.8401 / 0.8365
  -> 0.8365 / 0.8381). The 0.005 margin was the right size.
- **Label cleaning does nothing**: v1 - v0 per fold (mean of clean and shifted) +0.011, -0.005,
  -0.015, +0.013, -0.002; *disturbed* 0.505 -> 0.485. The +0.010 seen on fold 0 in run 2 was noise;
  the 128 flagged images are probably hard-but-correct cases as much as label errors.
  **Dropped from the recipe.**
- **384 px helps, unevenly**: since v1 ≈ v0, v2 vs v0 measures the resolution. Per fold +0.030,
  -0.003, -0.022, +0.025, +0.007: above the margin on OOF, carried by folds 0 and 3. D4 TTA gains
  more at 384 (fold 0: 0.828 -> 0.878 vs 0.822 -> 0.846 at 320).
- The average of the three is within noise of v2 (+0.001; cigar 0.807 vs 0.79) -> single variant kept.
- Per class (mean of clean and shifted, v2): disturbed **0.52**, loose 0.74, tight 0.78, cigar 0.79,
  all others >= 0.86. *Disturbed* is still under-predicted (3.6% of test predictions vs 6.1% true).
- Vs Elia's ConvNeXt-T (0.844 / 0.820): equal on clean, **+0.023 on shifted**.
- **Kaggle public: 0.8528** (team on 2026-11-29: Elia ConvNeXt-T ref 0.865, Sajad DINOv2-L
  ensembles 0.873, Fatemeh best 0.8747; family B is the weakest single model), above both OOF scores (0.8458 / 0.8434): the
  shifted validation stays a slightly pessimistic proxy, as for Elia's model. Public scores of the
  three runs: run 1 0.8475, run 2 0.8489, run 3 0.8528 -> same order as the OOF, with smaller gaps
  (OOF +0.017 run 1 -> 3, public +0.005: the public set is a subset of the test, a few thousandths of
  noise). OOF stays the selection criterion.
- Validation F1 (EMA, no TTA) peaks at epochs 15-18 of 20: 20 epochs kept.
- Time: test prediction takes 5.8 min per model at 320 and 8.4 at 384, ~110 of the 253 min.
  Comparison runs should predict the test only for the winner.

Next: 384 px **without** label cleaning (simpler, nothing lost), and work on *disturbed*.

## 8. Class 0 *disturbed* and run 4: binary specialist (`notebooks/run4_disturbed_specialist.ipynb`)

**Why disturbed.** It is the biggest lever left: with disturbed perfect, the run 3 OOF would go from 0.8458
to **0.898** (tight/loose perfect: 0.8726; cigar perfect: 0.8539). Full analysis, written so it can be
handed to someone else: `analysis/disturbed_brief.md`.

**What the analysis on the OOF found (2026-11-29/30)**
- *Labels*: according to the Galaxy10 compilation code (DES notebook; the DECaLS rules not checked here), disturbed comes from Galaxy Zoo votes for tidal debris or a
  major/minor disturbance with few merger votes, a question asked of every galaxy. So it behaves as an
  **attribute on top of a morphology**, not a morphology of its own. In a generic embedding (ConvNeXtV2)
  it has the weakest neighbourhood structure of all classes (kNN lift 1.9x).
- *Sub-groups of the 182*: 76 found (small, blue, irregular); 48 look like spirals (predicted loose or
  barred); 36 look like smooth ellipticals (nothing visible even with an asinh stretch; team #1 finds 3
  of 36); 22 other.
- *Team ensemble #1* (OOF 0.8657 / 0.8611, public 0.8731): disturbed F1 0.562. The disturbed <-> loose
  border is symmetric (32 disturbed called loose, 35 loose called disturbed). 83 of the 182 are missed
  by both family B and the team. On the 40 images where the two models disagree between 0 and 7, B is
  right 20 times and the team 18 times: even choosing perfectly in those cases would add only +0.007.
- *Tried, none passes the 0.005 rule*: nested-CV logit bias on class 0 (-0.001); entropy as an
  anomaly score (AUC 0.73 vs 0.92 for p0); CAS asymmetry (AUC 0.54 vs loose); contour and arm
  measures with a stacker (+0.0011 on B, -0.0001 on the team); frozen-feature local specialists
  (at most +0.0006); blending B with the team (+0.0025, 90% CI [-0.0015, +0.0066]).

**Run 4 design.** One binary EfficientNetV2-S per fold (384 px, 20 epochs, run 3 augmentation, BCE
with pos_weight 3, soft targets 0.05/0.95), trained only on disturbed vs the classes it is confused with
(1 merging, 3 in-between, 5 barred, 6 tight, 7 loose); all 182 disturbed kept (a smooth core can be a
valid positive, since tidal debris counts). Validation scores every image of the fold (clean and
shifted, D4 TTA). Combination, evaluated locally with `analysis/eval_disturbed_specialist.py`: on images whose
team top class is in {0, 1, 3, 5, 6, 7}, `log p0_team += a * specialist_logit + b`, with `a, b` chosen by
nested CV. Success fixed in advance: >= +0.005 on the mean of clean and shifted weighted F1 with a
paired-bootstrap 90% interval above 0, one run only.

### Run 4 results (2026-11-30, Kaggle T4, 79 min)

Outputs in `outputs/B_disturbed_specialist/` (not committed).

| | team #1 | team #1 + specialist |
|---|---|---|
| weighted F1 clean | 0.8657 | 0.8634 |
| weighted F1 shifted | 0.8611 | 0.8607 |
| disturbed F1 clean | 0.562 | 0.548 |
| spiral-looking disturbed found | 16 / 48 | 15 / 48 |

- Gain **-0.0014**, bootstrap 90% [-0.0034, +0.0004]: **FAIL**, no submission written. The nested CV
  gives the specialist a small weight in every fold (a = 0.1-0.3).
- The specialist ranks disturbed worse than the 10-class models: OOF AUC vs spirals 0.827 (family B p0
  0.892, team p0 0.913), unstable across folds (0.79-0.89). Inside each class the team predicts, it finds
  the hidden disturbed worse than the team's own p0: loose 0.716 vs 0.808, barred 0.800 vs 0.917,
  in-between 0.539 vs 0.714. Its correlation with the team (0.34) is low because it is noisier, not
  because it knows something else. With ~145 positives per fold a binary model learns less than a
  10-class one, where the other classes also teach what disturbed is not.

**Decision: work on disturbed stops here.** Every targeted attempt stays below the margin; the limit
looks like the labels and the image resolution, not the model. Effort moves to the training recipe,
which acts on every class (run 5: reduced regularisation and layer-wise learning rates).

## 9. Run 5 (`notebooks/run5_lowreg_llrd.ipynb`) and end of family B

**Why.** The organisers' hints on regularisation and fine-tuning: in run 3 the train loss (0.65)
stays above the validation loss (0.52), a sign of under-fitting from too much regularisation.
Run 5 tests the two fixes separately on all 5 folds, against the run 3 recipe at 384 px (`v0_384`):

- `v1_lowreg`: label smoothing 0.1 -> 0, dropout 0.2 -> 0, drop path 0.1 -> 0.05;
- `v2_llrd`: layer-wise LR decay (head 1e-3, decay 0.8 per depth, stem 6.3e-5);
- `v3_lowreg_llrd`: both together.

### Run 5 results (2026-11-30, RTX 5070 Ti, 118 min)

Logs in `results/run5_comparison.csv`, `results/run5_config.json`, `results/run5_experiments_log.csv`;
outputs in `outputs/B_effnetv2s_run5/` (not committed). All 2,995 clean images (no label cleaning),
384 px, 20 epochs, same seed for every variant.

| candidate | OOF F1 clean | OOF F1 shifted | mean | vs v0 (clean / shifted) |
|---|---|---|---|---|
| `v0_384` (run 3 recipe, control) | 0.8376 | 0.8369 | 0.8373 | - |
| `v1_lowreg` | 0.8330 | 0.8339 | 0.8335 | -0.0046 / -0.0030 |
| `v2_llrd` | 0.8284 | 0.8295 | 0.8290 | -0.0092 / -0.0074 |
| `v3_lowreg_llrd` | 0.8307 | 0.8305 | 0.8306 | -0.0069 / -0.0064 |
| average of the four | 0.8368 | 0.8396 | 0.8382 | -0.0008 / +0.0027 |

**Result.** Both changes lower the OOF weighted F1 compared with the run 3 recipe, alone and
together (LLRD the most, -0.008 on the mean), so neither is kept. The control `v0_384` (0.8376 / 0.8369)
is below run 3 `v2_384_clean` (0.8458 / 0.8434) although run 3 showed label cleaning has no effect:
same recipe, different run, so a gap of this size is within run-to-run variation at 384 px.
Run 3 `v2_384_clean` (0.8458 / 0.8434, public 0.8528) stays the best family B model.

**Decision: family B stops here.** Five runs took the model from 0.827 to 0.8458 OOF (the gain comes
from 20 epochs and 384 px); label cleaning, MixUp, a disturbed specialist and the recipe changes of
run 5 bring nothing. In the team blend family B adds about +0.0025, not significant. Its OOF
predictions and submissions stay available for the team ensemble.

## 10. Last check on *disturbed*: resolution and contrast stretch (`notebooks/run6_disturbed_resolution_asinh.ipynb`)

**Why.** On the team OOF disturbed has precision 66%, recall 49%, F1 0.56 and AUC of p0 0.93: far
from random, but moving the decision threshold never gives more than F1 0.571 (any bias on p0 trades
precision for recall one to one), so the model has to rank disturbed better. Resolution is the only
change that ever helped family B, and tidal features are faint and a few pixels wide in the native
256 px images. Two levers, on folds 0-1 only (72 disturbed in 1,198 validation images), run 3 recipe:
- 512 px input (2x native; at 512 px each batch of 32 runs as 2 x 16 with gradient accumulation);
- asinh stretch: per image the sky level (median) is subtracted, then `asinh(10 x) / asinh(10)` lifts
  the faint parts; applied after augmentation, on train and validation alike.

Rule fixed in advance: a variant goes to 5 folds only if the AUC of p0 (disturbed vs rest) rises by
at least 0.02 on both clean and shifted with no loss of weighted F1.

### Results (2026-12-01, Kaggle T4, 151 min)

| variant | weighted F1 clean / shifted | disturbed F1 clean / shifted | AUC p0 clean / shifted | AUC vs spirals clean / shifted |
|---|---|---|---|---|
| `v0_384` (control) | 0.8464 / 0.8383 | 0.569 / 0.541 | 0.929 / 0.932 | 0.909 / 0.914 |
| `v1_512` | 0.8395 / 0.8443 | 0.496 / 0.483 | 0.928 / 0.925 | 0.902 / 0.899 |
| `v2_384_asinh` | 0.8419 / 0.8401 | 0.538 / 0.574 | 0.925 / 0.930 | 0.905 / 0.913 |
| `v3_512_asinh` | 0.8444 / 0.8472 | 0.541 / 0.513 | 0.920 / 0.920 | 0.892 / 0.893 |

- **No variant passes**: the AUC of disturbed goes down in all three (-0.001 to -0.012) and the
  disturbed F1 does not rise.
- 512 px raises the shifted F1 a little (+0.006 / +0.009) and lowers the clean one; the mean gain of
  `v3` is +0.003 on 2 folds, below the 0.005 margin, at almost twice the training time.

**Decision.** Neither more detail (512 px) nor lifting the faint parts (asinh) helps the model find
disturbed. With the specialist (section 8), the structure measures and the threshold study, every
reasonable lever has been tried: the limit is the labels of this class, not what the model can see.
Work on disturbed is closed.

Sources: Elia's notebooks `eda/elia/00-03` and `families/elia/10_baseline.ipynb`;
[Scaling Laws for Galaxy Images](https://arxiv.org/abs/2404.02973);
[E(2) Equivariant Neural Networks for Robust Galaxy Morphology Classification](https://arxiv.org/abs/2311.01500);
[Learning Color Equivariant Representations](https://arxiv.org/abs/2406.09588).

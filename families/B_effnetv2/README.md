# families/B_effnetv2

Family B: `tf_efficientnetv2_s.in21k_ft_in1k` fine-tuned on the team's shared split (Elia's
`folds.csv`, 2,995 clean images), scored on the clean and the **shifted** (test-like) validation.

**Status: closed.** Best model: run 3 `v2_384_clean`, 5 fold models at 384 px, D4 TTA
(`submissions/submission_run3.csv`). Its OOF predictions and test probabilities are in the team's
private Kaggle dataset `family-b-effnetv2s-run3`. Full study, numbers and reasons: `DECISIONS.md`.

## Results of every run (for the report)

Weighted F1 on the out-of-fold predictions of the 2,995 clean images (clean / shifted), D4 TTA.
Differences below ~0.005 are noise (0.005 margin rule, `DECISIONS.md`).

| run | date, GPU, time | what was tested | result | decision | DECISIONS |
|---|---|---|---|---|---|
| 1 | 11-27, T4, 125 min | augmentation study on fold 0 (hue, blur, photometric), then 5 folds, 30 epochs, 256 px | **0.827 / 0.8285**; hue-view TTA 0.8299 / 0.8303 (noise) | hue + blur + photometric kept; 128 likely mislabelled images listed | 5 |
| 2 | 11-28, RTX 5070 Ti, 39 min | 20 epochs, 320 px; label cleaning and MixUp on fold 0 | **0.840 / 0.8365** | 320 px kept; cleaning and MixUp rejected | 6 |
| 3 | 11-28, T4, 253 min | 320 / 320 without noisy labels / 384 without noisy labels, 5 folds | **0.8458 / 0.8434**, public **0.8528** | 384 px kept (+0.007); label cleaning gives nothing | 7 |
| 4 | 11-30, T4, 79 min | binary *disturbed* specialist, combined with the team OOF (nested CV) | team 0.8657 / 0.8611 -> 0.8634 / 0.8607 (**-0.0014**) | rejected | 8 |
| 5 | 11-30, RTX 5070 Ti, 118 min | reduced regularisation and layer-wise LR decay, separate variants, 5 folds | control 0.8376 / 0.8369; lowreg -0.004, LLRD -0.008, both -0.007 | rejected; family closed | 9 |
| 6 | 12-01, T4, 151 min | 512 px and asinh contrast stretch, folds 0-1, judged on the AUC of *disturbed* | AUC of disturbed -0.001 to -0.012, no gain | rejected; *disturbed* closed | 10 |

Analyses on the OOF predictions, no training (`analysis/`; details in `DECISIONS.md` section 8 and
`analysis/disturbed_brief.md`):

| analysis | result |
|---|---|
| per-class errors, tight vs loose, cigar | the biggest lever is class 0 *disturbed* (perfect disturbed: 0.8458 -> 0.898) |
| logit bias / threshold on disturbed (team OOF) | best disturbed F1 0.571 vs 0.562; weighted F1 never higher |
| asymmetry, anomaly score, pitch angle, axis ratio | AUC well below the CNN's own p0; stackers add nothing |
| contour and arm measures + stacker | +0.0011 on family B, -0.0001 on the team blend |
| frozen-feature local specialists (disturbed vs loose) | at most +0.0007 on B, -0.0017 on the team |
| family B in the team blend | about +0.0025, not significant |

## Folder layout

| path | what it is |
|---|---|
| `DECISIONS.md` | EDA summary, test-shift analysis, decisions, results and reasons of runs 1-6 |
| `notebooks/run1_augmentation_study.ipynb` | run 1: augmentation study on fold 0, then 5 folds (30 epochs, hue-view TTA) |
| `notebooks/run2_resolution_cleaning_mixup.ipynb` | run 2: 20 epochs, 320 px, label cleaning / MixUp study |
| `notebooks/run3_384px_5folds.ipynb` | run 3: three variants on 5 folds (best: `v2_384_clean`) |
| `notebooks/run4_disturbed_specialist.ipynb` | run 4: binary disturbed specialist per fold (disturbed vs merging / in-between / barred / tight / loose) |
| `notebooks/run5_lowreg_llrd.ipynb` | run 5: reduced regularisation and LLRD as separate variants on 5 folds (Kaggle, Colab, local) |
| `notebooks/run6_disturbed_resolution_asinh.ipynb` | run 6: 512 px and asinh stretch vs 384 px on folds 0-1 |
| `analysis/eval_disturbed_specialist.py` | run 4 evaluation: specialist + team OOF, nested CV, paired bootstrap, 0.005 rule |
| `analysis/disturbed_structure.py`, `analysis/eval_disturbed_structure.py` | contour and arm measures + stacker on the OOF |
| `analysis/disturbed_patches.py`, `analysis/eval_disturbed_patches.py` | frozen-feature local specialists, disturbed vs loose |
| `analysis/disturbed_brief.md` | self-contained write-up of the disturbed problem (data, errors, attempts, numbers) |
| `results/experiments_log.csv` | runs 1-3 in Elia's log format (fold-0 studies, 5 folds, OOF) |
| `results/run1_ablation.csv`, `results/run2_ablation.csv` | fold-0 studies of runs 1 and 2 (kept / rejected steps) |
| `results/run1_label_noise.csv` | the 128 training images confidently contradicted by the run 1 OOF models |
| `results/run3_comparison.csv` | run 3 OOF comparison of the three variants and their average |
| `results/run4_specialist.json` | run 4 recipe and per-fold AUC of the specialist |
| `results/run5_comparison.csv`, `results/run5_config.json`, `results/run5_experiments_log.csv` | run 5 OOF comparison of the four variants, their recipes, per-fold log |
| `results/run6_comparison.csv` | run 6 comparison (weighted F1, disturbed precision / recall / F1, AUC) |
| `results/analysis_disturbed_structure_metrics.csv`, `results/analysis_disturbed_patch_metrics.csv` | results of the two OOF analyses (gain and 90% bootstrap interval) |
| `submissions/submission_run3.csv` | **family B submission**: run 3 `v2_384_clean`, OOF 0.8458 / 0.8434, public 0.8528 |

Run 1 and run 2 submissions were removed from the folder (scores above; files in git history,
commit `212f583`). Full run outputs (OOF, per-fold predictions, weights) stay in `outputs/`, which is
not committed.

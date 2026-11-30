# families/B_effnetv2

Family B: `tf_efficientnetv2_s.in21k_ft_in1k` fine-tuned on the team's shared split (Elia's
`folds.csv`, 2,995 clean images). Study, results and reasons: `DECISIONS.md`.

**Status: closed after run 5.** Best model: run 3 `v2_384_clean` (`submission_run3.csv`).

| file | what it is |
|---|---|
| `B_effnetv2_kaggle.ipynb` | run 1 notebook: augmentation study on fold 0, then 5 folds (30 epochs, hue-view TTA) |
| `B_effnetv2_run2_kaggle.ipynb` | run 2 notebook: 20 epochs, no hue TTA, tests resolution 320 / label cleaning / MixUp |
| `B_effnetv2_run3.ipynb` | run 3 notebook: 20 epochs, three variants on all 5 folds (320 / 320 without the 128 noisy labels / 384 without them) |
| `B_disturbed_specialist.ipynb` | run 4 notebook: binary *disturbed* specialist per fold (disturbed vs merging / in-between / barred / tight / loose, 384 px) |
| `eval_disturbed_specialist.py` | run 4 local evaluation: combines the specialist with a team OOF (nested CV, paired bootstrap, 0.005 rule). Result: -0.0014, rejected |
| `disturbed_structure.py`, `eval_disturbed_structure.py` | disturbed analysis: contour and arm measures + stacker on the OOF (no gain; `docs/disturbed_brief.md`, section 9) |
| `disturbed_patches.py`, `eval_disturbed_patches.py` | disturbed analysis: frozen-feature local specialists, disturbed vs loose (no gain; same section) |
| `B_effnetv2_run5.ipynb` | run 5 notebook: reduced regularisation and LLRD as separate variants on 5 folds (runs on Kaggle, Colab and locally). Both worse than run 3: rejected, family B closed |
| `DECISIONS.md` | EDA summary, test-shift analysis, decisions, results of runs 1-5, closure of the family |
| `experiments_log.csv` | run 1, 2 and 3 rows in Elia's log format (fold-0 study, 5 folds, OOF) |
| `ablation_run1.csv` | run 1 fold-0 augmentation study (kept / rejected steps) |
| `ablation_run2.csv` | run 2 fold-0 study: resolution 320 kept, label cleaning and MixUp rejected |
| `comparison_run3.csv` | run 3 OOF comparison of the three variants and their average |
| `submission_run3.csv` | **run 3 submission**: `v2_384_clean`, 5 fold models at 384 px without the 128 noisy labels, D4 TTA. OOF F1 0.8458 clean / 0.8434 shifted |
| `submission_run2.csv` | **run 2 submission**: 5 fold models at 320 px, D4 TTA. OOF F1 0.840 clean / 0.8365 shifted |
| `label_noise_run1.csv` | 128 training images confidently contradicted by the run-1 OOF models (likely mislabelled) |
| `submission_run1_D4.csv` | **run 1 submission** (the `submission.csv` of the run): average of the 5 fold models, D4 TTA (8 rotations/flips). OOF F1 0.827 clean / 0.8285 shifted |
| `submission_run1_D4_hue_weighted.csv` | run 1 variant: D4 TTA + hue-view TTA (original 0.5, ±120° channel shifts 0.25 each). OOF 0.8299 / 0.8303, within noise of the D4 one |

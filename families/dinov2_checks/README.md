# families/dinov2_checks

Recipe checks on Fatemeh's DINOv2 model D (`vit_base_patch14_dinov2.lvd142m`, 252 px, 25 epochs, layer
decay 0.75, lr 1e-4, label smoothing 0.1, drop_path 0.1, 8-view TTA), one change at a time, 5 folds.

## E33 (run on Kaggle as "E30"), 2026-12-02, T4 x2, 253 min

`E33_dinov2_r364_lowreg.ipynb`. Elia's split (split 0), compared with D on the same folds.

| model | OOF clean | OOF shifted | disturbed F1 (shifted) | vs D, bootstrap 1000 |
|---|---|---|---|---|
| D (Fatemeh) | 0.8547 | 0.8507 | 0.537 | |
| **E33a `r364`**: 364 px (26 x 26 patches) | **0.8607** | **0.8590** | 0.530 | **+0.0061 (93%) / +0.0084 (97%)** |
| E33b `lowreg`: label smoothing 0, drop_path 0.05 | 0.8581 | 0.8559 | 0.549 | +0.0034 (79%) / +0.0051 (89%) |

Per fold (clean / shifted): r364 0.8824/0.8787, 0.8681/0.8617, 0.8533/0.8468, 0.8413/0.8477, 0.8575/0.8594;
lowreg 0.8717/0.8650, 0.8684/0.8653, 0.8532/0.8504, 0.8498/0.8493, 0.8467/0.8493.
Time per fold: r364 ~36 min train + 22 min test (10.2 GB peak, no checkpointing); lowreg ~17 + 12 min.

Both beat D on both views; r364 also clears the 0.005 noise margin on both. Not yet confirmed on another
split: E28a (arcsinh + EMA) gained +0.005 on split 0 and lost it on split 1, so a split-1 check comes
before any blend.

## E34: split-1 check of E33a / E33b (prepared, not run yet)

`E34_dinov2_r364_lowreg_split1.ipynb`: same code on split 1 (StratifiedKFold seed 1), compared with D on split 1
(E25: 0.8571 / 0.8557). A variant is confirmed if it beats D split 1 on both views.

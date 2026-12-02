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

## E34: split-1 check of E33a / E33b, 2026-12-02, T4 x2, 212 min

`E34_dinov2_r364_lowreg_split1.ipynb`. Same code on split 1 (StratifiedKFold seed 1), compared with D on split 1
(E25) on the same folds. Rule fixed before the run: confirmed only if it beats D split 1 on both views.

| model (split 1) | OOF clean | OOF shifted | disturbed F1 (shifted) | vs D split 1, bootstrap 1000 |
|---|---|---|---|---|
| D split 1 (E25) | 0.8571 | 0.8557 | 0.549 | |
| r364 | 0.8568 | 0.8557 | 0.530 | -0.0002 (47%) / -0.0001 (49%) |
| lowreg | 0.8536 | 0.8541 | 0.525 | -0.0035 (18%) / -0.0016 (33%) |

Per fold (clean / shifted): r364 0.8507/0.8435, 0.8481/0.8461, 0.8731/0.8609, 0.8719/0.8855, 0.8402/0.8421;
lowreg 0.8474/0.8458, 0.8404/0.8362, 0.8646/0.8702, 0.8730/0.8766, 0.8431/0.8420.

**Neither variant is confirmed.** On split 1, 364 px equals D exactly and the lower regularisation is slightly
worse. Averaged over the two splits the 364 px gain is about +0.003 / +0.004, below the 0.005 margin, at 2.4x
the training cost. As with E28a (arcsinh + EMA), a gain of ~0.006 on a single split was split luck: a
recipe change must hold on two splits before it enters the blend. D stays at 252 px; no blend check.

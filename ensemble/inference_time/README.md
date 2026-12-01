# ensemble/inference_time

Inference-time corrections and a visual check of class 0 (*disturbed*), on team ensemble #1
(V4 + E15 + D, OOF 0.8657 / 0.8611, public 0.8731). No training; CPU only (date 2026-12-01).

| script | what it does |
|---|---|
| `bias_em.py` | 10 per-class logit biases fitted for weighted F1 (nested CV over Elia's folds, paired bootstrap); EM estimate of the test class proportions (Saerens et al. 2002) and the matching rescaling of the probabilities |
| `em_submission.py` | writes the EM-corrected submission of any ensemble folder (`oof.csv` + `test_probs.npy`) |
| `disturbed_sheets.py` | contact sheets of disturbed hits and mistakes, and of the least confident test images (`results/sheets/`, not committed images) |

## Results

| method | clean | shifted | decision |
|---|---|---|---|
| per-class bias, nested CV | 0.8657 -> 0.8618 (**-0.0039**, 90% CI [-0.0091, +0.0012]) | 0.8611 -> 0.8570 (**-0.0042**) | rejected: the biases change sign from fold to fold (overfitting) |
| EM prior correction, simulated shift (disturbed and cigar x2) | | 0.8339 -> 0.8436 (+0.0097) | the method works when a shift exists |
| EM prior correction, real test | | | test proportions = OOF proportions within ~1 point (largest: loose 0.125 -> 0.140, tight 0.113 -> 0.105); 146 / 14,736 predictions change (mostly to loose). Public: **0.8731 -> 0.8733 (+0.0002)**, noise (about one more correct image on the public part); rejected |

Predicted class shares on the test are the same as on the OOF (disturbed 4.6% vs 4.5%), so the test
has no large class-proportion shift: the shift is in the images (colour, noise, artifacts), not in
the labels.

## What the contact sheets show

- **True *loose*, predicted *disturbed* (35 images):** most show tidal tails, one-sided arms or a
  companion, i.e. what *disturbed* means (e.g. `train_03799`, `train_02525`, `train_01629`).
- **True *disturbed*, predicted *loose* (32 images):** many look like ordinary, symmetric spirals
  (e.g. `train_00530`, `train_02124`, `train_01512`).
- The two error sets look like each other with the labels swapped: the ensemble is often "right"
  against the label. The labels come from volunteer votes, so the boundary between *disturbed* and
  *loose* is noisy in both directions, and this is the ceiling on class 0.
- **Least confident test images:** strong hue shifts (pink / green galaxies), noise and close pairs;
  no out-of-distribution or "alien" images.

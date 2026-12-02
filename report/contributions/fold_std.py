"""Mean and standard deviation over the validation folds for every row of Davide's report tables.

Per-fold weighted F1 (clean and shifted views) from the OOF files or the per-fold logs; std with ddof=1.
Writes fold_std.csv next to this script. usage: python fold_std.py
"""
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "families/B_effnetv2"
O = ROOT / "outputs"
rows = []


def add(name, per_fold_c, per_fold_s):
    c, s = np.asarray(per_fold_c, float), np.asarray(per_fold_s, float)
    rows.append(dict(row=name, n_folds=len(c), clean_mean=c.mean(), clean_std=c.std(ddof=1),
                     shifted_mean=s.mean(), shifted_std=s.std(ddof=1)))


def from_oof(path, name):
    o = pd.read_csv(path)
    pc = o[[f"p{i}_clean" for i in range(10)]].values.argmax(1)
    ps = o[[f"p{i}_shifted" for i in range(10)]].values.argmax(1)
    fc, fs = [], []
    for k in sorted(o.fold.unique()):
        m = (o.fold == k).values
        fc.append(f1_score(o.label[m], pc[m], average="weighted"))
        fs.append(f1_score(o.label[m], ps[m], average="weighted"))
    add(name, fc, fs)


def from_pred(name, y, fold, pc, ps):
    ks = sorted(np.unique(fold))
    add(name, [f1_score(y[fold == k], pc[fold == k], average="weighted") for k in ks],
        [f1_score(y[fold == k], ps[fold == k], average="weighted") for k in ks])


# runs 1-2: per-fold rows of the log (the OOF files of these runs are not kept)
log = pd.read_csv(B / "results/experiments_log.csv")
for exp, name in (("B_effnetv2s", "run1 256px 5-fold"), ("B_effnetv2s_run2", "run2 320px 5-fold")):
    r = log[(log.experiment == exp) & (log.fold != "OOF")]
    add(name, r.f1_clean, r.f1_shifted)
# run 3, run 5, run 6: OOF files
for v in ("v0_320", "v1_320_clean", "v2_384_clean", "avg_all"):
    from_oof(O / f"B_effnetv2s_run3/oof_{v}.csv", f"run3 {v}")
for v in ("v0_384", "v1_lowreg", "v2_llrd", "v3_lowreg_llrd"):
    from_oof(O / f"B_effnetv2s_run5/oof_{v}.csv", f"run5 {v}")
for v in ("v0_384", "v1_512", "v2_384_asinh", "v3_512_asinh"):
    from_oof(O / f"B_disturbed_resolution/oof_{v}.csv", f"run6 {v} (2 folds)")

# run 4: team ensemble #1 and team + specialist (nested-CV predictions of the evaluation script)
import sys
TEAM = O / "team_oof/for_davide_OOF/1_E17_main_V4_E15_D"
sys.argv = ["x", "--spec", str(O / "B_disturbed_specialist"), "--team", str(TEAM),
            "--b_oof", str(O / "B_effnetv2s_run3/oof_v2_384_clean.csv")]
g = runpy.run_path(str(B / "analysis/eval_disturbed_specialist.py"), run_name="not_main")
y4, f4 = g["y"], g["fold"]
sys.argv = ["x", str(TEAM)]
from_pred("team ensemble #1", y4, f4, g["base"]["clean"], g["base"]["shifted"])
from_pred("team + disturbed specialist", y4, f4, g["pred"]["clean"], g["pred"]["shifted"])

# inference-time: per-class biases (nested CV)
h = runpy.run_path(str(ROOT / "ensemble/inference_time/bias_em.py"), run_name="not_main")
from_pred("team + 10 per-class biases", h["y"], h["fold"], h["nested"]["clean"], h["nested"]["shifted"])

# E33: per-fold scores from the Kaggle log (families/dinov2_checks/README.md)
add("E33a r364", [0.8824, 0.8681, 0.8533, 0.8413, 0.8575], [0.8787, 0.8617, 0.8468, 0.8477, 0.8594])
add("E33b lowreg", [0.8717, 0.8684, 0.8532, 0.8498, 0.8467], [0.8650, 0.8653, 0.8504, 0.8493, 0.8493])
# E34: per-fold scores from the Kaggle log, split 1
add("E34 r364 split 1", [0.8507, 0.8481, 0.8731, 0.8719, 0.8402], [0.8435, 0.8461, 0.8609, 0.8855, 0.8421])
add("E34 lowreg split 1", [0.8474, 0.8404, 0.8646, 0.8730, 0.8431], [0.8458, 0.8362, 0.8702, 0.8766, 0.8420])

t = pd.DataFrame(rows)
t.to_csv(Path(__file__).with_name("fold_std.csv"), index=False, float_format="%.4f")
pd.set_option("display.width", 200)
print(t.round(4).to_string(index=False))

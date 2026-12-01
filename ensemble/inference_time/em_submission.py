"""Submission of a team ensemble with the EM prior correction (Saerens et al. 2002) applied to the test.

Compare its public score with the same ensemble without correction (ensemble #1: public 0.8731):
only the ~1% of test predictions that EM changes differ, so the comparison is paired.

usage: python em_submission.py [ensemble folder] [output csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ENS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/team_oof/for_davide_OOF/1_E17_main_V4_E15_D"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "results/submission_ens1_em.csv"

oof = pd.read_csv(ENS / "oof.csv")
pi_model = oof[[f"p{i}_clean" for i in range(10)]].values.mean(0)
PT = np.load(ENS / "test_probs.npy").astype(np.float64)
ids = pd.read_csv(ENS / "test_ids.csv").iloc[:, 0].astype(str)

pi = pi_model.copy()
for _ in range(500):
    Q = PT * (pi / pi_model)
    Q /= Q.sum(1, keepdims=True)
    new = Q.mean(0)
    if np.abs(new - pi).max() < 1e-8:
        break
    pi = new

sub = pd.DataFrame(dict(id=ids, label=Q.argmax(1)))
sample = pd.read_csv(ROOT / "data/sample_submission.csv", dtype={"id": str})
assert list(sub.id) == list(sample.id), "test order differs from sample_submission"
sub.to_csv(OUT, index=False)
base = PT.argmax(1)
print(f"saved {OUT}  | changed {int((sub.label.values != base).sum())} / {len(sub)}")
print("changes (from -> to):")
print(pd.crosstab(pd.Series(base, name="from"), pd.Series(sub.label.values, name="to")).loc[lambda d: d.index.isin(np.unique(base[sub.label.values != base]))].to_string())

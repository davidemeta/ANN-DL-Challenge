"""Local evaluation of the disturbed specialist (run4_disturbed_specialist.ipynb) on top of a team OOF.

Rule: on images whose team top class is in GATE, log p0_team += a * specialist_logit + b; a, b picked by
nested CV on the folds (chosen on 4 folds, applied to the 5th) maximising the mean of clean and shifted
weighted F1. Success: gain >= 0.005 and paired-bootstrap 90% interval above 0. If it passes and --write
is given, a, b are refit on all OOF and a submission is written from the team test probabilities.

usage (from the repo root):
  .venv/bin/python families/B_effnetv2/analysis/eval_disturbed_specialist.py \
      --spec outputs/B_disturbed_specialist \
      --team outputs/team_oof/for_davide_OOF/1_E17_main_V4_E15_D [--write]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

GATE = [0, 1, 3, 5, 6, 7]                      # classes the specialist was trained on
A_GRID = np.round(np.arange(0.0, 1.51, 0.1), 2)
B_GRID = np.round(np.arange(-2.0, 1.01, 0.25), 2)
MARGIN = 0.005
SETS = ('clean', 'shifted')

ap = argparse.ArgumentParser()
ap.add_argument('--spec', required=True, help='folder with oof_specialist.csv (+ test files)')
ap.add_argument('--team', required=True, help='folder with the team oof.csv (+ test_probs.npy, test_ids.csv)')
ap.add_argument('--b_oof', default='outputs/B_effnetv2s_run3/oof_v2_384_clean.csv',
                help='family B OOF, only for the spiral-looking diagnostic')
ap.add_argument('--write', action='store_true', help='write the submission if the success rule passes')
args = ap.parse_args()

team = pd.read_csv(Path(args.team) / 'oof.csv').set_index('id')
spec = pd.read_csv(Path(args.spec) / 'oof_specialist.csv').set_index('id').loc[team.index]
assert (spec.label == team.label).all() and (spec.fold == team.fold).all(), 'ids / labels / folds differ'
assert spec[['s_clean', 's_shifted']].notna().all().all(), 'specialist OOF incomplete (all 5 folds needed)'
y, fold = team.label.values, team.fold.values
L = {s: np.log(team[[f'p{c}_{s}' for c in range(10)]].values + 1e-9) for s in SETS}
S = {s: spec[f's_{s}'].values for s in SETS}
gate = {s: np.isin(L[s].argmax(1), GATE) for s in SETS}


def combine(s, a, b, rows=slice(None)):
    Q = L[s][rows].copy()
    Q[:, 0] += np.where(gate[s][rows], a * S[s][rows] + b, 0.0)
    return Q.argmax(1)


def wf1(yy, pp):
    return f1_score(yy, pp, average='weighted')


# ---- 1. ranking quality ----
D = y == 0
sp = np.isin(y, [0, 5, 6, 7])
for s in SETS:
    p0 = L[s][:, 0]
    print(f'AUC {s:7s} disturbed vs all: specialist {roc_auc_score(D, S[s]):.3f} | team p0 {roc_auc_score(D, p0):.3f}'
          f'   vs spirals: specialist {roc_auc_score(D[sp], S[s][sp]):.3f} | team p0 {roc_auc_score(D[sp], p0[sp]):.3f}')

# ---- 2. nested CV of (a, b) ----
pred = {s: np.empty_like(y) for s in SETS}
chosen = []
for k in np.unique(fold):
    tr, te = fold != k, fold == k
    best, ab = -1, (0.0, 0.0)
    for a in A_GRID:
        for b in (B_GRID if a > 0 else [0.0]):
            sc = np.mean([wf1(y[tr], combine(s, a, b, tr)) for s in SETS])
            if sc > best:
                best, ab = sc, (a, b)
    chosen.append(ab)
    for s in SETS:
        pred[s][te] = combine(s, *ab, te)
base = {s: L[s].argmax(1) for s in SETS}
print('\nchosen (a, b) per fold:', chosen)
for s in SETS:
    print(f'{s:7s} weighted F1 team {wf1(y, base[s]):.4f} -> team+specialist {wf1(y, pred[s]):.4f} | '
          f'disturbed F1 {f1_score(y, base[s], average=None)[0]:.3f} -> {f1_score(y, pred[s], average=None)[0]:.3f} | '
          f'predicted disturbed {(base[s] == 0).sum()} -> {(pred[s] == 0).sum()} (true {D.sum()})')
gain = np.mean([wf1(y, pred[s]) - wf1(y, base[s]) for s in SETS])

# ---- 3. paired bootstrap of the nested gain ----
rng = np.random.default_rng(0)
boot = []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y))
    boot.append(np.mean([wf1(y[i], pred[s][i]) - wf1(y[i], base[s][i]) for s in SETS]))
lo, hi = np.quantile(boot, [0.05, 0.95])
passed = gain >= MARGIN and lo > 0
print(f'\ngain (mean clean/shifted) {gain:+.4f} | bootstrap 90% [{lo:+.4f}, {hi:+.4f}] | '
      f'{"PASS" if passed else "FAIL"} (rule: >= {MARGIN} and interval above 0)')

# ---- 4. diagnostic only: spiral-looking disturbed (family B predicts barred / loose) ----
if Path(args.b_oof).exists():
    bo = pd.read_csv(args.b_oof).set_index('id').loc[team.index]
    pb = bo[[f'p{c}_clean' for c in range(10)]].values.argmax(1)
    m = D & np.isin(pb, [5, 7])
    print(f'diagnostic (clean): spiral-looking disturbed {m.sum()} | team finds {(base["clean"][m] == 0).sum()} '
          f'| team+specialist finds {(pred["clean"][m] == 0).sum()}  (selected on this OOF: indicative only)')

# ---- 5. submission ----
if args.write:
    if not passed:
        print('\nnot written: the success rule failed')
    else:
        best, ab = -1, (0.0, 0.0)
        for a in A_GRID:
            for b in (B_GRID if a > 0 else [0.0]):
                sc = np.mean([wf1(y, combine(s, a, b)) for s in SETS])
                if sc > best:
                    best, ab = sc, (a, b)
        tids = pd.read_csv(Path(args.team) / 'test_ids.csv').id.tolist()
        sids = pd.read_csv(Path(args.spec) / 'test_ids.csv').id.tolist()
        assert tids == sids, 'team and specialist test order differ'
        Lt = np.log(np.load(Path(args.team) / 'test_probs.npy') + 1e-9)
        st = np.load(Path(args.spec) / 'test_logits_specialist.npy').mean(0)
        assert Lt.shape == (len(tids), 10) and st.shape == (len(tids),)
        g = np.isin(Lt.argmax(1), GATE)
        Lt[:, 0] += np.where(g, ab[0] * st + ab[1], 0.0)
        out = Path(args.spec) / 'submission_team_plus_specialist.csv'
        pd.DataFrame({'id': tids, 'label': Lt.argmax(1)}).to_csv(out, index=False)
        print(f'\nwritten {out} with a={ab[0]}, b={ab[1]} | test disturbed share '
              f'{np.mean(Lt.argmax(1) == 0):.3f}')

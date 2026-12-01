"""Inference-time corrections on the team ensemble (no training).

1. Per-class logit bias: log p_c + b_c, 10 biases fitted for weighted F1 by coordinate ascent.
   Nested CV over Elia's 5 folds (fit on 4 folds, apply to the 5th), paired bootstrap vs no bias.
2. EM prior correction (Saerens et al. 2002): estimate the test class proportions from the test
   probabilities and rescale p(y|x) by pi_test / pi_model. pi_model = mean OOF probability (the
   models use class weights, so the label frequencies are not their prior).

usage: python bias_em.py [ensemble folder]   (default: team ensemble #1, V4+E15+D)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
ENS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/team_oof/for_davide_OOF/1_E17_main_V4_E15_D"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
K = 10
GRID = np.round(np.arange(-1.5, 1.501, 0.05), 3)

oof = pd.read_csv(ENS / "oof.csv")
y, fold = oof.label.values, oof.fold.values
PC = oof[[f"p{i}_clean" for i in range(K)]].values
PS = oof[[f"p{i}_shifted" for i in range(K)]].values
PT = np.load(ENS / "test_probs.npy")
LC, LS, LT = (np.log(np.clip(p, 1e-8, 1)) for p in (PC, PS, PT))


def wf1(yt, pred):
    return f1_score(yt, pred, average="weighted")


def fit_bias(L, yt, sweeps=3):
    b = np.zeros(K)
    best = wf1(yt, L.argmax(1))
    for _ in range(sweeps):
        for c in range(K):
            for v in GRID:
                bb = b.copy(); bb[c] = v
                s = wf1(yt, (L + bb).argmax(1))
                if s > best + 1e-9:
                    best, b = s, bb
    return b - b.mean()


def bootstrap(yt, p0, p1, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        d.append(wf1(yt[i], p1[i]) - wf1(yt[i], p0[i]))
    return np.percentile(d, [5, 95])


# ---------------- 1. per-class bias, nested CV ----------------
rows, nested = [], {"clean": np.zeros(len(y), int), "shifted": np.zeros(len(y), int)}
for k in range(5):
    tr, va = fold != k, fold == k
    # fit on the clean and shifted views of the 4 training folds together
    b = fit_bias(np.vstack([LC[tr], LS[tr]]), np.concatenate([y[tr], y[tr]]))
    nested["clean"][va] = (LC[va] + b).argmax(1)
    nested["shifted"][va] = (LS[va] + b).argmax(1)
    rows.append(dict(fold=k, **{f"b{c}": round(b[c], 3) for c in range(K)}))
bias_folds = pd.DataFrame(rows)
b_all = fit_bias(np.vstack([LC, LS]), np.concatenate([y, y]))

res = []
for view, L in (("clean", LC), ("shifted", LS)):
    base, new = L.argmax(1), nested[view]
    lo, hi = bootstrap(y, base, new)
    f_base0 = f1_score(y, base, average=None)[0]
    f_new0 = f1_score(y, new, average=None)[0]
    res.append(dict(method="per-class bias (nested CV)", view=view, base=wf1(y, base), new=wf1(y, new),
                    gain=wf1(y, new) - wf1(y, base), ci90_lo=lo, ci90_hi=hi,
                    disturbed_f1_base=f_base0, disturbed_f1_new=f_new0))

# ---------------- 2. EM prior correction ----------------
pi_model = PC.mean(0)


def em_priors(P, pi_m, iters=200):
    pi = pi_m.copy()
    for _ in range(iters):
        Q = P * (pi / pi_m)
        Q /= Q.sum(1, keepdims=True)
        new = Q.mean(0)
        if np.abs(new - pi).max() < 1e-7:
            break
        pi = new
    return pi, Q


pi_test, QT = em_priors(PT, pi_model)
changed_em = int((QT.argmax(1) != PT.argmax(1)).sum())
changed_bias = int(((LT + b_all).argmax(1) != PT.argmax(1)).sum())

# sanity check of EM: does it recover a known shift on the OOF? (resample the shifted OOF with
# disturbed x2 and cigar x2, other classes unchanged)
rng = np.random.default_rng(1)
w = np.ones(K); w[0] = 2; w[4] = 2
idx = np.concatenate([rng.choice(np.where(y == c)[0], int(round((y == c).sum() * w[c])), replace=True) for c in range(K)])
true_pi = np.bincount(y[idx], minlength=K) / len(idx)
pi_sim, Qsim = em_priors(PS[idx], pi_model)
sim = dict(method="EM on simulated shift (disturbed x2, cigar x2)", view="shifted",
           base=wf1(y[idx], PS[idx].argmax(1)), new=wf1(y[idx], Qsim.argmax(1)))
sim["gain"] = sim["new"] - sim["base"]
res.append(sim)

table = pd.DataFrame(res)
pri = pd.DataFrame(dict(cls=range(K), train_label_freq=np.bincount(y, minlength=K) / len(y), pi_model=pi_model,
                        pi_test_em=pi_test, sim_true=true_pi, sim_em=pi_sim, bias_full_fit=b_all))
table.to_csv(OUT / "bias_em_metrics.csv", index=False)
pri.to_csv(OUT / "em_priors.csv", index=False)
bias_folds.to_csv(OUT / "bias_per_fold.csv", index=False)

pd.set_option("display.width", 200)
print(table.round(4).to_string(index=False))
print("\nbias per outer fold (stability):\n", bias_folds.to_string(index=False))
print("\npriors:\n", pri.round(3).to_string(index=False))
print(f"\ntest predictions changed: EM {changed_em} / {len(PT)}, full-fit bias {changed_bias} / {len(PT)}")

"""Cross-fit a disturbed vs best competing class decision using the saved OOF predictions.

From the repo root run disturbed_structure.py first, then run this file. Both views of an
image stay together. Only the decision layer is refitted; base CNN predictions are fixed OOFs.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from metric import score

VIEWS = ('clean', 'shifted')
TEAM = Path('outputs/team_oof/for_davide_OOF/1_E17_main_V4_E15_D/oof.csv')
EFFNET = Path('outputs/B_effnetv2s_run3/oof_v2_384_clean.csv')
OUT = Path('outputs/B_disturbed_structure')


def make_inputs(probs, shape_features):
    p = np.log(probs.clip(1e-7, 1))
    rival = 1 + p[:, 1:].argmax(1)
    margin = p[:, 0] - p[np.arange(len(p)), rival]
    features = np.column_stack([margin, p, np.eye(10)[rival, 1:], shape_features])
    return features, margin, rival


def fitted_score(x, labels, rival, train, valid):
    # For a fixed pair, other true classes would be errors under either decision.
    use = train & ((labels == 0) | (labels == rival))
    scaler = StandardScaler().fit(x[use])
    model = LogisticRegression(C=0.1, max_iter=500)
    # Each galaxy contributes two views, each with half weight.
    model.fit(scaler.transform(x[use]), labels[use] == 0, sample_weight=np.full(use.sum(), 0.5))
    return model.decision_function(scaler.transform(x[valid]))


def decide(margin, rival, estimated, weight, bias):
    return np.where((1 - weight) * margin + weight * estimated + bias >= 0, 0, rival)


def tune(margin, rival, estimated, label, views):
    # Identity is a candidate and wins ties. Optimise the competition metric.
    best, selected = -np.inf, None
    for weight in (0.0, 0.5, 1.0):
        for bias in ((0.0,) if weight == 0 else (0.0, 0.4, -0.4)):
            pred = decide(margin, rival, estimated, weight, bias)
            value = np.mean([score(label[views == v], pred[views == v]) for v in VIEWS])
            if value > best:
                best, selected = value, (weight, bias)
    return selected


def crossfit(x, margin, rival, y, folds, views):
    pred = np.empty_like(y)
    choices = []
    for k in np.unique(folds):
        train = folds != k
        inner = np.zeros(len(y))
        for j in np.unique(folds[train]):
            held = folds == j
            inner[held] = fitted_score(x, y, rival, train & ~held, held)
        params = tune(margin[train], rival[train], inner[train], y[train], views[train])
        outer = fitted_score(x, y, rival, train, ~train)
        pred[~train] = decide(margin[~train], rival[~train], outer, *params)
        choices.append(params)
    return pred, choices


def bootstrap_delta(y, base, pred):
    # Same sampled galaxy indices for both contestants and both views.
    rng = np.random.default_rng(42)
    codes = [[y * 10 + arr for arr in pair] for pair in (base, pred)]
    def weighted(codes, ix):
        cm = np.bincount(codes[ix], minlength=100).reshape(10, 10)
        support = cm.sum(1)
        return np.sum(support * 2 * cm.diagonal() / np.maximum(support + cm.sum(0), 1)) / len(ix)
    result = []
    for _ in range(2000):
        ix = rng.integers(len(y), size=len(y))
        b, p = [np.mean([weighted(c, ix) for c in pair]) for pair in codes]
        result.append(p - b)
    return np.quantile(result, [0.05, 0.95])


def evaluate(name, table, shapes, output):
    y = table.label.to_numpy()
    folds = table.fold.to_numpy()
    views = np.repeat(VIEWS, len(y))
    probs = np.concatenate([table[[f'p{k}_{v}' for k in range(10)]].to_numpy() for v in VIEWS])
    if not (np.isfinite(probs).all() and (probs >= 0).all() and np.allclose(probs.sum(1), 1, atol=1e-4)):
        raise ValueError(f'Invalid OOF probabilities in {name}')
    base = probs.argmax(1).reshape(2, -1)
    predictions = table[['label', 'fold']].copy()
    results = []
    for mode in ('base', 'scores_only', 'structure', 'structure_with_arcs'):
        pred = base
        params = []
        if mode != 'base':
            extra = shapes[mode] if mode in shapes else np.empty((len(probs), 0))
            x, margin, rival = make_inputs(probs, extra)
            p, params = crossfit(x, margin, rival, np.tile(y, 2), np.tile(folds, 2), views)
            pred = p.reshape(2, -1)
        results_by_view = []
        for v, original, new in zip(VIEWS, base, pred):
            cm = confusion_matrix(y, new, labels=range(10))
            tp, n_pred, n_true = cm[0, 0], cm[:, 0].sum(), cm[0].sum()
            wf1 = score(y, new)
            results_by_view.append(wf1 - score(y, original))
            results.append(dict(model=name, mode=mode, view=v, wf1=wf1, f1_0=2*tp/(n_pred+n_true),
                                tp=tp, fp=n_pred-tp, fn=n_true-tp, true0_to7=cm[0, 7], true7_to0=cm[7, 0]))
            predictions[f'{mode}_{v}'] = new
        gain = np.mean(results_by_view)
        ci = bootstrap_delta(y, base, pred) if mode != 'base' else [0.0, 0.0]
        for record in results[-2:]:
            record.update(mean_gain=gain, ci90_low=ci[0], ci90_high=ci[1])
        print(name, mode, 'per-fold (weight, bias)', params)
    predictions.to_csv(output / f'{name}_predictions.csv')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--team', type=Path, default=TEAM)
    parser.add_argument('--effnet', type=Path, default=EFFNET)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--folds', type=Path, default=Path('shared/folds.csv'))
    args = parser.parse_args()
    truth = pd.read_csv(args.folds).set_index('id')
    features = pd.read_csv(args.out / 'oof_features.csv').set_index(['view', 'id'])
    assert truth.index.is_unique and features.index.is_unique and sorted(truth.fold.unique()) == list(range(5))
    ordered = pd.concat([features.loc[v].loc[truth.index] for v in VIEWS])
    shapes = {'structure': ordered.loc[:, ~ordered.columns.str.startswith('arm_')].to_numpy(),
              'structure_with_arcs': ordered.to_numpy()}
    rows = []
    for name, path in [('effnet', args.effnet), ('team', args.team)]:
        table = pd.read_csv(path).set_index('id')
        assert table.index.is_unique and set(table.index) == set(truth.index)
        table = table.loc[truth.index]
        assert table[['label', 'fold']].equals(truth[['label', 'fold']])
        rows.extend(evaluate(name, table, shapes, args.out))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / 'metrics.csv', index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    main()

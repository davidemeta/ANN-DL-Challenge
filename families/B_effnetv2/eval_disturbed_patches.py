"""Test a patch-based 0-vs-7 specialist on the two fixed multiclass OOF baselines.

Run after disturbed_patches.py. Train the patch classifier on clean training folds.
Choose fusion parameters on inner held-out galaxies, scoring both clean and shifted.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from eval_disturbed_structure import EFFNET, OUT, TEAM, VIEWS, bootstrap_delta, score


def normalized_blocks(vectors):
    # Four pools of 64 early channels followed by four pools of 128 deeper channels.
    pools = np.split(vectors, np.cumsum([64] * 4 + [128] * 3), axis=-1)
    blocks = [p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-8) for p in pools]
    return np.concatenate(blocks, axis=-1) / np.sqrt(np.float32(len(blocks)))


def specialist(distances, y, pair_rows, fit, evaluate):
    # Columns refer to clean exemplars only. The held-out images appear only as query rows.
    columns = np.flatnonzero(fit[pair_rows])
    examples = pair_rows[columns]
    train_distance = distances[0][np.ix_(examples, columns)]
    bandwidth = max(np.median(train_distance), 1e-7)
    svm = SVC(kernel='precomputed', C=3.0, class_weight='balanced')
    # In the auxiliary task a merger is weak evidence for the interaction
    # family. Cap its aggregate weight at that of the actual disturbed examples.
    labels = y[examples]
    weights = np.ones(len(labels))
    mergers = labels == 1
    if mergers.any():
        weights[mergers] = min(1., np.sum(labels == 0) / mergers.sum())
    svm.fit(np.exp(-train_distance / bandwidth), labels != 7, sample_weight=weights)
    return np.stack([svm.decision_function(np.exp(-view[np.ix_(evaluate, columns)] / bandwidth))
                     for view in distances])


def fused(base, margin, evidence, weight, bias):
    eligible = (base == 0) | (base == 7)
    return np.where(eligible, np.where(margin + weight * evidence + bias >= 0, 0, 7), base)


def matched_ranker(distances, y, pair_rows, fit, evaluate):
    """Rank a disturbed training galaxy above its three nearest loose RGB neighbours.

    Use similarities to training exemplars as features. The RGB input supplies the
    matching metric and both RGB and residual features supply the ranking evidence.
    """
    columns = np.flatnonzero(fit[pair_rows])
    examples = pair_rows[columns]
    pos, neg = np.flatnonzero(y[examples] == 0), np.flatnonzero(y[examples] == 7)
    pair_dist = distances[0][0][np.ix_(examples[pos], columns[neg])]
    near = neg[np.argsort(pair_dist, axis=1)[:, :3]]
    def representation(rows, view):
        return np.concatenate([np.exp(-d[view][np.ix_(rows, columns)] / bandwidth)
                               for d, bandwidth in zip(distances, widths)], axis=1)
    widths = [max(np.median(d[0][np.ix_(examples, columns)]), 1e-7) for d in distances]
    anchors = representation(examples, 0)
    diffs = (anchors[pos, None, :] - anchors[near]).reshape(-1, anchors.shape[1])
    model = LogisticRegression(C=0.3, fit_intercept=False, max_iter=500)
    model.fit(np.vstack([diffs, -diffs]), np.repeat([1, 0], len(diffs)))
    # Pairwise loss only fixes score differences. Anchor zero midway between the
    # two training-class means before combining this evidence with the OOF odds.
    scores = model.decision_function(anchors)
    offset = 0.5 * (scores[pos].mean() + scores[neg].mean())
    return np.stack([model.decision_function(representation(evaluate, v)) - offset for v in range(2)])


def choose(y, base, margin, evidence):
    best, choice = -np.inf, None
    for weight in (0., 0.5, 1., 2.):
        for bias in ((0.,) if weight == 0 else (0., 0.35, -0.35)):
            pred = fused(base, margin, evidence, weight, bias)
            value = np.mean([score(y, v) for v in pred])
            if value > best:
                best, choice = value, (weight, bias)
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--team', type=Path, default=TEAM)
    parser.add_argument('--effnet', type=Path, default=EFFNET)
    parser.add_argument('--folds', type=Path, default=Path('shared/folds.csv'))
    args = parser.parse_args()
    truth = pd.read_csv(args.folds).set_index('id')
    y, fold = truth.label.to_numpy(), truth.fold.to_numpy()
    pair_rows = np.flatnonzero(np.isin(y, [0, 7]))
    folds = np.unique(fold)
    assert truth.index.is_unique and list(folds) == list(range(5))
    baselines = {}
    for name, path in [('effnet', args.effnet), ('team', args.team)]:
        table = pd.read_csv(path).set_index('id')
        assert table.index.is_unique and set(table.index) == set(truth.index)
        table = table.loc[truth.index]
        assert table[['label', 'fold']].equals(truth[['label', 'fold']])
        probs = np.stack([table[[f'p{i}_{v}' for i in range(10)]].to_numpy() for v in VIEWS])
        assert np.isfinite(probs).all() and np.allclose(probs.sum(-1), 1, atol=1e-4) and (probs >= 0).all()
        logp = np.log(probs.clip(1e-7, 1))
        baselines[name] = (probs.argmax(-1), logp[:, :, 0] - logp[:, :, 7])

    # RGB controls for adding a second classifier. The interaction variant
    # tests whether the 313 mergers can supply positive examples of tidal structure.
    with np.load(args.out / 'oof_patches.npz') as file:
        assert np.array_equal(file['ids'], truth.index)
        images = [file[v] for v in VIEWS]
    report = []
    predictions = truth[['label', 'fold']].copy()
    pair_distances = []
    for kind, name in ((0, 'rgb'), (1, 'residual'), (1, 'residual_with_mergers'), (None, 'matched_pairs')):
        references = np.flatnonzero(np.isin(y, [0, 1, 7])) if name == 'residual_with_mergers' else pair_rows
        fit_score = specialist
        if name == 'matched_pairs':
            fit_score, distances = matched_ranker, pair_distances
        else:
            views = [normalized_blocks(im[:, kind]) for im in images]
            reference = views[0][references]
            distances = [np.maximum(0., 1 - v @ reference.T) for v in views]
            if name in ('rgb', 'residual'):
                pair_distances.append(distances)
        output = {key: np.empty_like(base) for key, (base, _) in baselines.items()}
        all_evidence = np.empty((2, len(y)))
        for k in folds:
            train = fold != k
            inner = np.zeros((2, len(y)))
            for j in folds[folds != k]:
                held = fold == j
                inner[:, held] = fit_score(distances, y, references, train & ~held, held)
            outer = fit_score(distances, y, references, train, ~train)
            all_evidence[:, ~train] = outer
            for key, (base, margin) in baselines.items():
                params = choose(y[train], base[:, train], margin[:, train], inner[:, train])
                output[key][:, ~train] = fused(base[:, ~train], margin[:, ~train], outer, *params)
                print(name, key, 'fold', k, 'weight, bias', params)
        for v, evidence in zip(VIEWS, all_evidence):
            predictions[f'{name}_score_{v}'] = evidence
            print(name, v, '0 vs 7 AUC', round(roc_auc_score(y[pair_rows] == 0, evidence[pair_rows]), 4))
        for key, pred in output.items():
            base, _ = baselines[key]
            delta = np.mean([score(y, p) - score(y, b) for p, b in zip(pred, base)])
            lo, hi = bootstrap_delta(y, base, pred)
            for v, p in zip(VIEWS, pred):
                predictions[f'{key}_{name}_{v}'] = p
                cm = confusion_matrix(y, p, labels=range(10))
                tp, count, support = cm[0, 0], cm[:, 0].sum(), cm[0].sum()
                report.append(dict(model=key, mode=name, view=v, wf1=score(y, p), f1_0=2*tp/(count+support),
                                   tp=tp, fp=count-tp, fn=support-tp, true0_to7=cm[0, 7], true7_to0=cm[7, 0],
                                   mean_gain=delta, ci90_low=lo, ci90_high=hi))
    summary = pd.DataFrame(report)
    summary.to_csv(args.out / 'patch_metrics.csv', index=False)
    predictions.to_csv(args.out / 'patch_predictions.csv')
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()

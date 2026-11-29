"""Basic layer-wise B/C probe on the v2.1 activations (CPU, exploratory).

For each layer, can the last-prompt-token state tell native role replay (B, `nat`) from the pasted
transcript (C, `flat`)? Two linear probes are fitted:

- logistic regression on standardized features (StandardScaler fitted on training rows only, C=0.1);
- the mean-difference direction d = mean(B - C), classifying by x.d against the midpoint of the two
  training class means.

Splits are over source conversations: both rows of a pair stay in the same fold. The five folds are
`intervention/directions.py:fold_of`, so the layer-16 fold means of d are the vectors that intervention v1
steered with. The script checks this against `directions.pt` when `--directions` is given.

This is not the preregistered probe of PREREGISTRATION.md section 10 (nested layer selection, empirical
label-swap null). That analysis has not been run.

    python exploratory/probe/probe_basic.py --activations activations.pt --out exploratory/probe
    python exploratory/probe/probe_basic.py --activations activations_change.pt --out exploratory/probe
"""
import argparse
import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('intervention_directions', ROOT / 'intervention' / 'directions.py')
_directions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_directions)
fold_of = _directions.fold_of  # registered fold assignment (salt 'intervention-v1'), imported, not copied

PRESETS = dict(lr_C=0.1, lr_max_iter=3000, folds=_directions.FOLDS, fold_salt=_directions.SALT,
               label='nat (B) = 1, flat (C) = 0', position='last prompt token',
               skipped_layers={'0': 'B and C share the same last token, so layer-0 states are identical'})


def load(path):
    blob = torch.load(path, map_location='cpu', weights_only=True)
    assert blob['is_synthetic'] is False and blob['run_kind'] == 'confirmation'
    by = defaultdict(lambda: defaultdict(dict))  # layer -> source -> condition -> vector
    for r in blob['records']:
        by[int(r['layer'])][r['source_id']][r['condition']] = r['vector'].double().numpy()
    sources = sorted(by[0])
    pairs = {}
    for layer, rows in by.items():
        assert sorted(rows) == sources and all(set(v) == {'nat', 'flat'} for v in rows.values())
        pairs[layer] = (np.stack([rows[s]['nat'] for s in sources]), np.stack([rows[s]['flat'] for s in sources]))
    return blob['request_type'], sources, pairs


def fit(N, F):
    """Fit both probes on paired rows N (B) and F (C); return the parameters in raw activation space too."""
    X = np.vstack([N, F])
    y = np.r_[np.ones(len(N)), np.zeros(len(F))]
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=PRESETS['lr_C'], max_iter=PRESETS['lr_max_iter']).fit(scaler.transform(X), y)
    w_raw = lr.coef_[0] / scaler.scale_
    b_raw = float(lr.intercept_[0] - w_raw @ scaler.mean_)
    d = (N - F).mean(0)
    threshold = float(0.5 * (N @ d).mean() + 0.5 * (F @ d).mean())
    return dict(scaler_mean=scaler.mean_, scaler_scale=scaler.scale_, coef=lr.coef_[0], intercept=float(lr.intercept_[0]),
                w_raw=w_raw, b_raw=b_raw, mean_diff=d, mean_diff_threshold=threshold), scaler, lr


def evaluate(p, scaler, lr, N, F):
    X = np.vstack([N, F])
    y = np.r_[np.ones(len(N)), np.zeros(len(F))]
    pred = lr.predict(scaler.transform(X))
    assert np.array_equal(pred, (X @ p['w_raw'] + p['b_raw'] > 0).astype(float)), 'raw-space weights disagree with the fitted model'
    return dict(lr_correct=int((pred == y).sum()),
                mean_diff_correct=int(((X @ p['mean_diff'] > p['mean_diff_threshold']) == (y == 1)).sum()),
                paired_sign_correct=int(((N - F) @ p['mean_diff'] > 0).sum()), rows=len(y), pairs=len(N))


def vec(a):
    return [float(f'{x:.7g}') for x in np.asarray(a, dtype=np.float32)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--activations', type=Path, required=True, help='activations.pt or activations_change.pt from release confirmation-v2.1')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--directions', type=Path, help='optional intervention v1 directions.pt to cross-check the layer-16 fold means')
    a = ap.parse_args()

    request_type, sources, pairs = load(a.activations)
    fold = fold_of(sources)
    fold_idx = np.array([fold[s] for s in sources])
    layers = [L for L in sorted(pairs) if L != 0]
    cv, weights, fold_means16 = {}, {}, {}
    for L in layers:
        N, F = pairs[L]
        tot = defaultdict(int)
        for k in range(PRESETS['folds']):
            tr, te = fold_idx != k, fold_idx == k
            p, scaler, lr = fit(N[tr], F[tr])
            for key, v in evaluate(p, scaler, lr, N[te], F[te]).items():
                tot[key] += v
            if L == 16:
                fold_means16[k] = p['mean_diff']
        cv[str(L)] = dict(lr_test_acc=tot['lr_correct'] / tot['rows'], mean_diff_test_acc=tot['mean_diff_correct'] / tot['rows'],
                          paired_sign=tot['paired_sign_correct'] / tot['pairs'])
        p, _, _ = fit(N, F)  # final probe on all sources
        weights[str(L)] = {k: vec(v) if isinstance(v, np.ndarray) else v for k, v in p.items()}
        print(f"L{L:>2}  LR {cv[str(L)]['lr_test_acc']:.3f}   mean-diff {cv[str(L)]['mean_diff_test_acc']:.3f}   paired sign {cv[str(L)]['paired_sign']:.3f}")

    check = None
    if a.directions is not None:
        frozen = torch.load(a.directions, map_location='cpu', weights_only=True)
        assert frozen['layer'] == 16 and frozen['sources'] == sources
        if request_type == 'ordinary':  # intervention v1 built d from ordinary requests only
            gap = max(float(np.abs(fold_means16[fold[s]] - frozen['vectors'][s]['mean'].double().numpy()).max()) for s in sources)
            assert gap < 1e-4, gap
            check = dict(directions_sha256=hashlib.sha256(a.directions.read_bytes()).hexdigest(), max_abs_diff_layer16_fold_means=gap)
            print(f'layer-16 fold means match directions.pt (max abs diff {gap:.1e})')

    meta = dict(status='exploratory; not the preregistered section-10 probe', request_type=request_type, input=a.activations.name,
                input_sha256=hashlib.sha256(a.activations.read_bytes()).hexdigest(), sources=len(sources),
                sklearn=sklearn.__version__, numpy=np.__version__, presets=PRESETS)
    a.out.mkdir(parents=True, exist_ok=True)
    summary_path = a.out / 'summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    summary[request_type] = dict(meta, cv_accuracy=cv, directions_check=check)
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8', newline='\n')
    usage = dict(predict='score = h @ w_raw + b_raw; score > 0 means B (native). Equivalent: ((h - scaler_mean) / scaler_scale) @ coef + intercept.',
                 mean_diff='h @ mean_diff > mean_diff_threshold means B. mean_diff is mean(B - C) over all sources, raw space.',
                 h='float32 residual-stream output of block <layer> (before the final norm) at the last prompt token, as in confirmation/run_batch.py:capture_feed')
    (a.out / f'weights_{request_type}.json').write_text(
        json.dumps(dict(meta, usage=usage, fitted_on='all sources', layers=weights), separators=(',', ':')) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()

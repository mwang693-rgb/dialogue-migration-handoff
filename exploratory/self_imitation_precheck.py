"""Exploratory (CPU): pre-check of the self-imitation hypothesis (idea 4) on saved outputs.

Hypothesis: in the native format (B) the model treats the history's assistant turns as its own and
continues at their length; pasted (C) weakens that. B and C share the same text, so content effects
cancel in the paired gap. Prediction: the native-minus-pasted length gap, log n(B) - log n(C), rises with
the length of the history's assistant replies. Same check for steering: log n(C + d) - log n(C) and
log n(C) - log n(C - d) against the same covariate.

Covariate x = log mean length of the history's assistant turns (Qwen token count from the saved B prompt
IDs for the transfer units; words for the replication runs, whose histories are saved as text).
Slopes are OLS with intercept, raw and within pool/rule (both sides centred by group), with
history-cluster bootstrap 95% intervals. Not registered; nothing here enters a confirmatory claim.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import rows, write

RNG = np.random.default_rng(453)
IM_START, IM_END, ASSISTANT, NEWLINE = 151644, 151645, 77091, 198


def qwen_assistant_lengths(ids):
    out, i = [], 0
    while i < len(ids) - 2:
        if ids[i] == IM_START and ids[i + 1] == ASSISTANT and ids[i + 2] == NEWLINE:
            j = i + 3
            while j < len(ids) and ids[j] != IM_END:
                j += 1
            if j < len(ids):  # the open generation prompt at the end has no <|im_end|>
                out.append(j - i - 3)
            i = j
        i += 1
    return out


def slope(x, y, groups=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if groups is not None:
        g = np.asarray(groups)
        x, y = x.copy(), y.copy()
        for k in set(g):
            m = g == k
            x[m] -= x[m].mean()
            y[m] -= y[m].mean()
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())


def boot(x, y, clusters, groups=None, n=2000):
    x, y, clusters = np.asarray(x, float), np.asarray(y, float), np.asarray(clusters)
    groups = None if groups is None else np.asarray(groups)
    keys = sorted(set(clusters))
    idx = {k: np.where(clusters == k)[0] for k in keys}
    vals = []
    for _ in range(n):
        pick = np.concatenate([idx[keys[j]] for j in RNG.integers(0, len(keys), len(keys))])
        try:
            vals.append(slope(x[pick], y[pick], None if groups is None else groups[pick]))
        except ZeroDivisionError:
            continue
    vals = [v for v in vals if np.isfinite(v)]
    return dict(point=round(slope(x, y, groups), 3), ci=[round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)],
                n_units=len(x), n_histories=len(keys))


def analyse(recs, group_key):
    """recs: dicts with x, n (condition -> tokens), cluster, group."""
    out = {}
    ln = lambda r, c: np.log(max(r['n'][c], 1))
    tests = {'gap_B_minus_C': ('B', 'C'), 'steer_Cplus_minus_C': ('C_plus_mean', 'C'), 'steer_C_minus_Cminus': ('C', 'C_minus_mean'),
             'random_Cplus_minus_C': ('C_plus_random', 'C')}
    x = [r['x'] for r in recs]
    cl = [r['cluster'] for r in recs]
    gr = [r[group_key] for r in recs]
    for name, (a, b) in tests.items():
        if not all(a in r['n'] and b in r['n'] for r in recs):
            continue
        y = [ln(r, a) - ln(r, b) for r in recs]
        out[name] = dict(raw=boot(x, y, cl), within=boot(x, y, cl, gr), mean=round(float(np.mean(y)), 3))
    # per-condition slopes of log length on x (descriptive)
    out['level_slopes'] = {c: round(slope(x, [ln(r, c) for r in recs]), 3) for c in ('B', 'C', 'C_plus_mean', 'C_minus_mean') if all(c in r['n'] for r in recs)}
    out['x_mean_sd'] = [round(float(np.mean(x)), 3), round(float(np.std(x)), 3)]
    return out


def load_transfer(inputs, run):
    spec = {u['unit_id']: u for u in rows(inputs / 'units.jsonl')}
    recs = []
    for f in sorted((run / 'units').glob('*.json')):
        u = json.loads(f.read_text(encoding='utf-8'))
        s = spec[u['unit_id']]
        lens = qwen_assistant_lengths(s['B'])
        if not lens:
            continue
        recs.append(dict(x=float(np.log(np.mean(lens))), n={k: v['n'] for k, v in u['generations'].items()}, cluster=s['history_key'],
                         pool=s['pool'], group=s['group'], origin=s['origin']))
    return recs


def words(t):
    return max(1, len(t.split()))


def load_replication_open(run, sub=''):
    hist = {r['history_key']: r for r in rows(run / 'open_histories.jsonl')}
    recs = []
    for f in sorted((run / sub / 'open_units').glob('*.json')):
        u = json.loads(f.read_text(encoding='utf-8'))
        if 'excluded' in u:
            continue
        lens = [words(t['content']) for t in hist[u['history_key']]['history'] if t['role'] == 'assistant']
        recs.append(dict(x=float(np.log(np.mean(lens))), n={k: v['n'] for k, v in u['generations'].items()}, cluster=u['history_key'], pool=u['pool']))
    return recs


def load_replication_v21(run, sub=''):
    H = {h['source_id']: h for h in rows(run / 'histories.jsonl')}
    recs = []
    for f in sorted((run / sub / 'units').glob('*.json')):
        u = json.loads(f.read_text(encoding='utf-8'))
        h = H[u['source_id']]
        lens = [words(t['content']) for t in h['history'] if t['role'] == 'assistant']
        recs.append(dict(x=float(np.log(np.mean(lens))), n={k: v['n'] for k, v in u['generations'].items()}, cluster=u['source_id'],
                         rule=h['inst_name'] + '|' + u['request_type']))
    return recs


def show(title, res):
    print(f'\n== {title}   x mean/sd {res["x_mean_sd"]}   level slopes {res["level_slopes"]}')
    for k, v in res.items():
        if isinstance(v, dict) and 'raw' in v:
            print(f"  {k:<22} mean {v['mean']:+.3f} | slope raw {v['raw']['point']:+.3f} {v['raw']['ci']}  within {v['within']['point']:+.3f} {v['within']['ci']}  (n={v['raw']['n_units']}, h={v['raw']['n_histories']})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--transfer-inputs', type=Path, required=True)
    p.add_argument('--transfer-run', type=Path, required=True)
    p.add_argument('--replication', type=Path, nargs='*', default=[], help='replication run directories')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    out = dict(note='exploratory; not registered', results={})
    recs = load_transfer(a.transfer_inputs, a.transfer_run)
    for name, sel in (('transfer_all', recs), ('transfer_open', [r for r in recs if r['group'] == 'open']),
                      ('transfer_qwen_authored', [r for r in recs if r['origin'] == 'qwen']),
                      ('transfer_external_authored', [r for r in recs if r['origin'] != 'qwen'])):
        if len(sel) > 10:
            out['results'][name] = analyse(sel, 'pool')
            show(f'Qwen transfer v1 (L16) {name}', out['results'][name])
    for run in a.replication:
        fam = json.loads((run / 'environment.json').read_text(encoding='utf-8'))['family']
        for sub, tag in (('', 'k4'), ('shallow', 'k2')):
            if not (run / sub / 'open_units').is_dir():
                continue
            o = load_replication_open(run, sub)
            out['results'][f'{fam}_{tag}_open'] = analyse(o, 'pool')
            show(f'{fam} {tag} open units', out['results'][f'{fam}_{tag}_open'])
            v = load_replication_v21(run, sub)
            out['results'][f'{fam}_{tag}_v21'] = analyse(v, 'rule')
            show(f'{fam} {tag} v2.1-style units (within = within rule x request type)', out['results'][f'{fam}_{tag}_v21'])
    write(a.out, out)


if __name__ == '__main__':
    main()

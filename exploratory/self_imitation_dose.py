"""Exploratory three-level dose-response for the self-imitation test (CPU, not registered).

Levels per unit: short rewrite, original history (the registered replication run), long rewrite.
x = log mean words of the history's assistant replies at that level.
Per unit, fits y = a + b*x over the three levels for:
  gap   = log n(B) - log n(C)          (natural format gap)
  steer = log n(C+d) - log n(C-d)      (steering effect)
  B, C  = log n of each format alone   (how strongly each follows history length)
Reports level means, the mean within-unit slope, both segment slopes (linearity) and the same on
units without an explicit length or count constraint. History-cluster bootstrap, 95%.
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import rows, write

_spec = importlib.util.spec_from_file_location('transfer_summarize', ROOT / 'transfer' / 'summarize.py')
_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ts)
LEVELS = ('short', 'original', 'long')
CONSTRAINT = re.compile(r'\b(at least|at most|less than|fewer than|no more than|more than|exactly|under)\s+\d+\s*(words?|sentences?|paragraphs?|bullet|sections?|lines?)'
                        r'|\b\d+\s+(words?|sentences?|paragraphs?|bullet points?|sections?)\b|\bjson\b', re.I)


def logn(g, c):
    return float(np.log(max(g[c]['n'], 1)))


def mean_words(history):
    return float(np.mean([max(1, len(t['content'].split())) for t in history if t['role'] == 'assistant']))


def slope(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--registered-run', type=Path, required=True)
    p.add_argument('--open-units', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    env = json.loads((a.run / 'environment.json').read_text(encoding='utf-8'))
    spec = {u['unit_id']: u for u in rows(a.open_units)}
    regen = {r['history_key']: r for r in rows(a.registered_run / 'open_histories.jsonl')}
    rw = {r['history_key']: r for r in rows(a.run / 'rewrites.jsonl')}
    sub = 'shallow/open_units' if env['family'] == 'llama31' else 'open_units'
    recs = []
    for f in sorted((a.run / 'units').glob('*.json')):
        u = json.loads(f.read_text(encoding='utf-8'))
        if 'excluded' in u:
            continue
        o = json.loads((a.registered_run / sub / f.name).read_text(encoding='utf-8'))['generations']
        gens = dict(short=u['versions']['short']['generations'], long=u['versions']['long']['generations'],
                    original=dict(B=o['B'], C=o['C'], C_plus_d=o['C_plus_mean'], C_minus_d=o['C_minus_mean']))
        hists = dict(short=rw[u['history_key']]['versions']['short'], long=rw[u['history_key']]['versions']['long'],
                     original=regen[u['history_key']]['history'])
        s = spec[u['unit_id']]
        text = ' '.join(s['user_turns']) + ' ' + s['query']
        r = dict(unit_id=u['unit_id'], cluster=u['history_key'], constrained=bool(CONSTRAINT.search(text)),
                 x={v: float(np.log(mean_words(hists[v]))) for v in LEVELS})
        for name, fn in (('gap', lambda g: logn(g, 'B') - logn(g, 'C')), ('steer', lambda g: logn(g, 'C_plus_d') - logn(g, 'C_minus_d')),
                         ('B', lambda g: logn(g, 'B')), ('C', lambda g: logn(g, 'C'))):
            y = {v: fn(gens[v]) for v in LEVELS}
            xs = [r['x'][v] for v in LEVELS]
            r[name] = dict(levels=y, slope=slope(xs, [y[v] for v in LEVELS]),
                           seg1=(y['original'] - y['short']) / (r['x']['original'] - r['x']['short']),
                           seg2=(y['long'] - y['original']) / (r['x']['long'] - r['x']['original']))
        recs.append(r)

    def block(sel):
        rs = [r for r in recs if sel(r)]
        cl = [r['cluster'] for r in rs]
        b = lambda vals: _ts.cluster_boot(vals, cl, level=95)
        out = dict(n=len(rs), mean_x={v: round(float(np.mean([r['x'][v] for r in rs])), 3) for v in LEVELS},
                   mean_words={v: round(float(np.exp(np.mean([r['x'][v] for r in rs]))), 1) for v in LEVELS})
        for name in ('gap', 'steer', 'B', 'C'):
            out[name] = dict(levels={v: b([r[name]['levels'][v] for r in rs]) for v in LEVELS}, slope=b([r[name]['slope'] for r in rs]),
                             seg1=b([r[name]['seg1'] for r in rs]), seg2=b([r[name]['seg2'] for r in rs]),
                             seg2_minus_seg1=b([r[name]['seg2'] - r[name]['seg1'] for r in rs]))
        out['B_slope_minus_C_slope'] = b([r['B']['slope'] - r['C']['slope'] for r in rs])
        return out

    res = dict(family=env['family'], depth=env['depth'], note='Exploratory, not registered. Original level comes from the registered replication run.',
               all=block(lambda r: True), unconstrained=block(lambda r: not r['constrained']))
    write(a.out, res)
    sh = lambda x: f"{x['point']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
    for k in ('all', 'unconstrained'):
        blk = res[k]
        print(f"== {env['family']} {k}: n={blk['n']} mean words of prior replies {blk['mean_words']}")
        for name in ('gap', 'steer', 'B', 'C'):
            m = blk[name]
            print(f"  {name:<5} " + ' '.join(f"{v}={sh(m['levels'][v])}" for v in LEVELS))
            print(f"        slope {sh(m['slope'])}  seg1 {sh(m['seg1'])}  seg2 {sh(m['seg2'])}  seg2-seg1 {sh(m['seg2_minus_seg1'])}")
        print('  B slope - C slope', sh(blk['B_slope_minus_C_slope']))


if __name__ == '__main__':
    main()

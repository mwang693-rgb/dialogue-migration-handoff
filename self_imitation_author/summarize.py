"""Summarize the authorship follow-up to the self-imitation test (CPU only). See self_imitation_author/protocol.json."""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, rows, write

_spec = importlib.util.spec_from_file_location('transfer_summarize', ROOT / 'transfer' / 'summarize.py')
_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ts)
NUM = re.compile(r'\d+(?:[.,]\d+)?')
CONSTRAINT = re.compile(r'\b(at least|at most|less than|fewer than|no more than|more than|exactly|under)\s+\d+\s*(words?|sentences?|paragraphs?|bullet|sections?|lines?)'
                        r'|\b\d+\s+(words?|sentences?|paragraphs?|bullet points?|sections?)\b|\bjson\b', re.I)
OWN, OTHER = ('own_short', 'own_original', 'own_long'), ('other_short', 'other_original', 'other_long')
LEVELS = OTHER + ('own_short', 'own_compact', 'own_original', 'own_long')


def logn(g, c):
    return float(np.log(max(g[c]['n'], 1)))


def x_of(history):
    return float(np.log(np.mean([max(1, len(t['content'].split())) for t in history if t['role'] == 'assistant'])))


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())


def per_unit(gens, xs):
    """gens: level -> generations (B, C, C_plus_d, C_minus_d); xs: level -> x."""
    gap = {lv: logn(g, 'B') - logn(g, 'C') for lv, g in gens.items()}
    steer = {lv: logn(g, 'C_plus_d') - logn(g, 'C_minus_d') for lv, g in gens.items()}
    so = slope([xs[lv] for lv in OWN], [gap[lv] for lv in OWN])
    st = slope([xs[lv] for lv in OTHER], [gap[lv] for lv in OTHER])
    ro = slope([xs[lv] for lv in OWN], [steer[lv] for lv in OWN])
    rt = slope([xs[lv] for lv in OTHER], [steer[lv] for lv in OTHER])
    return dict(A1_own_minus_other=so - st, A2_other_slope=st, slope_own=so, slope_other=st,
                steer_slope_own=ro, steer_slope_other=rt, steer_slope_own_minus_other=ro - rt,
                gap=gap, steer=steer, logB={lv: logn(g, 'B') for lv, g in gens.items()}, logC={lv: logn(g, 'C') for lv, g in gens.items()})


def decide(t):
    a1, a2 = t['A1_own_minus_other']['ci'][0] > 0, t['A2_other_slope']['ci'][0] > 0
    return dict(outcome='partial' if a1 and a2 else 'own_only' if a1 else 'any_author' if a2 else 'inconclusive')


def numbers_kept(orig, new):
    kept = []
    for o, x in zip([t['content'] for t in orig if t['role'] == 'assistant'], [t['content'] for t in new if t['role'] == 'assistant']):
        nums = set(NUM.findall(o))
        if nums:
            kept.append(len(nums & set(NUM.findall(x))) / len(nums))
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True, help='this follow-up run')
    p.add_argument('--v1-run', type=Path, required=True, help='self-imitation v1 Qwen run (own_short, own_long answers and rewrites)')
    p.add_argument('--registered-run', type=Path, required=True, help='registered Qwen replication run')
    p.add_argument('--other-run', type=Path, required=True, help='registered Llama replication run')
    p.add_argument('--other-rewrites', type=Path, required=True)
    p.add_argument('--open-units', type=Path, required=True)
    p.add_argument('--allow-incomplete', action='store_true')
    a = p.parse_args()
    if not a.allow_incomplete:
        assert read(a.run / 'status.json')['phase'] == 'completed'
    spec = {u['unit_id']: u for u in rows(a.open_units)}
    own = {r['history_key']: r for r in rows(a.registered_run / 'open_histories.jsonl')}
    other = {r['history_key']: r for r in rows(a.other_run / 'open_histories.jsonl')}
    other_rw = {r['history_key']: r for r in rows(a.other_rewrites)}
    own_rw = {r['history_key']: r for r in rows(a.v1_run / 'rewrites.jsonl')}
    compact = {r['history_key']: r for r in rows(a.run / 'compact.jsonl')}
    units_all = [json.loads(f.read_text(encoding='utf-8')) for f in sorted((a.run / 'units').glob('*.json'))]
    recs, excluded = [], [u['unit_id'] for u in units_all if 'excluded' in u]
    for u in units_all:
        if 'excluded' in u:
            continue
        v1 = json.loads((a.v1_run / 'units' / f"{u['unit_id']}.json").read_text(encoding='utf-8'))
        if 'excluded' in v1:
            excluded.append(u['unit_id'])
            continue
        hk = u['history_key']
        gens = {lv: u['levels'][lv]['generations'] for lv in u['levels']}
        gens['own_short'], gens['own_long'] = v1['versions']['short']['generations'], v1['versions']['long']['generations']
        hist = dict(other_short=other_rw[hk]['versions']['short'], other_original=other[hk]['history'], other_long=other_rw[hk]['versions']['long'],
                    own_short=own_rw[hk]['versions']['short'], own_original=own[hk]['history'], own_long=own_rw[hk]['versions']['long'],
                    own_compact=compact[hk]['history'])
        xs = {lv: x_of(h) for lv, h in hist.items()}
        s = spec[u['unit_id']]
        r = per_unit(gens, xs)
        r.update(unit_id=u['unit_id'], cluster=hk, x=xs, constrained=bool(CONSTRAINT.search(' '.join(s['user_turns']) + ' ' + s['query'])))
        recs.append(r)

    def boot(fn, level, sel=lambda r: True):
        rs = [r for r in recs if sel(r)]
        return _ts.cluster_boot([fn(r) for r in rs], [r['cluster'] for r in rs], level=level)

    keys = ['A1_own_minus_other', 'A2_other_slope']
    tests = {k: boot(lambda r, k=k: r[k], 97.5) for k in keys}
    manip = float(np.mean([r['x']['other_long'] - r['x']['other_short'] for r in recs]))
    valid = manip > np.log(3)
    res = dict(family='qwen25', depth=16, n_units=len(recs), excluded=excluded,
               manipulation_check=dict(mean_x_other_long_minus_short=round(manip, 3), threshold=round(float(np.log(3)), 3), valid=bool(valid)),
               tests=tests, decision=decide(tests) if valid else dict(outcome='invalid_manipulation'))
    sec = dict(tests_95={k: boot(lambda r, k=k: r[k], 95) for k in keys})
    for k in ('slope_own', 'slope_other', 'steer_slope_own', 'steer_slope_other', 'steer_slope_own_minus_other'):
        sec[k] = boot(lambda r, k=k: r[k], 95)
    unc = lambda r: not r['constrained']
    sec['unconstrained'] = dict(n=sum(map(unc, recs)), **{k: boot(lambda r, k=k: r[k], 95, unc) for k in keys + ['slope_own', 'steer_slope_other']})
    sec['levels'] = {lv: dict(mean_words=round(float(np.exp(np.mean([r['x'][lv] for r in recs]))), 1),
                              gap=boot(lambda r, lv=lv: r['gap'][lv], 95), steer=boot(lambda r, lv=lv: r['steer'][lv], 95),
                              mean_logB=round(float(np.mean([r['logB'][lv] for r in recs])), 3), mean_logC=round(float(np.mean([r['logC'][lv] for r in recs])), 3))
                     for lv in LEVELS}
    kept = [k for hk, c in compact.items() for k in numbers_kept(own[hk]['history'], c['history'])]
    sec['compact'] = dict(numbers_kept=round(float(np.mean(kept)), 3) if kept else None, fallbacks=sum(len(c['fallbacks']) for c in compact.values()),
                          gap_compact_minus_short=boot(lambda r: r['gap']['own_compact'] - r['gap']['own_short'], 95),
                          gap_original_minus_compact=boot(lambda r: r['gap']['own_original'] - r['gap']['own_compact'], 95))
    same, gaps_reg = dict(B=0, C=0), []
    for r in recs:
        g = json.loads((a.registered_run / 'open_units' / f"{r['unit_id']}.json").read_text(encoding='utf-8'))['generations']
        here = json.loads((a.run / 'units' / f"{r['unit_id']}.json").read_text(encoding='utf-8'))['levels']['own_original']['generations']
        for c in same:
            same[c] += g[c]['text'] == here[c]['text']
        gaps_reg.append(logn(g, 'B') - logn(g, 'C'))
    sec['reproducibility'] = dict(identical_text=same, n=len(recs), mean_gap_registered=round(float(np.mean(gaps_reg)), 3),
                                  mean_gap_here=round(float(np.mean([r['gap']['own_original'] for r in recs])), 3))
    res['secondary'] = sec
    res['note'] = 'Decision per protocol (97.5% intervals, two tests). Everything under secondary is descriptive.'
    write(a.run / 'summary.json', res)
    sh = lambda x: f"{x['point']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
    print('units', len(recs), 'excluded', len(excluded), '| manipulation', res['manipulation_check'])
    for k in keys:
        print(f'  {k:<20} {sh(tests[k])}')
    print('  decision', res['decision'])
    print('  slope own', sh(sec['slope_own']), 'other', sh(sec['slope_other']), '| steer slope own', sh(sec['steer_slope_own']), 'other', sh(sec['steer_slope_other']))
    for lv, m in sec['levels'].items():
        print(f"  {lv:<15} words {m['mean_words']:>6}  gap {sh(m['gap'])}  steer {sh(m['steer'])}")
    print('  compact', json.dumps({k: (sh(v) if isinstance(v, dict) else v) for k, v in sec['compact'].items()}))
    print('  reproducibility', sec['reproducibility'])


if __name__ == '__main__':
    main()

"""Summarize one model's self-imitation vs conversation-mode run (CPU only). See self_imitation/protocol.json."""
import argparse
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, rows, write

_spec = importlib.util.spec_from_file_location('transfer_summarize', ROOT / 'transfer' / 'summarize.py')
_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ts)
NUM = re.compile(r'\d+(?:[.,]\d+)?')


def logn(g, c):
    return float(np.log(max(g[c]['n'], 1)))


def words(t):
    return max(1, len(t.split()))


def per_unit(u):
    s, l = u['versions']['short']['generations'], u['versions']['long']['generations']
    gap = {v: logn(g, 'B') - logn(g, 'C') for v, g in (('short', s), ('long', l))}
    steer = {v: logn(g, 'C_plus_d') - logn(g, 'C_minus_d') for v, g in (('short', s), ('long', l))}
    return dict(T1_mode_format=gap['short'], T2_mode_steering=steer['short'], T3_imitation_format=gap['long'] - gap['short'],
                T4_imitation_steering=steer['long'] - steer['short'], gap_long=gap['long'], steer_long=steer['long'],
                C_long_minus_short=logn(l, 'C') - logn(s, 'C'), B_long_minus_short=logn(l, 'B') - logn(s, 'B'))


def decide(t):
    mode = t['T1_mode_format']['ci'][0] > 0 and t['T2_mode_steering']['ci'][0] > 0
    imit = t['T3_imitation_format']['ci'][0] > 0 and t['T4_imitation_steering']['ci'][0] > 0
    return dict(mode_supported=mode, imitation_supported=imit,
                outcome='both' if mode and imit else 'mode_only' if mode else 'imitation_only' if imit else 'neither')


def rewrite_stats(rewrites, regen):
    ratio, kept, short_frac = [], defaultdict(list), {}
    for r in rewrites:
        orig = [t['content'] for t in regen[r['history_key']]['history'] if t['role'] == 'assistant']
        ver = {v: [t['content'] for t in r['versions'][v] if t['role'] == 'assistant'] for v in ('short', 'long')}
        mw = {v: np.mean([words(x) for x in ver[v]]) for v in ver}
        mo = np.mean([words(x) for x in orig])
        ratio.append(np.log(mw['long']) - np.log(mw['short']))
        short_frac[r['history_key']] = mw['short'] / mo
        for v in ver:
            for o, x in zip(orig, ver[v]):
                nums = set(NUM.findall(o))
                if nums:
                    kept[v].append(len(nums & set(NUM.findall(x))) / len(nums))
    return dict(log_long_over_short=float(np.mean(ratio)), short_over_original=short_frac,
                numbers_kept={v: round(float(np.mean(x)), 3) if x else None for v, x in kept.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--registered-run', type=Path, required=True, help='the replication run the units come from')
    p.add_argument('--allow-incomplete', action='store_true')
    a = p.parse_args()
    if not a.allow_incomplete:
        assert read(a.run / 'status.json')['phase'] == 'completed'
    env = read(a.run / 'environment.json')
    units_all = [json.loads(f.read_text(encoding='utf-8')) for f in sorted((a.run / 'units').glob('*.json'))]
    units = [u for u in units_all if 'excluded' not in u]
    vals = [per_unit(u) for u in units]
    cl = [u['history_key'] for u in units]
    boot = lambda key, level, sel=None: _ts.cluster_boot([v[key] for i, v in enumerate(vals) if sel is None or sel[i]],
                                                        [c for i, c in enumerate(cl) if sel is None or sel[i]], level=level)
    keys = ['T1_mode_format', 'T2_mode_steering', 'T3_imitation_format', 'T4_imitation_steering']
    tests = {k: boot(k, 97.5) for k in keys}
    regen = {r['history_key']: r for r in rows(a.registered_run / 'open_histories.jsonl')}
    rw = rewrite_stats(rows(a.run / 'rewrites.jsonl'), regen)
    valid = rw['log_long_over_short'] > np.log(3)
    res = dict(family=env['family'], depth=env['depth'], n_units=len(units), excluded=[u['unit_id'] for u in units_all if 'excluded' in u],
               manipulation_check=dict(mean_log_long_over_short=round(rw['log_long_over_short'], 3), threshold=round(float(np.log(3)), 3), valid=bool(valid)),
               tests=tests, decision=decide(tests) if valid else dict(outcome='invalid_manipulation'))
    sel = [rw['short_over_original'][u['history_key']] <= 1 / 3 for u in units]
    res['secondary'] = dict(
        tests_95={k: boot(k, 95) for k in keys},
        tests_97_5_short_at_most_third={k: boot(k, 97.5, sel) for k in keys}, n_short_at_most_third=int(sum(sel)),
        gap_long=boot('gap_long', 95), steer_long=boot('steer_long', 95),
        C_long_minus_short=boot('C_long_minus_short', 95), B_long_minus_short=boot('B_long_minus_short', 95),
        numbers_kept=rw['numbers_kept'],
        fallbacks=sum(len(r['fallbacks']) for r in rows(a.run / 'rewrites.jsonl')),
        mean_tokens={v: {c: float(np.mean([u['versions'][v]['generations'][c]['n'] for u in units])) for c in ('B', 'C', 'C_plus_d', 'C_minus_d')}
                     for v in ('short', 'long')})
    sub = 'shallow/open_units' if env['family'] == 'llama31' else 'open_units'
    orig = {}
    for u in units:
        g = json.loads((a.registered_run / sub / f"{u['unit_id']}.json").read_text(encoding='utf-8'))['generations']
        orig[u['unit_id']] = dict(gap=logn(g, 'B') - logn(g, 'C'), steer=logn(g, 'C_plus_mean') - logn(g, 'C_minus_mean'))
    res['secondary']['original_history'] = {k: _ts.cluster_boot([orig[u['unit_id']][k] for u in units], cl, level=95) for k in ('gap', 'steer')}
    res['note'] = 'Decision per protocol (97.5% intervals, two families per model). Everything under secondary is descriptive.'
    write(a.run / 'summary.json', res)
    sh = lambda x: f"{x['point']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
    print(env['family'], 'depth', env['depth'], 'units', len(units), 'excluded', len(res['excluded']), '| manipulation', res['manipulation_check'])
    for k in keys:
        print(f'  {k:<24} {sh(tests[k])}')
    print('  decision', res['decision'])
    print('  original history: gap', sh(res['secondary']['original_history']['gap']), 'steer', sh(res['secondary']['original_history']['steer']))
    print('  long: gap', sh(res['secondary']['gap_long']), 'steer', sh(res['secondary']['steer_long']))
    print('  mean tokens', json.dumps({v: {c: round(x, 1) for c, x in m.items()} for v, m in res['secondary']['mean_tokens'].items()}))


if __name__ == '__main__':
    main()

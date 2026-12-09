"""Summarize one model's multi-model length-control run (CPU only), with length_control/summarize.py unchanged."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, write

_spec = importlib.util.spec_from_file_location('length_control_summarize', ROOT / 'length_control' / 'summarize.py')
LC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LC)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--allow-incomplete', action='store_true')
    a = p.parse_args()
    if not a.allow_incomplete:
        assert read(a.run / 'status.json')['phase'] == 'completed'
    env = read(a.run / 'environment.json')
    units = [json.loads(f.read_text(encoding='utf-8')) for f in sorted((a.run / 'units').glob('*.json'))]
    s = LC.stats(units)
    res = dict(family=env['family'], depth=env['depth'], cos_d_l=env['cos_d_l'], n_units=len(units), decision=LC.decide(s), **s,
               c_plus_d_identical_to_registered=sum(u['c_plus_d_identical_to_registered'] for u in units),
               note='Decision per protocol (95% intervals). Everything except the decision and its three inputs is secondary.')
    write(a.run / 'summary.json', res)
    sh = lambda x: f"{x['point']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
    print(env['family'], 'depth', env['depth'], 'cos(d,l)', round(env['cos_d_l'], 3), 'units', len(units), 'decision', res['decision'])
    print('  M', sh(s['M']), '| L_perp', sh(s['L_perp']), '| S_len', sh(s['S_len']))
    print('  shift d', sh(s['shift_d']), 'd_perp', sh(s['shift_dperp']), 'd_par', sh(s['shift_dpar']))
    print('  mean tokens', {k: round(v, 1) for k, v in s['mean_tokens'].items()}, 'cap hits', s['cap_hits'])
    print('  C+d identical to registered run:', res['c_plus_d_identical_to_registered'], '/', len(units))


if __name__ == '__main__':
    main()

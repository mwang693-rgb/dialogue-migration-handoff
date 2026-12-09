"""Exploratory (CPU): cosine between each model's format direction and its instruction length direction.

d_L = mean over the run's histories of (B - C) at the last prompt token, ordinary request (the vector
the replication steers with, before cross-fitting); g_L = the balanced mean over ordinary and change.
l_L comes from exploratory/length_direction_multimodel.py. Also reports the share of d's squared norm
that lies along l, and the cosine expected between two random directions (about 1/sqrt(hidden)).

Not registered; nothing here enters a confirmatory claim.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, rows, write


def unit(v):
    return v / np.linalg.norm(v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', nargs='+', required=True, help='run_dir=l_file.pt for each model')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    out = dict(note='exploratory; not registered', models={})
    for pair in a.pairs:
        run, lfile = (Path(x) for x in pair.split('='))
        env = read(run / 'environment.json')
        L_ = torch.load(lfile, weights_only=True)
        layers = [L for L in L_['layers'] if L > 0]
        sources = sorted(h['source_id'] for h in rows(run / 'histories.jsonl'))
        Do = {L: 0 for L in layers}
        Dc = {L: 0 for L in layers}
        for s in sources:
            st = {(r['request_type'], r['condition'], r['layer']): r['vector'].double().numpy()
                  for r in torch.load(run / 'activations' / f'{s}.pt', weights_only=True)['records']}
            for L in layers:
                Do[L] = Do[L] + st['ordinary', 'B', L] - st['ordinary', 'C', L]
                Dc[L] = Dc[L] + st['change', 'B', L] - st['change', 'C', L]
        res = dict(steer_k4=env['steer_layer'], steer_k2=env.get('shallow_layer'), n_pairs_l=L_['n_pairs'],
                   random_cos_scale=round(1 / np.sqrt(env['hidden']), 4), layers={})
        for L in layers:
            d = Do[L] / len(sources)
            g = (Do[L] + Dc[L]) / (2 * len(sources))
            l = L_['l'][L].double().numpy()
            c = float(unit(d) @ unit(l))
            res['layers'][L] = dict(relative_depth=round(L / env['n_layers'], 3), cos_d_l=round(c, 3), cos_g_l=round(float(unit(g) @ unit(l)), 3),
                                    share_of_d_along_l=round(c * c, 3), norm_d=round(float(np.linalg.norm(d)), 2), norm_l=round(float(np.linalg.norm(l)), 2))
        out['models'][env['family']] = res
        print(f"\n{env['family']} (l from {L_['n_pairs']} pairs; random |cos| scale {res['random_cos_scale']}; steering layers k4 L{res['steer_k4']}, k2 L{res['steer_k2']})")
        print(f"{'L':>3} {'depth':>6} {'cos(d,l)':>9} {'cos(g,l)':>9} {'|d|':>8} {'|l|':>8}")
        for L, r in res['layers'].items():
            print(f"{L:>3} {r['relative_depth']:>6.2f} {r['cos_d_l']:>9.3f} {r['cos_g_l']:>9.3f} {r['norm_d']:>8.2f} {r['norm_l']:>8.2f}")
    write(a.out, out)


if __name__ == '__main__':
    main()

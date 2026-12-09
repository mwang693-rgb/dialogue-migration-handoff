"""Exploratory (CPU): ideas 6 and 7 on every model of the multi-model replication.

For each replication run (its own histories, last-prompt-token states at depths round(L*k/7)):

7. Per depth, split D = B - C (one per history and request type) into a shared direction g, a
   request-type part q, a history part a_s and a residual (same two-way layout as
   exploratory/format_subspace.py, after Buerger et al. 2024). Also the ordinary-pair energy share
   of the mean direction, |g| relative to the pasted state norm, and how much the history part is
   explained by the rule.
6. Per history, does the representation predict behaviour?  Scores: projection of a_s on g and |D|.
   Behaviour: native-minus-pasted log length, teacher-forced KL(B||C), and the per-history steering
   gain (log n(C+mean) - log n(C-mean)) at the registered k = 4 depth and the k = 2 follow-up depth.
   Spearman correlations raw and within rule (both variables centred by rule, permutation within rule).

Not registered; nothing here enters a confirmatory claim.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, rows, write

RNG = np.random.default_rng(453)
RT = ('ordinary', 'change')


def unit(v):
    return v / np.linalg.norm(v)


def decompose(X):
    """X: (S, 2, d) with [:, 0] ordinary and [:, 1] change. D = g + p_r q + a_s + e, p = +1 / -1."""
    g = X.mean((0, 1))
    q = (X[:, 0].mean(0) - X[:, 1].mean(0)) / 2
    a = X.mean(1) - g
    e = X - (g + a[:, None, :] + np.stack([q, -q])[None])
    ss = lambda Y: float((Y ** 2).sum())
    total = ss(X)
    parts = dict(shared=ss(np.broadcast_to(g, X.shape)), request=ss(np.broadcast_to(np.stack([q, -q])[None], X.shape)),
                 history=ss(np.broadcast_to(a[:, None, :], X.shape)), residual=ss(e))
    return g, q, a, {k: round(v / total, 4) for k, v in parts.items()}


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(x, y, groups=None, n=2000):
    """Raw Spearman, or within groups (ranks centred by group, labels permuted within group)."""
    rx, ry = ranks(np.asarray(x, float)), ranks(np.asarray(y, float))
    if groups is not None:
        groups = np.asarray(groups)
        for gname in set(groups):
            m = groups == gname
            rx[m] -= rx[m].mean()
            ry[m] -= ry[m].mean()
    r = float(np.corrcoef(rx, ry)[0, 1])
    null = []
    for _ in range(n):
        if groups is None:
            ry_p = RNG.permutation(ry)
        else:
            ry_p = ry.copy()
            for gname in set(groups):
                idx = np.where(groups == gname)[0]
                ry_p[idx] = ry[RNG.permutation(idx)]
        null.append(np.corrcoef(rx, ry_p)[0, 1])
    return dict(rho=round(r, 3), p_perm=round(float((np.abs(null) >= abs(r)).mean()), 4))


def eta2(x, labels):
    x = np.asarray(x, float)
    labels = np.asarray(labels)
    sst = ((x - x.mean()) ** 2).sum()
    ssb = sum((labels == g).sum() * (x[labels == g].mean() - x.mean()) ** 2 for g in set(labels))
    return round(float(ssb / sst), 3)


def steering_gain(units_dir, sources):
    out = {}
    if not units_dir.is_dir():
        return None
    for s in sources:
        v = []
        for r in RT:
            f = units_dir / f'{s}_{r}.json'
            if f.exists():
                g = json.loads(f.read_text(encoding='utf-8'))['generations']
                v.append(np.log(max(g['C_plus_mean']['n'], 1)) - np.log(max(g['C_minus_mean']['n'], 1)))
        if v:
            out[s] = float(np.mean(v))
    return out if len(out) == len(sources) else None


def analyse(run):
    env = read(run / 'environment.json')
    layers = [L for L in env['capture_layers'] if L > 0]
    k4 = env['steer_layer']
    k2 = read(run / 'shallow' / 'environment.json')['depth'] if (run / 'shallow' / 'environment.json').exists() else None
    H = {h['source_id']: h for h in rows(run / 'histories.jsonl')}
    sources = sorted(H)
    rule = np.array([H[s]['inst_name'] for s in sources])
    D = {L: np.zeros((len(sources), 2, env['hidden'])) for L in layers}
    hC = {L: [] for L in layers}
    for i, s in enumerate(sources):
        st = {(r['request_type'], r['condition'], r['layer']): r['vector'].double().numpy()
              for r in torch.load(run / 'activations' / f'{s}.pt', weights_only=True)['records']}
        for L in layers:
            for j, r in enumerate(RT):
                D[L][i, j] = st[r, 'B', L] - st[r, 'C', L]
            hC[L].append(np.linalg.norm(st['ordinary', 'C', L]))

    res = dict(family=env['family'], n_layers=env['n_layers'], n_histories=len(sources), steer_k4=k4, steer_k2=k2, layers={})
    for L in layers:
        X = D[L]
        g, q, a, parts = decompose(X)
        Do = X[:, 0]
        m = Do.mean(0)
        energy = float(((Do @ unit(m)) ** 2).sum() / (Do ** 2).sum())
        _, S, Vt = np.linalg.svd(a, full_matrices=False)
        pc1 = a @ Vt[0]
        half = RNG.permutation(len(sources))
        h1, h2 = half[: len(half) // 2], half[len(half) // 2:]
        qh = lambda h: (X[h, 0] - X[h, 1]).mean(0) / 2
        res['layers'][L] = dict(
            relative_depth=round(L / env['n_layers'], 3), parts=parts,
            ordinary_mean_dir_energy_share=round(energy, 3),
            g_norm_over_h=round(float(np.linalg.norm(g) / np.mean(hC[L])), 3),
            q_over_g=round(float(np.linalg.norm(q) / np.linalg.norm(g)), 3),
            cos_q_halves=round(float(unit(qh(h1)) @ unit(qh(h2))), 3),
            history_pc1_share=round(float(S[0] ** 2 / (S ** 2).sum()), 3),
            history_pc1_eta2_rule=eta2(pc1, rule), proj_on_g_eta2_rule=eta2(a @ unit(g), rule),
            proj_on_g_by_rule={r: round(float((a @ unit(g))[rule == r].mean()), 3) for r in sorted(set(rule))})

    # cosine between the shared directions of different depths (same residual-stream basis)
    G = {L: unit(decompose(D[L])[0]) for L in layers}
    res['cos_g_between_depths'] = {f'{L1}-{L2}': round(float(G[L1] @ G[L2]), 3) for i, L1 in enumerate(layers) for L2 in layers[i + 1:]}

    # ---- idea 6: per-history representation vs behaviour
    base = {s: read(run / 'baseline' / f'{s}.json') for s in sources}
    u4 = {(s, r): json.loads((run / 'units' / f'{s}_{r}.json').read_text(encoding='utf-8')) for s in sources for r in RT}
    beh = dict(
        log_len_B_minus_C=[np.mean([np.log(max(base[s][r]['B']['n'], 1)) - np.log(max(base[s][r]['C']['n'], 1)) for r in RT]) for s in sources],
        kl_B_C=[np.mean([u4[s, r]['teacher_forced']['B']['C']['kl_mean'] for r in RT]) for s in sources])
    g4 = steering_gain(run / 'units', sources)
    g2 = steering_gain(run / 'shallow' / 'units', sources)
    if g4:
        beh[f'steer_gain_L{k4}'] = [g4[s] for s in sources]
    if g2:
        beh[f'steer_gain_L{k2}'] = [g2[s] for s in sources]
    res['behaviour_by_rule'] = {k: {r: round(float(np.mean(np.asarray(v)[rule == r])), 3) for r in sorted(set(rule))} for k, v in beh.items()}
    res['rep_vs_behaviour'] = {}
    for L in layers:
        X = D[L]
        g, q, a, _ = decompose(X)
        scores = dict(proj_on_g=a @ unit(g), norm_D=np.linalg.norm(X, axis=2).mean(1))
        res['rep_vs_behaviour'][L] = {sc: {b: dict(raw=spearman(sv, bv), within_rule=spearman(sv, bv, rule))
                                           for b, bv in beh.items()} for sc, sv in scores.items()}
    return res


def show(res):
    print(f"\n=== {res['family']}  ({res['n_histories']} histories, {res['n_layers']} layers; steering k=4 L{res['steer_k4']}, k=2 L{res['steer_k2']})")
    print(f"{'L':>3} {'depth':>6} {'shared':>7} {'request':>8} {'history':>8} {'resid':>6} {'E_mean':>7} {'|g|/|h|':>8} {'q/g':>5} {'PC1 eta2(rule)':>15}")
    for L, r in res['layers'].items():
        p = r['parts']
        print(f"{L:>3} {r['relative_depth']:>6.2f} {p['shared']:>7.3f} {p['request']:>8.3f} {p['history']:>8.3f} {p['residual']:>6.3f} "
              f"{r['ordinary_mean_dir_energy_share']:>7.3f} {r['g_norm_over_h']:>8.3f} {r['q_over_g']:>5.2f} {r['history_pc1_eta2_rule']:>15.3f}")
    print('behaviour by rule:', json.dumps(res['behaviour_by_rule']))
    for L, sc in res['rep_vs_behaviour'].items():
        if L not in (res['steer_k2'], res['steer_k4']):
            continue
        print(f'  L{L} proj_on_g vs:', '; '.join(f"{b} raw {c['raw']['rho']:+.2f} (p{c['raw']['p_perm']}) within {c['within_rule']['rho']:+.2f} (p{c['within_rule']['p_perm']})"
                                              for b, c in sc['proj_on_g'].items()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, nargs='+', required=True, help='replication run directories')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    out = dict(note='exploratory; not registered', models={})
    for run in a.runs:
        res = analyse(run)
        out['models'][res['family']] = res
        show(res)
    write(a.out, out)


if __name__ == '__main__':
    main()

"""Exploratory (GPU, forward passes only): the "detailed vs brief" instruction length direction l
(Stolfo et al., ICLR 2025), estimated for any replication model exactly as in length control v1, so
it can be compared with that model's own format direction d.

For each of the run's own histories (ordinary request) and both forms (B native, C pasted), the
length-control instructions are appended to the last user turn. l_L is the mean of
h_L(detailed) - h_L(brief) at the last prompt token, at every capture depth round(L*k/7).

Not registered; nothing here enters a confirmatory claim.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'replication'))
sys.path.insert(0, str(ROOT / 'intervention'))
from confirmation.common import read, request_text, rows
from engine import FAMILIES, Engine, depth_layers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=sorted(FAMILIES), required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--histories', type=Path, required=True, help="the replication run's histories.jsonl")
    p.add_argument('--v21', type=Path, required=True, help='folder with the v2.1 protocol.json')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    import torch
    texts = read(ROOT / 'length_control' / 'protocol.json')['length_direction']['instructions']
    v21 = read(a.v21 / 'protocol.json')
    e = Engine(a.model, a.family)
    layers = depth_layers(e.n_layers)
    total, n = {L: 0 for L in layers}, 0
    for h in rows(a.histories):
        q = request_text(h['question'], 'ordinary', 'B', v21, h)
        for form in ('B', 'C'):
            st = {k: e.generate(e.prompt(h['history'], q + texts[k], form), 1, capture=layers)['states'] for k in ('detailed', 'brief')}
            for L in layers:
                total[L] = total[L] + (st['detailed'][L].double() - st['brief'][L].double())
            n += 1
    torch.save(dict(family=a.family, layers=layers, n_pairs=n, texts=texts, l={L: (total[L] / n).float() for L in layers}), a.out)
    print(a.family, 'pairs', n, 'norms', {L: round(float((total[L] / n).norm()), 2) for L in layers})


if __name__ == '__main__':
    main()

"""Build the frozen inputs for one model of the multi-model length control (CPU).

Writes <out>/<family>/vectors.pt (d, l, d_par, d_perp, len at the registered depth) and manifest.json
(hashes of the sources: the length-direction file, the direction file and the run's open units).
"""
import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, sha, write


def folder_hash(d):
    h = hashlib.sha256()
    for f in sorted(d.glob('*.json')):
        h.update(f.name.encode() + b'\0' + bytes.fromhex(sha(f)))
    return h.hexdigest()


def decompose(d, l):
    lu = l / l.norm()
    d_par = (d @ lu) * lu
    return dict(d=d, d_par=d_par, d_perp=d - d_par, len=lu * d.norm())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', required=True)
    p.add_argument('--run', type=Path, required=True, help='registered replication run directory')
    p.add_argument('--l-file', type=Path, required=True, help='output of exploratory/length_direction_multimodel.py')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--protocol', type=Path, default=ROOT / 'length_control_mm/protocol.json')
    a = p.parse_args()
    import torch
    cfg = read(a.protocol)['models'][a.family]
    depth = cfg['depth']
    if a.family == 'llama31':
        src = a.run / 'shallow' / 'directions_shallow.pt'
        dirs = torch.load(src, weights_only=True)
        assert dirs['depth'] == depth
        d = dirs['full_mean'].double()
        ref_dir = a.run / 'shallow' / 'open_units'
    else:
        src = a.run / 'directions.pt'
        d = torch.load(src, weights_only=True)['full_mean'][depth].double()
        ref_dir = a.run / 'open_units'
    L = torch.load(a.l_file, weights_only=True)
    assert L['family'] == a.family and depth in L['l']
    l = L['l'][depth].double()
    v = decompose(d, l)
    out = a.out / a.family
    out.mkdir(parents=True, exist_ok=True)
    cos = float(d @ l / (d.norm() * l.norm()))
    torch.save(dict(family=a.family, depth=depth, l=l.float(), cos_d_l=cos, **{k: x.float() for k, x in v.items()}), out / 'vectors.pt')
    write(out / 'manifest.json', dict(
        family=a.family, depth=depth, cos_d_l=round(cos, 4), norms={k: round(float(x.norm()), 3) for k, x in v.items()},
        l_file_sha256=sha(a.l_file), l_pairs=L['n_pairs'], direction_source=src.relative_to(a.run).as_posix(), direction_source_sha256=sha(src),
        open_units_folder_sha256=folder_hash(a.run / 'open_units'), open_histories_sha256=sha(a.run / 'open_histories.jsonl'),
        c_plus_d_reference_folder_sha256=folder_hash(ref_dir), vectors_sha256=sha(out / 'vectors.pt')))
    print(a.family, 'depth', depth, 'cos(d,l)', round(cos, 4), {k: round(float(x.norm()), 3) for k, x in v.items()})


if __name__ == '__main__':
    main()

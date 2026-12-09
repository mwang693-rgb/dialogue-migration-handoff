"""Registered multi-model length control (GPU). See length_control_mm/protocol.json.

For each open unit of a finished replication run: reuse the registered B and C answers, generate
C + d, C + d_perp, C - d_perp, C + d_par and C + len at the model's registered depth, and compute
teacher-forced KL along the B answer. Unit files use the layout of length control v1, so
length_control/summarize.py applies unchanged.
"""
import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'replication'))
sys.path.insert(0, str(ROOT / 'intervention'))
from confirmation.common import append, read, rows, sha, write
from engine import FAMILIES, Engine

_spec = importlib.util.spec_from_file_location('replication_run', ROOT / 'replication' / 'run.py')
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

PLAN = {'C_plus_d': ('C', 'd', 1), 'C_plus_dperp': ('C', 'd_perp', 1), 'C_minus_dperp': ('C', 'd_perp', -1),
        'C_plus_dpar': ('C', 'd_par', 1), 'C_plus_len': ('C', 'len', 1)}
TF_B = ['C', 'C_plus_d', 'C_plus_dperp', 'C_minus_dperp', 'C_plus_dpar', 'C_plus_len']


def strip(g):
    return {k: v for k, v in g.items() if k not in ('exact_vs_B', 'exact_vs_C', 'prompt_tokens')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=sorted(FAMILIES), required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True, help='registered replication run directory')
    p.add_argument('--open-units', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True, help='folder with <family>/vectors.pt and manifest.json')
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--protocol', type=Path, default=ROOT / 'length_control_mm/protocol.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', type=int, default=0, help='plumbing check: first N units, cap 8, no registration')
    a = p.parse_args()
    from steer import Steer
    import torch
    cfg = read(a.protocol)
    vec_file = a.inputs / a.family / 'vectors.pt'
    if a.smoke:
        reg = dict(status='smoke_test_not_registered')
    else:
        reg = read(a.registration)
        assert cfg['status'] == 'reviewed' and reg['status'] == 'registered_before_generation'
        assert sha(a.protocol) == reg['protocol_sha256'] and sha(a.open_units) == reg['open_units_sha256']
        assert sha(vec_file) == reg['inputs'][a.family]['vectors_sha256']
        for f, d in reg['code_sha256'].items():
            assert sha(ROOT / f) == d, f'code changed after registration: {f}'
    if a.resume:
        assert a.out.is_dir() and read(a.out / 'registration.json') == reg
        append(a.out / 'restarts.jsonl', dict(utc=R.now()))
    else:
        assert not a.out.exists()
        (a.out / 'units').mkdir(parents=True)
        write(a.out / 'registration.json', reg)
        write(a.out / 'protocol.json', cfg)
    status = lambda **k: write(a.out / 'status.json', dict(utc=R.now(), family=a.family, **k))
    try:
        status(phase='loading')
        V = torch.load(vec_file, weights_only=True)
        depth = V['depth']
        assert depth == cfg['models'][a.family]['depth']
        e = Engine(a.model, a.family)
        cap = 8 if a.smoke else cfg['cap']
        write(a.out / 'environment.json', dict(family=a.family, depth=depth, cap=cap, cos_d_l=V['cos_d_l'],
                                               torch=torch.__version__, device=torch.cuda.get_device_name(0) if e.device == 'cuda' else 'cpu'))
        spec = {u['unit_id']: u for u in rows(a.open_units)}
        regen = {r['history_key']: r for r in rows(a.run / 'open_histories.jsonl')}
        ref_dir = a.run / ('shallow/open_units' if a.family == 'llama31' else 'open_units')
        regs = [json.loads(f.read_text(encoding='utf-8')) for f in sorted((a.run / 'open_units').glob('*.json'))]
        regs = [u for u in regs if 'excluded' not in u]
        if a.smoke:
            regs = regs[:a.smoke]
        for reg_unit in regs:
            uid = reg_unit['unit_id']
            path = a.out / 'units' / f'{uid}.json'
            if path.exists():
                continue
            status(phase='open', unit_id=uid, done=len(list((a.out / 'units').glob('*.json'))), total=len(regs))
            u = spec[uid]
            hist = regen[u['history_key']]['history']
            ids = {k: e.prompt(hist, u['query'], k, u['serializer']) for k in ('B', 'C')}
            assert {k: len(v) for k, v in ids.items()} == reg_unit['prompt_tokens'], 'prompt differs from the registered run'
            gens = {k: strip(reg_unit['generations'][k]) for k in ('B', 'C')}
            for name, (form, key, sign) in PLAN.items():
                with Steer(e.model, depth, sign * V[key]) as st:
                    g = e.generate(ids[form], cap, st)
                assert st.calls[0] == (len(ids[form]), len(ids[form]) - 1) and all(c == (1, 0) for c in st.calls[1:])
                gens[name] = R.gen_record(e, g)
            stored = json.loads((ref_dir / f'{uid}.json').read_text(encoding='utf-8'))['generations']['C_plus_mean']['generated_ids']
            reference = gens['B']['generated_ids']
            with Steer(e.model, depth, None) as st:
                ref_logp = e.tf_logprobs(ids['B'], reference, st)
            tf = {}
            for name in TF_B:
                form, vec = ('C', None) if name == 'C' else (PLAN[name][0], PLAN[name][2] * V[PLAN[name][1]])
                with Steer(e.model, depth, vec) as st:
                    logp = e.tf_logprobs(ids[form], reference, st)
                if vec is not None:
                    assert st.calls == [(len(ids[form]) + len(reference) - 1, len(ids[form]) - 1)]
                tf[name] = e.kl_summary(ref_logp, logp, reference)
                del logp
            del ref_logp
            R.save_json(path, dict(unit_id=uid, pool=u['pool'], group='open', history_key=u['history_key'], key=u['key'], depth=depth,
                                   prompt_tokens={k: len(v) for k, v in ids.items()}, generations=gens, teacher_forced={'B': tf},
                                   c_plus_d_identical_to_registered=gens['C_plus_d']['generated_ids'] == stored))
            if e.device == 'cuda':
                torch.cuda.empty_cache()
        status(phase='completed', units=len(list((a.out / 'units').glob('*.json'))))
    except Exception:
        status(phase='failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()

"""Registered self-imitation vs conversation-mode test (GPU). See self_imitation/protocol.json.

Phase 1 (rewrites): every assistant reply of each open-unit history is rewritten by the same model into a
very short and a very long version (same content), one independent single-turn request each.
Phase 2 (units): for each open unit and each history version (short, long): B, C, C + d and C - d.
Both phases resume from their own files.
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

VERSIONS = ('short', 'long')


def direction_source(run, family):
    return run / 'shallow' / 'directions_shallow.pt' if family == 'llama31' else run / 'directions.pt'


def load_direction(run, family, depth):
    import torch
    d = torch.load(direction_source(run, family), weights_only=True)
    if family == 'llama31':
        assert d['depth'] == depth
        return d['full_mean'].float()
    return d['full_mean'][depth].float()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family', choices=sorted(FAMILIES), required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True, help='registered replication run directory')
    p.add_argument('--open-units', type=Path, required=True)
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--protocol', type=Path, default=ROOT / 'self_imitation/protocol.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', type=int, default=0, help='plumbing check: first N units, every cap 8, no registration')
    a = p.parse_args()
    from steer import Steer
    import torch
    cfg = read(a.protocol)
    mcfg = cfg['models'][a.family]
    if a.smoke:
        reg = dict(status='smoke_test_not_registered')
    else:
        reg = read(a.registration)
        assert cfg['status'] == 'reviewed' and reg['status'] == 'registered_before_generation'
        assert sha(a.protocol) == reg['protocol_sha256'] and sha(a.open_units) == reg['open_units_sha256']
        inp = reg['inputs'][a.family]
        assert sha(direction_source(a.run, a.family)) == inp['direction_source_sha256']
        assert sha(a.run / 'open_histories.jsonl') == inp['open_histories_sha256']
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
        depth = mcfg['depth']
        d = load_direction(a.run, a.family, depth)
        e = Engine(a.model, a.family)
        cap = 8 if a.smoke else cfg['cap']
        rcap = {k: (8 if a.smoke else v) for k, v in cfg['rewrites']['caps'].items()}
        limit = e.spec['max_context'] - cap
        write(a.out / 'environment.json', dict(family=a.family, depth=depth, cap=cap, rewrite_caps=rcap, d_norm=float(d.norm()),
                                               torch=torch.__version__, device=torch.cuda.get_device_name(0) if e.device == 'cuda' else 'cpu'))
        spec = {u['unit_id']: u for u in rows(a.open_units)}
        regen = {r['history_key']: r for r in rows(a.run / 'open_histories.jsonl')}
        regs = [json.loads(f.read_text(encoding='utf-8')) for f in sorted((a.run / 'open_units').glob('*.json'))]
        regs = [u for u in regs if 'excluded' not in u]
        if a.smoke:
            regs = regs[:a.smoke]

        # ---- phase 1: rewrites
        rw_path = a.out / 'rewrites.jsonl'
        rewrites = {r['history_key']: r for r in rows(rw_path)} if rw_path.exists() else {}
        keys = sorted({u['history_key'] for u in regs})
        prompts = {v: cfg['rewrites'][f'{v}_prompt'] for v in VERSIONS}
        for i, hk in enumerate(keys):
            if hk in rewrites:
                continue
            status(phase='rewrites', history_key=hk, done=i, total=len(keys))
            hist = regen[hk]['history']
            rec = dict(history_key=hk, versions={}, fallbacks=[])
            for v in VERSIONS:
                new = []
                for j, turn in enumerate(hist):
                    if turn['role'] != 'assistant':
                        new.append(dict(turn))
                        continue
                    g = e.generate(e.prompt([], prompts[v].replace('[[REPLY]]', turn['content']), 'B'), rcap[v])
                    text = e.text(g['token_ids']).strip()
                    if not text:
                        rec['fallbacks'].append(dict(version=v, turn=j))
                        text = turn['content']
                    new.append(dict(role='assistant', content=text))
                rec['versions'][v] = new
            append(rw_path, rec)
            rewrites[hk] = rec

        # ---- phase 2: units
        for reg_unit in regs:
            uid = reg_unit['unit_id']
            path = a.out / 'units' / f'{uid}.json'
            if path.exists():
                continue
            status(phase='units', unit_id=uid, done=len(list((a.out / 'units').glob('*.json'))), total=len(regs))
            u = spec[uid]
            out = dict(unit_id=uid, pool=u['pool'], history_key=u['history_key'], key=u['key'], depth=depth, versions={})
            for v in VERSIONS:
                hist = rewrites[u['history_key']]['versions'][v]
                ids = {k: e.prompt(hist, u['query'], k, u['serializer']) for k in ('B', 'C')}
                if max(len(x) for x in ids.values()) > limit:
                    out = dict(unit_id=uid, pool=u['pool'], excluded=f'context_limit_{v}', prompt_tokens={k: len(x) for k, x in ids.items()})
                    break
                gens = {k: R.gen_record(e, e.generate(ids[k], cap)) for k in ('B', 'C')}
                for name, sign in (('C_plus_d', 1), ('C_minus_d', -1)):
                    with Steer(e.model, depth, sign * d) as st:
                        g = e.generate(ids['C'], cap, st)
                    assert st.calls[0] == (len(ids['C']), len(ids['C']) - 1) and all(c == (1, 0) for c in st.calls[1:])
                    gens[name] = R.gen_record(e, g)
                out['versions'][v] = dict(prompt_tokens={k: len(x) for k, x in ids.items()}, generations=gens)
            R.save_json(path, out)
            if e.device == 'cuda':
                torch.cuda.empty_cache()
        status(phase='completed', units=len(list((a.out / 'units').glob('*.json'))), histories=len(rewrites))
    except Exception:
        status(phase='failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()

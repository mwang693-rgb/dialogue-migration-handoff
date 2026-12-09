"""Registered authorship follow-up to the self-imitation test (GPU, Qwen2.5 block 16). See self_imitation_author/protocol.json.

Phase 1 (compact rewrites): every assistant reply of Qwen's history rewritten compactly by Qwen.
Phase 2 (units): for each open unit and each level generated here (Llama-written short/original/long,
Qwen's own original and compact): B, C, C + d and C - d. Both phases resume from their own files.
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
from engine import Engine

_spec = importlib.util.spec_from_file_location('replication_run', ROOT / 'replication' / 'run.py')
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)
FAMILY = 'qwen25'


def histories(hk, own, other, other_rw, compact):
    return dict(other_short=other_rw[hk]['versions']['short'], other_original=other[hk]['history'], other_long=other_rw[hk]['versions']['long'],
                own_original=own[hk]['history'], own_compact=compact[hk]['history'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True, help='registered Qwen replication run')
    p.add_argument('--other-run', type=Path, required=True, help='registered Llama replication run (open_histories.jsonl)')
    p.add_argument('--other-rewrites', type=Path, required=True, help='rewrites.jsonl of the self-imitation v1 Llama run')
    p.add_argument('--open-units', type=Path, required=True)
    p.add_argument('--registration', type=Path, required=True)
    p.add_argument('--protocol', type=Path, default=ROOT / 'self_imitation_author/protocol.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--smoke', type=int, default=0, help='plumbing check: first N units, every cap 8, no registration')
    a = p.parse_args()
    from steer import Steer
    import torch
    cfg = read(a.protocol)
    if a.smoke:
        reg = dict(status='smoke_test_not_registered')
    else:
        reg = read(a.registration)
        assert cfg['status'] == 'reviewed' and reg['status'] == 'registered_before_generation'
        assert sha(a.protocol) == reg['protocol_sha256'] and sha(a.open_units) == reg['open_units_sha256']
        inp = reg['inputs']
        assert sha(a.run / 'directions.pt') == inp['direction_sha256']
        assert sha(a.run / 'open_histories.jsonl') == inp['own_open_histories_sha256']
        assert sha(a.other_run / 'open_histories.jsonl') == inp['other_open_histories_sha256']
        assert sha(a.other_rewrites) == inp['other_rewrites_sha256']
        for f, h in reg['code_sha256'].items():
            assert sha(ROOT / f) == h, f'code changed after registration: {f}'
    if a.resume:
        assert a.out.is_dir() and read(a.out / 'registration.json') == reg
        append(a.out / 'restarts.jsonl', dict(utc=R.now()))
    else:
        assert not a.out.exists()
        (a.out / 'units').mkdir(parents=True)
        write(a.out / 'registration.json', reg)
        write(a.out / 'protocol.json', cfg)
    status = lambda **k: write(a.out / 'status.json', dict(utc=R.now(), family=FAMILY, **k))
    try:
        status(phase='loading')
        depth = cfg['model']['depth']
        d = torch.load(a.run / 'directions.pt', weights_only=True)['full_mean'][depth].float()
        e = Engine(a.model, FAMILY)
        cap = 8 if a.smoke else cfg['cap']
        limit = e.spec['max_context'] - cap
        write(a.out / 'environment.json', dict(family=FAMILY, depth=depth, cap=cap, d_norm=float(d.norm()), torch=torch.__version__,
                                               device=torch.cuda.get_device_name(0) if e.device == 'cuda' else 'cpu'))
        spec = {u['unit_id']: u for u in rows(a.open_units)}
        own = {r['history_key']: r for r in rows(a.run / 'open_histories.jsonl')}
        other = {r['history_key']: r for r in rows(a.other_run / 'open_histories.jsonl')}
        other_rw = {r['history_key']: r for r in rows(a.other_rewrites)}
        regs = [json.loads(f.read_text(encoding='utf-8')) for f in sorted((a.run / 'open_units').glob('*.json'))]
        regs = [u for u in regs if 'excluded' not in u]
        if a.smoke:
            regs = regs[:a.smoke]

        # ---- phase 1: compact rewrites of Qwen's own replies
        cp_path = a.out / 'compact.jsonl'
        compact = {r['history_key']: r for r in rows(cp_path)} if cp_path.exists() else {}
        keys = sorted({u['history_key'] for u in regs})
        for i, hk in enumerate(keys):
            if hk in compact:
                continue
            status(phase='compact', history_key=hk, done=i, total=len(keys))
            rec = dict(history_key=hk, history=[], fallbacks=[])
            for j, turn in enumerate(own[hk]['history']):
                if turn['role'] != 'assistant':
                    rec['history'].append(dict(turn))
                    continue
                g = e.generate(e.prompt([], cfg['compact_prompt'].replace('[[REPLY]]', turn['content']), 'B'), cap)
                text = e.text(g['token_ids']).strip()
                if not text:
                    rec['fallbacks'].append(j)
                    text = turn['content']
                rec['history'].append(dict(role='assistant', content=text))
            append(cp_path, rec)
            compact[hk] = rec

        # ---- phase 2: units
        for reg_unit in regs:
            uid = reg_unit['unit_id']
            path = a.out / 'units' / f'{uid}.json'
            if path.exists():
                continue
            status(phase='units', unit_id=uid, done=len(list((a.out / 'units').glob('*.json'))), total=len(regs))
            u = spec[uid]
            hs = histories(u['history_key'], own, other, other_rw, compact)
            out = dict(unit_id=uid, pool=u['pool'], history_key=u['history_key'], key=u['key'], depth=depth, levels={})
            for lv in cfg['levels_generated_here']:
                ids = {k: e.prompt(hs[lv], u['query'], k, u['serializer']) for k in ('B', 'C')}
                if max(len(x) for x in ids.values()) > limit:
                    out = dict(unit_id=uid, pool=u['pool'], excluded=f'context_limit_{lv}', prompt_tokens={k: len(x) for k, x in ids.items()})
                    break
                gens = {k: R.gen_record(e, e.generate(ids[k], cap)) for k in ('B', 'C')}
                for name, sign in (('C_plus_d', 1), ('C_minus_d', -1)):
                    with Steer(e.model, depth, sign * d) as st:
                        g = e.generate(ids['C'], cap, st)
                    assert st.calls[0] == (len(ids['C']), len(ids['C']) - 1) and all(c == (1, 0) for c in st.calls[1:])
                    gens[name] = R.gen_record(e, g)
                out['levels'][lv] = dict(prompt_tokens={k: len(x) for k, x in ids.items()}, generations=gens)
            R.save_json(path, out)
            if e.device == 'cuda':
                torch.cuda.empty_cache()
        status(phase='completed', units=len(list((a.out / 'units').glob('*.json'))), histories=len(compact))
    except Exception:
        status(phase='failed', traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()

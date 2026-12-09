"""CPU checks for the authorship follow-up to the self-imitation test (synthetic data only)."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def has(*mods):
    return all(importlib.util.find_spec(m) is not None for m in mods)


def load():
    spec = importlib.util.spec_from_file_location('si_author_summarize', ROOT / 'self_imitation_author' / 'summarize.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gen(n, text=''):
    return dict(n=n, termination='turn_end', text=text)


def hist(words):
    return [dict(role='user', content='q'), dict(role='assistant', content=' '.join(['w'] * words))]


@unittest.skipUnless(has('numpy'), 'numpy not installed')
class SelfImitationAuthorTests(unittest.TestCase):
    def test_decide(self):
        d = load().decide
        x = lambda lo: dict(point=lo + 0.1, ci=[lo, lo + 0.2])
        self.assertEqual(d({'A1_own_minus_other': x(0.1), 'A2_other_slope': x(-0.1)})['outcome'], 'own_only')
        self.assertEqual(d({'A1_own_minus_other': x(-0.1), 'A2_other_slope': x(0.1)})['outcome'], 'any_author')
        self.assertEqual(d({'A1_own_minus_other': x(0.1), 'A2_other_slope': x(0.1)})['outcome'], 'partial')
        self.assertEqual(d({'A1_own_minus_other': x(-0.1), 'A2_other_slope': x(-0.1)})['outcome'], 'inconclusive')

    def test_slope(self):
        S = load()
        import numpy as np
        self.assertAlmostEqual(S.slope([0, 1, 2], [1, 3, 5]), 2.0)
        xs = {lv: float(np.log(w)) for lv, w in zip(S.OWN + S.OTHER, (20, 160, 400, 20, 160, 400))}
        gens = {lv: dict(B=gen(int(100 * np.exp(0.2 * xs[lv]))), C=gen(100), C_plus_d=gen(150), C_minus_d=gen(100)) for lv in S.OWN}
        gens.update({lv: dict(B=gen(100), C=gen(100), C_plus_d=gen(150), C_minus_d=gen(100)) for lv in S.OTHER})
        r = S.per_unit(gens, xs)
        self.assertAlmostEqual(r['slope_own'], 0.2, places=2)
        self.assertAlmostEqual(r['slope_other'], 0.0, places=6)
        self.assertAlmostEqual(r['steer_slope_own'], 0.0, places=6)

    def test_end_to_end_on_synthetic_run(self):
        S = load()
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run, v1, reg, oth = tmp / 'run', tmp / 'v1', tmp / 'reg', tmp / 'oth'
            for f in (run / 'units', v1 / 'units', reg / 'open_units', oth):
                f.mkdir(parents=True)
            (run / 'status.json').write_text(json.dumps(dict(phase='completed')), encoding='utf-8')
            own_h, oth_h, own_rw, oth_rw, cp, spec = [], [], [], [], [], []
            for i in range(12):
                hk, uid = f'h{i}', f'u{i}'
                own_h.append(dict(history_key=hk, history=hist(160 + i)))
                oth_h.append(dict(history_key=hk, history=hist(220 + i)))
                own_rw.append(dict(history_key=hk, fallbacks=[], versions=dict(short=hist(20), long=hist(400))))
                oth_rw.append(dict(history_key=hk, fallbacks=[], versions=dict(short=hist(35), long=hist(420))))
                cp.append(dict(history_key=hk, history=hist(60), fallbacks=[]))
                spec.append(dict(unit_id=uid, user_turns=['q'], query='do it', history_key=hk))
                b = lambda w: gen(int(100 * (w / 100) ** (0.15 + 0.01 * (i % 3))))
                lv = lambda B: dict(generations=dict(B=B, C=gen(100), C_plus_d=gen(140), C_minus_d=gen(100)))
                (run / 'units' / f'{uid}.json').write_text(json.dumps(dict(unit_id=uid, history_key=hk, levels=dict(
                    other_short=lv(gen(100)), other_original=lv(gen(100)), other_long=lv(gen(100)),
                    own_original=lv(dict(b(160 + i), text='same')), own_compact=lv(b(60))))), encoding='utf-8')
                (v1 / 'units' / f'{uid}.json').write_text(json.dumps(dict(unit_id=uid, versions=dict(
                    short=lv(b(20)), long=lv(b(400))))), encoding='utf-8')
                (reg / 'open_units' / f'{uid}.json').write_text(json.dumps(dict(generations=dict(
                    B=gen(150, 'same'), C=gen(100), C_plus_mean=gen(150), C_minus_mean=gen(100)))), encoding='utf-8')
            dump = lambda p, rs: p.write_text(''.join(json.dumps(r) + '\n' for r in rs), encoding='utf-8')
            dump(reg / 'open_histories.jsonl', own_h)
            dump(oth / 'open_histories.jsonl', oth_h)
            dump(v1 / 'rewrites.jsonl', own_rw)
            dump(tmp / 'oth_rw.jsonl', oth_rw)
            dump(run / 'compact.jsonl', cp)
            dump(tmp / 'units.jsonl', spec)
            argv = sys.argv
            sys.argv = ['summarize.py', '--run', str(run), '--v1-run', str(v1), '--registered-run', str(reg), '--other-run', str(oth),
                        '--other-rewrites', str(tmp / 'oth_rw.jsonl'), '--open-units', str(tmp / 'units.jsonl')]
            try:
                S.main()
            finally:
                sys.argv = argv
            res = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
            self.assertTrue(res['manipulation_check']['valid'])
            self.assertEqual(res['decision']['outcome'], 'own_only')
            self.assertEqual(res['secondary']['reproducibility']['identical_text']['B'], 12)
            self.assertGreater(res['secondary']['slope_own']['point'], 0.1)


if __name__ == '__main__':
    unittest.main()

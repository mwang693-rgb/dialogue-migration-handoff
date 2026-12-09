"""CPU checks for the self-imitation vs conversation-mode test (synthetic data only)."""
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
    spec = importlib.util.spec_from_file_location('self_imitation_summarize', ROOT / 'self_imitation' / 'summarize.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gen(n):
    return dict(n=n, termination='turn_end')


@unittest.skipUnless(has('numpy'), 'numpy not installed')
class SelfImitationSummaryTests(unittest.TestCase):
    def test_decide(self):
        d = load().decide
        x = lambda lo: dict(point=lo + 0.1, ci=[lo, lo + 0.2])
        self.assertEqual(d({'T1_mode_format': x(0.1), 'T2_mode_steering': x(0.1), 'T3_imitation_format': x(0.1), 'T4_imitation_steering': x(0.1)})['outcome'], 'both')
        self.assertEqual(d({'T1_mode_format': x(-0.1), 'T2_mode_steering': x(0.1), 'T3_imitation_format': x(0.1), 'T4_imitation_steering': x(0.1)})['outcome'], 'imitation_only')
        self.assertEqual(d({'T1_mode_format': x(0.1), 'T2_mode_steering': x(0.1), 'T3_imitation_format': x(-0.3), 'T4_imitation_steering': x(0.1)})['outcome'], 'mode_only')
        self.assertEqual(d({'T1_mode_format': x(-0.1), 'T2_mode_steering': x(-0.1), 'T3_imitation_format': x(-0.1), 'T4_imitation_steering': x(-0.1)})['outcome'], 'neither')

    def test_per_unit_signs(self):
        # pure imitation: native follows history length, pasted does not; d amplifies following
        u = dict(versions=dict(short=dict(generations=dict(B=gen(50), C=gen(100), C_plus_d=gen(50), C_minus_d=gen(100))),
                               long=dict(generations=dict(B=gen(200), C=gen(100), C_plus_d=gen(200), C_minus_d=gen(100)))))
        v = load().per_unit(u)
        self.assertLess(v['T1_mode_format'], 0)
        self.assertLess(v['T2_mode_steering'], 0)
        self.assertGreater(v['T3_imitation_format'], 0)
        self.assertGreater(v['T4_imitation_steering'], 0)

    def test_end_to_end_on_synthetic_run(self):
        S = load()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            run, reg = tmp / 'run', tmp / 'reg'
            (run / 'units').mkdir(parents=True)
            (reg / 'open_units').mkdir(parents=True)
            (run / 'status.json').write_text(json.dumps(dict(phase='completed')), encoding='utf-8')
            (run / 'environment.json').write_text(json.dumps(dict(family='qwen25', depth=16)), encoding='utf-8')
            hist, rws = [], []
            for i in range(12):
                hk = f'h{i}'
                orig = 'word ' * 120 + str(i)
                hist.append(dict(history_key=hk, history=[dict(role='user', content='q'), dict(role='assistant', content=orig)]))
                rws.append(dict(history_key=hk, fallbacks=[], versions=dict(
                    short=[dict(role='user', content='q'), dict(role='assistant', content='short ' + str(i))],
                    long=[dict(role='user', content='q'), dict(role='assistant', content='long ' * 400 + str(i))])))
                k = 1 + (i % 3) * 0.1
                u = dict(unit_id=f'u{i}', pool='p', history_key=hk, versions=dict(
                    short=dict(generations=dict(B=gen(int(80 * k)), C=gen(100), C_plus_d=gen(int(90 * k)), C_minus_d=gen(100))),
                    long=dict(generations=dict(B=gen(int(300 * k)), C=gen(120), C_plus_d=gen(int(250 * k)), C_minus_d=gen(110)))))
                (run / 'units' / f'u{i}.json').write_text(json.dumps(u), encoding='utf-8')
                (reg / 'open_units' / f'u{i}.json').write_text(json.dumps(dict(generations=dict(
                    B=gen(150), C=gen(120), C_plus_mean=gen(150), C_minus_mean=gen(100)))), encoding='utf-8')
            (reg / 'open_histories.jsonl').write_text(''.join(json.dumps(h) + '\n' for h in hist), encoding='utf-8')
            (run / 'rewrites.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rws), encoding='utf-8')
            argv = sys.argv
            sys.argv = ['summarize.py', '--run', str(run), '--registered-run', str(reg)]
            try:
                S.main()
            finally:
                sys.argv = argv
            res = json.loads((run / 'summary.json').read_text(encoding='utf-8'))
            self.assertTrue(res['manipulation_check']['valid'])
            self.assertEqual(res['decision']['outcome'], 'imitation_only')
            self.assertEqual(res['secondary']['n_short_at_most_third'], 12)


if __name__ == '__main__':
    unittest.main()

"""CPU checks for the multi-model length control."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def has(*mods):
    return all(importlib.util.find_spec(m) is not None for m in mods)


def load(name):
    spec = importlib.util.spec_from_file_location(f'length_control_mm_{name}', ROOT / 'length_control_mm' / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LengthControlMMTests(unittest.TestCase):
    @unittest.skipUnless(has('torch'), 'torch not installed')
    def test_decomposition(self):
        import torch
        v = load('build').decompose(torch.tensor([3.0, 4.0], dtype=torch.float64), torch.tensor([2.0, 0.0], dtype=torch.float64))
        self.assertTrue(torch.allclose(v['d_par'] + v['d_perp'], v['d']))
        self.assertAlmostEqual(float(v['d_par'] @ v['d_perp']), 0.0)
        self.assertAlmostEqual(float(v['len'].norm()), 5.0)

    def test_protocol_matches_v1_decision_inputs(self):
        import json
        p = json.loads((ROOT / 'length_control_mm' / 'protocol.json').read_text(encoding='utf-8'))
        v1 = json.loads((ROOT / 'length_control' / 'protocol.json').read_text(encoding='utf-8'))
        self.assertEqual(p['analysis']['decision'], v1['analysis']['decision'])
        self.assertEqual(p['length_direction']['instructions'], v1['length_direction']['instructions'])
        self.assertEqual({m['depth'] for m in p['models'].values()}, {9, 24})


if __name__ == '__main__':
    unittest.main()

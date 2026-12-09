"""Write the registration for the multi-model length control (before any generation)."""
import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, sha, write

CODE = ['length_control_mm/build.py', 'length_control_mm/freeze.py', 'length_control_mm/run.py', 'length_control_mm/summarize.py',
        'length_control/summarize.py', 'transfer/summarize.py', 'replication/engine.py', 'replication/run.py', 'intervention/steer.py',
        'confirmation/common.py', 'exploratory/length_direction_multimodel.py']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, default=ROOT / 'length_control_mm/protocol.json')
    p.add_argument('--inputs', type=Path, required=True, help='folder with <family>/vectors.pt and manifest.json')
    p.add_argument('--open-units', type=Path, required=True)
    p.add_argument('--review-note', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists(), 'do not overwrite a registration'
    cfg = read(a.protocol)
    assert cfg['status'] == 'reviewed'
    inputs = {}
    for fam in cfg['models']:
        m = read(a.inputs / fam / 'manifest.json')
        assert m['vectors_sha256'] == sha(a.inputs / fam / 'vectors.pt')
        inputs[fam] = m
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write(a.out, dict(status='registered_before_generation', registered_utc=datetime.now(timezone.utc).isoformat(), review_note=a.review_note,
                      protocol_sha256=sha(a.protocol), open_units_sha256=sha(a.open_units), inputs=inputs,
                      code_sha256={f: sha(ROOT / f) for f in CODE}, outputs_seen=0))
    print('registered', a.out)


if __name__ == '__main__':
    main()

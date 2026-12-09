"""Write the registration for the self-imitation vs conversation-mode test (before any generation)."""
import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, sha, write

CODE = ['self_imitation/run.py', 'self_imitation/summarize.py', 'self_imitation/freeze.py', 'transfer/summarize.py', 'replication/engine.py',
        'replication/run.py', 'intervention/steer.py', 'confirmation/common.py', 'length_control_mm/build.py']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, default=ROOT / 'self_imitation/protocol.json')
    p.add_argument('--runs', nargs='+', required=True, help='family=registered_run_dir for each model')
    p.add_argument('--open-units', type=Path, required=True)
    p.add_argument('--review-note', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists(), 'do not overwrite a registration'
    cfg = read(a.protocol)
    assert cfg['status'] == 'reviewed'
    spec = importlib.util.spec_from_file_location('lcmm_build', ROOT / 'length_control_mm' / 'build.py')
    lcmm_build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lcmm_build)
    inputs = {}
    for pair in a.runs:
        fam, run = pair.split('=')
        run = Path(run)
        assert fam in cfg['models']
        src = run / 'shallow' / 'directions_shallow.pt' if fam == 'llama31' else run / 'directions.pt'
        inputs[fam] = dict(direction_source=src.relative_to(run).as_posix(), direction_source_sha256=sha(src),
                           open_histories_sha256=sha(run / 'open_histories.jsonl'), open_units_folder_sha256=lcmm_build.folder_hash(run / 'open_units'))
    assert set(inputs) == set(cfg['models'])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write(a.out, dict(status='registered_before_generation', registered_utc=datetime.now(timezone.utc).isoformat(), review_note=a.review_note,
                      protocol_sha256=sha(a.protocol), open_units_sha256=sha(a.open_units), inputs=inputs,
                      code_sha256={f: sha(ROOT / f) for f in CODE}, outputs_seen=0))
    print('registered', a.out)


if __name__ == '__main__':
    main()

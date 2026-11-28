"""Write the registration for the authorship follow-up to the self-imitation test (before any generation)."""
import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from confirmation.common import read, sha, write

CODE = ['self_imitation_author/run.py', 'self_imitation_author/summarize.py', 'self_imitation_author/freeze.py', 'transfer/summarize.py',
        'replication/engine.py', 'replication/run.py', 'intervention/steer.py', 'confirmation/common.py', 'length_control_mm/build.py']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', type=Path, default=ROOT / 'self_imitation_author/protocol.json')
    p.add_argument('--run', type=Path, required=True, help='registered Qwen replication run')
    p.add_argument('--other-run', type=Path, required=True, help='registered Llama replication run')
    p.add_argument('--other-rewrites', type=Path, required=True)
    p.add_argument('--v1-run', type=Path, required=True, help='completed self-imitation v1 Qwen run')
    p.add_argument('--open-units', type=Path, required=True)
    p.add_argument('--review-note', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert not a.out.exists(), 'do not overwrite a registration'
    cfg = read(a.protocol)
    assert cfg['status'] == 'reviewed'
    assert read(a.v1_run / 'status.json')['phase'] == 'completed'
    spec = importlib.util.spec_from_file_location('lcmm_build', ROOT / 'length_control_mm' / 'build.py')
    lcmm_build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lcmm_build)
    inputs = dict(direction_sha256=sha(a.run / 'directions.pt'), own_open_histories_sha256=sha(a.run / 'open_histories.jsonl'),
                  own_open_units_folder_sha256=lcmm_build.folder_hash(a.run / 'open_units'),
                  other_open_histories_sha256=sha(a.other_run / 'open_histories.jsonl'), other_rewrites_sha256=sha(a.other_rewrites),
                  v1_rewrites_sha256=sha(a.v1_run / 'rewrites.jsonl'), v1_units_folder_sha256=lcmm_build.folder_hash(a.v1_run / 'units'))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write(a.out, dict(status='registered_before_generation', registered_utc=datetime.now(timezone.utc).isoformat(), review_note=a.review_note,
                      protocol_sha256=sha(a.protocol), open_units_sha256=sha(a.open_units), inputs=inputs,
                      code_sha256={f: sha(ROOT / f) for f in CODE}, outputs_seen=0))
    print('registered', a.out)


if __name__ == '__main__':
    main()

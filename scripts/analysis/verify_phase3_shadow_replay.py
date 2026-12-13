"""Run the sealed first-bite audit in the same JSON representation used by the logger."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import verify_phase3_shadow_cut as audit
from verify_phase3_shadow_cut import base, check, native, optics, run

SPEC = run.ROOT/'config/task/phase3_shadow_replay_v1.json'


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def archive_form(wall):
    rows = []
    for row in wall['rows']:
        pair = row['inward']
        check(isinstance(pair, tuple) and len(pair) == 2, 'unexpected inward representation')
        rows.append(dict(row, inward=list(pair)))
    output = dict(wall, rows=rows)
    check(encoded(output) == encoded(wall), 'changed replay data')
    return output


def verify(root):
    spec = base.load(SPEC)
    optics.verify(root/'registration.json', spec['batch_sha256'])
    optics.verify(Path(audit.__file__), spec['verifier_sha256'])
    original = native.classify

    def classify(*args, **kwargs):
        wall, ablations = original(*args, **kwargs)
        return archive_form(wall), ablations

    with patch.object(native, 'classify', classify):
        doc = audit.verify(root)
    compared = 0
    for case in doc['cases']:
        if 'first' not in case:
            continue
        data = base.load(optics.verify(root/case['name']/'run.json', case['first']['run_sha256']))
        for key, observation in case['observations'].items():
            if 'wall' in observation:
                live = data['wall_observations'][key]
                replay = {k: observation[k] for k in ('frame_sha256', 'wall')}
                check(encoded(replay) == encoded(live), 'non-identical live/replayed JSON')
                compared += 1
    check(compared == doc['reviewed'], 'review count changed')
    doc['replay'] = dict(id=spec['id'], spec_sha256=base.sha256(SPEC), compared=compared,
                         source_sha256=base.sha256(Path(__file__)))
    return doc


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, result)
    print('shadow', result['shadow_verified'], 'original', result['original_verified'], '/', result['scheduled'])

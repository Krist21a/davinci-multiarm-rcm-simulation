"""Challenge the final reader with preceding native frames and synthetic missing evidence."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_closed_loop as run
from run_phase3_closed_loop import ROOT, base, check, control, optics, terminal

SPEC = ROOT/'config/task/phase3_target_controls_v1.json'
reader = control.crease
five = reader.wall.five


def challenge(frame, row, missing):
    image = SimpleNamespace(rgb=frame.rgb.copy(), depth=frame.depth.copy(), far=frame.far)
    roi, z = reader.split.screen.crop(image.rgb, image.depth)
    _, _, _, owner = reader.wall.reader.grid(roi, z, image.far)
    mask = owner == row
    check(mask.any(), 'missing material strip')
    if missing:
        z[mask] = np.nan
    else:
        roi[mask] = [8, 14, 16]
        z[mask] = np.nanmin(z[mask])-.003
    return image


def score(folder, ref):
    data = base.load(optics.verify(folder/'run.json', ref['run_sha256']))
    check(len(data['receipts']) == 5 and data['permit_sha256'] == ref['completion']['sha256'],
          'incomplete verified trajectory')
    trials = []
    for i, name in enumerate(data['receipts']):
        with terminal.camera.file_for(folder, name, data['captures'][name]) as f:
            image = SimpleNamespace(rgb=f['rgb'], depth=f['depth'], far=float(f['far']))
        tests = [(name, image, i == 4)]
        if i == 4:
            for j, missing in ((8, True), (8, False), (9, False), (10, False)):
                title = ('missing_' if missing else 'occluded_')+str(j+1)
                tests.append((title, challenge(image, j, missing), False))
        for key, sample, expected in tests:
            verdict, n = five.receipt(sample, 7, 0.)
            correct = (verdict, n) == (('TARGET', 9) if expected else five.gate.REFUSED)
            trials.append(dict(input=key, expected=expected, verdict=verdict, prefix=n, correct=correct))
    return dict(mode=ref['mode'], name=ref['name'], run_sha256=ref['run_sha256'], trials=trials)


def evaluate(root, path, summary, out):
    doc = base.load(summary)
    batch, _ = run.registration(path)
    check(doc['passed'] and doc['verified'] == len(doc['cases']) == 4 and doc['registration_sha256']
          == optics.digest(batch) == base.sha256(root/'registration.json'), 'incomplete batch')
    out.mkdir(parents=True, exist_ok=False)
    files = [SPEC, path.resolve(), Path(__file__), Path(reader.__file__), Path(five.__file__)]
    base.write(out/'registration.json', dict(plan=base.load(SPEC), summary_sha256=base.sha256(summary),
        sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    results = []
    with patch.object(five, 'evaluate', reader.wall.evaluate), \
            patch.object(reader.wall, 'transverse', reader.paths.spanning_path), \
            patch.object(reader.split.diagnosis, 'fit', reader.fit):
        for case in doc['cases']:
            record = score(root/case['mode']/case['name'], case)
            print(case['mode'], case['name'], sum(t['correct'] for t in record['trials']), flush=True)
            results.append(record)
    trials = [t for case in results for t in case['trials']]
    base.write(out/'summary.json', dict(id=base.load(SPEC)['id'], registration_sha256=base.sha256(
        out/'registration.json'), cases=results, positives=sum(t['expected'] for t in trials),
        negatives=sum(not t['expected'] for t in trials), passed=len(trials) == 36 and all(t['correct'] for t in trials)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--summary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    evaluate(args.root, args.protocol, args.summary, args.out)

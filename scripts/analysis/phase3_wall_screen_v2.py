"""Repeat the frozen offline assay, changing only how the reference depth is estimated."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase3_wall_diagnosis as diagnosis
from phase3_wall_diagnosis import EVIDENCE, ROOT, base, check, controls, optics, reader, review, run, screen

SPEC = ROOT/'config/task/phase3_wall_screen_v2.json'
PRIOR = ROOT/'validation/task/phase3_wall_diagnosis_v1'


def registration():
    plan = base.load(SPEC)
    ref = base.load(optics.verify(PRIOR/'summary.json', plan['diagnostic_summary_sha256']))
    reg = base.load(optics.verify(PRIOR/'registration.json', plan['diagnostic_registration_sha256']))
    check(reg == diagnosis.registration() and ref['registration_sha256'] == plan['diagnostic_registration_sha256'],
          'diagnosis changed')
    paths = [SPEC, Path(__file__), PRIOR/'summary.json', PRIOR/'registration.json']
    return dict(plan=plan, parent=screen.registration(),
                sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in paths})


def local(z, banks, owner, j):
    domain = owner == j
    even = np.indices(z.shape).sum(axis=0) % 2 == 0
    fits, models = zip(*(diagnosis.fit(z, side[j] & domain, even, domain) for side in banks))
    if any(m is None for m in models):
        return (None, None), fits
    return (np.maximum(*models), max(f['error_p95_mm'] for f in fits)), fits


def row_evidence(j, rgb, z, bank, cap, face, valid, banks, owner):
    estimate, fits = local(z, banks, owner, j)
    # The baseline has no strategy parameter. Scope the replacement to this one
    # synchronous offline call, after the original plane routine fitted each shore.
    with patch.object(reader, 'plane', return_value=estimate):
        row, witness = original_row(j, rgb, z, bank, cap, face, valid, banks, owner)
    row['inward'] = fits
    return row, witness


original_row = reader.row_evidence


def ablate(rgb, z, far):
    _, _, anchors, owner = reader.grid(rgb, z, far)
    wall = reader.color(rgb, reader.RIM)
    no_color = rgb.copy()
    no_color[wall] = reader.SKIN
    flat = z.copy()
    for j in range(3):
        active = wall & (owner == j)
        (plane, _), _ = local(z, anchors, owner, j)
        check(plane is not None and active.any(), 'missing ablation support')
        flat[active] = plane[active]
    invalid = z.copy()
    invalid[owner == 2] = np.nan
    return {name: reader.measure(c, d, far) for name, c, d in [
        ('remove_wall_ink', no_color, z), ('flatten_wall', rgb, flat), ('invalid_third', rgb, invalid)]}


def verify(root, out):
    reg = registration()
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', reg)
    prior = base.load(EVIDENCE/'summary.json')
    matrix = run.pose(base.load(screen.RAY_PLAN)['reference'], run.rig(),
                      base.load(run.PLAN)['camera_frame_world'])
    masks = list(controls.controls())
    results = []
    for case, ref in zip(base.load(review.PRIOR)['cases'], prior['cases'], strict=True):
        check(case['name'] == ref['name'], 'different preparation')
        with patch.object(reader, 'row_evidence', row_evidence), patch.object(screen, 'ablate', ablate):
            result, samples = screen.assess(root/case['name'], case, masks, matrix)
        old = base.load(EVIDENCE/(case['name']+'.json'))
        check(all((x['mask'], x['expected']) == (y['mask'], y['expected'])
                  for x, y in zip(samples, old, strict=True)) and result['inputs'] == ref['inputs']
              and result['fidelity'] == ref['fidelity'] and list(map(list, result['original'])) == ref['original'],
              'comparison drift')
        path = out/(case['name']+'.json')
        base.write(path, samples)
        result['samples_sha256'] = base.sha256(path)
        results.append(result)
        print(case['name'], result['gates'], result['accepted_masks'], result['counts'], flush=True)
    summary = dict(id=reg['plan']['id'], registration_sha256=base.sha256(out/'registration.json'),
                   supported=len(masks), excluded=128-len(masks), cases=results,
                   passed=all(x['passed'] for x in results), controller_authorized=False)
    base.write(out/'summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(args.root, args.out)

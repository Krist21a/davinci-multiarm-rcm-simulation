"""Evaluate identical pose settings in every available arm of a registered rehearsal."""
import argparse
from pathlib import Path
from unittest.mock import patch

import phase3_late_alignment as grid
from phase3_late_alignment import ROOT, align, base, blade, camera, check, first, optics, preview


def score(folder, ref, spec, fk, runtime):
    # The grid observes one immutable input repeatedly. Decode the exposure once.
    image = []
    observe = align.observe

    def cached(frame, model, prefix):
        if not image:
            image.append((frame, model, prefix, observe(frame, model, prefix)))
        current, tool, n, result = image[0]
        check(current is frame and tool is model and n == prefix, 'mixed planning exposures')
        return result

    with patch.object(align, 'observe', cached):
        return grid.score(folder, ref, spec['prefix'], spec, fk, runtime)


def screen(root, path, out):
    spec = base.load(path)
    prior = ROOT/spec['prior']
    previous = base.load(optics.verify(prior, spec['prior_sha256']))
    batch = base.load(optics.verify(root/'registration.json', previous['registration_sha256']))
    modes = batch['series']['modes']
    schedule = [(mode, name) for mode in modes for name in batch['cases']]
    check(2*batch['series']['closures']+1 == spec['prefix'] and spec['prefix'] in (5, 7)
          and spec['tolerance_mm'] == .0125 and len(batch['cases']) == 2
          and [(c['mode'], c['name']) for c in previous['cases']] == schedule
          and all(c['confirmed'] and c['reason'] == spec['stop'] for c in previous['cases'])
          and (len(modes) == 1 or all(r['matched'] for r in previous['pairs'])), 'missing rehearsals')
    files = (path.resolve(), prior, Path(__file__), Path(grid.__file__), Path(align.__file__),
             Path(blade.__file__), Path(first.sweep.__file__), first.sweep.TISSUE)
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', dict(plan=spec, sources={
        p.relative_to(ROOT).as_posix(): base.sha256(p) for p in files}))
    fk, runtime = camera.model(), first.sweep.LuaRuntime()
    rows = []
    with preview.trial.calibration(batch['center_m']):
        for case in previous['cases']:
            group = root/case['mode'] if len(modes) > 1 else root
            result = score(group/case['name'], case, spec, fk, runtime)
            result['mode'] = case['mode']
            print(case['name'], case['mode'], sum(c['exact'] for c in result['candidates']), flush=True)
            rows.append(result)
    common = []
    for commands in zip(*(s['candidates'] for s in rows), strict=True):
        choice = [commands[0]['angle_deg'], commands[0]['fraction']]
        check(all([c['angle_deg'], c['fraction']] == choice for c in commands), 'grid mismatch')
        if all(c['exact'] for c in commands):
            common.append(choice)
    doc = dict(id=spec['id'], registration_sha256=base.sha256(out/'registration.json'),
               cases=rows[:2], feedback=rows[2:], passing=common, selected=common[0] if common else None)
    base.write(out/'summary.json', doc)
    print('passing', common, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    screen(args.root, args.protocol, args.out)

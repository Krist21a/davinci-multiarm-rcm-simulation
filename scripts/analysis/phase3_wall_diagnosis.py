"""Explain two independent failure modes of the wall screen, without producing a decision."""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage

import phase3_wall_screen as screen
from phase3_wall_screen import ROOT, base, check, controls, optics, reader, review, run

SPEC = ROOT/'config/task/phase3_wall_diagnosis_v1.json'
EVIDENCE = ROOT/'validation/task/phase3_wall_screen_v1'


def registration():
    plan = base.load(SPEC)
    summary = base.load(optics.verify(EVIDENCE/'summary.json', plan['screen_sha256']))
    reg = base.load(optics.verify(EVIDENCE/'registration.json', summary['registration_sha256']))
    check(reg == screen.registration() and not summary['passed'], 'changed screen')
    for case in summary['cases']:
        optics.verify(EVIDENCE/(case['name']+'.json'), case['samples_sha256'])
    paths = [SPEC, Path(__file__), EVIDENCE/'summary.json', EVIDENCE/'registration.json']
    return dict(plan=plan, sources={p.relative_to(ROOT).as_posix(): base.sha256(p) for p in paths})


def residuals(delta):
    if not len(delta):
        return dict(pixels=0, signed_p05_mm=None, signed_median_mm=None, signed_p95_mm=None, abs_p95_mm=None)
    lo, mid, hi = np.percentile(delta, [5, 50, 95])
    return dict(pixels=len(delta), signed_p05_mm=float(lo), signed_median_mm=float(mid),
                signed_p95_mm=float(hi), abs_p95_mm=float(np.percentile(abs(delta), 95)))


def wall_depth(observed, projected, far):
    rgb, z = observed
    synth, depth = projected
    _, valid, _, owner = reader.grid(rgb, z, far)
    a = reader.color(rgb, reader.RIM) & valid
    b = reader.color(synth, reader.RIM)
    both = (owner >= 0) & (owner < 5) & a & b
    interior = ndimage.binary_erosion(both, structure=np.ones((3, 3), bool))
    delta = 1000*(z-depth)
    y, x = np.nonzero(both)
    pad = np.pad(np.where(b, depth, np.inf), 1, constant_values=np.inf)
    lower = np.minimum.reduce([np.abs(z[both]-pad[y+dy, x+dx])*1000
                               for dy in range(3) for dx in range(3)])
    return dict(all_matched=residuals(delta[both]), interior=residuals(delta[interior]),
                boundary=residuals(delta[both & ~interior]),
                nearest_3x3_p95_mm=float(np.percentile(lower, 95)) if len(lower) else None)


def fit(z, mask, even, domain):
    train, test = mask & even, mask & ~even
    record = dict(train=int(train.sum()), test=int(test.sum()), error_p95_mm=None, passed=False)
    if min(record['train'], record['test']) < 16:
        return record, None
    model, _ = reader.plane(z, train, domain | test)
    if model is None:
        return record, None
    error = float(np.percentile(abs(z[test]-model[test])*1000, 95))
    record.update(error_p95_mm=error, passed=error <= .10)
    return record, model if record['passed'] else None


def rows(rgb, z, far):
    bank, valid, banks, owner = reader.grid(rgb, z, far)
    cap, face = reader.strips.decode(rgb)
    even = np.indices(z.shape).sum(axis=0) % 2 == 0
    rim = reader.color(rgb, reader.RIM)
    blank = (bank < 0) & (cap < 0) & (face < 0)
    info = []
    for j in range(5):
        domain = owner == j
        support = banks[0][j] | banks[1][j]
        common, _ = fit(z, support, even, domain)
        fits, models = zip(*(fit(z, side[j] & domain, even, domain) for side in banks))
        row = dict(row=j, common=common, inward=list(fits), cue=None)
        info.append(row)
        if any(m is None for m in models):
            continue
        relief = 1000*(z-np.maximum(*models))
        near = domain & valid & (z >= z[support].min()-.001) & (z <= z[support].max()+.001)
        shores = [near & ((bank == j+13*s) | np.isin(cap, (2*j+s, 2*j+2+s))) for s in (0, 1)]
        wall = domain & valid & blank & rim
        deep = domain & valid & blank & (z > z[support].max()+.002)
        strong = (wall & (relief >= .10) & (relief <= .80)) | (deep & (relief > .10))
        core = ndimage.binary_erosion(strong, structure=reader.strips.FOOTPRINT)
        witness = reader.spanning(wall | deep, core, *shores)
        row['cue'] = dict(wall=int(wall.sum()), deep=int(deep.sum()), core=int(core.sum()),
                          bilateral=int(witness.sum()), relief=residuals(relief[wall]))
    return info


def verify(root, out):
    reg = registration()
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', reg)
    prior = base.load(EVIDENCE/'summary.json')['cases']
    matrix = run.pose(base.load(screen.RAY_PLAN)['reference'], run.rig(),
                      base.load(run.PLAN)['camera_frame_world'])
    faces = next(f for mask, f, _ in controls.controls() if mask == 63)
    results = []
    for case, ref in zip(base.load(review.PRIOR)['cases'], prior, strict=True):
        check(case['name'] == ref['name'], 'wrong reference')
        folder = root/case['name']
        data = base.load(optics.verify(folder/'run.json', case['run_sha256']))
        record = dict(name=case['name'])
        for key, name, prefix in [('before', '002_review', None), ('after', '006_review', 0)]:
            frame, _, receipt = screen.read_frame(folder, data, name, prefix)
            check(ref['inputs'][name] == data['captures'][name]['sha256'] and
                  list(receipt) == ref['original'][int(prefix is not None)], 'frame or receipt mismatch')
            record[key] = rows(*screen.crop(frame.rgb, frame.depth), frame.far)
        vertices = controls.rays.geometry(folder, case, matrix)
        engine = controls.Projector(vertices, matrix, frame.far)
        depths = wall_depth((frame.rgb[engine.region], frame.depth[engine.region]),
                            engine.render(faces), frame.far)
        check(abs(depths['all_matched']['abs_p95_mm']-ref['fidelity']['wall']['depth_p95_mm']) < 1e-9,
              'wall error population drift')
        record['wall_depth'] = depths
        results.append(record)
    result = dict(id=reg['plan']['id'], registration_sha256=base.sha256(out/'registration.json'),
                  cases=results, controller_authorized=False)
    base.write(out/'summary.json', result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    for row in verify(args.root, args.out)['cases']:
        print(row['name'], row['wall_depth'])

"""Registered offline comparison of a recess cue against measured and projected controls."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import phase3_wall_controls as controls
import phase3_wall_reader as reader
from phase3_review_rays import ROOT, PRIOR, SPEC as RAY_PLAN, base, camera, check, optics, review, run
import seam_damage_v2
import seam_topology

SPEC = ROOT/'config/task/phase3_wall_screen_v1.json'
RAY_RESULT = ROOT/'validation/task/phase3_review_rays_v1/summary.json'


def registration():
    plan = base.load(SPEC)
    for path, key in [(review.PRIOR, 'first_cut'), (PRIOR, 'diagnosis'), (RAY_RESULT, 'ray_screen')]:
        optics.verify(path, plan[key+'_sha256'])
    code = (controls, reader, controls.rays, review, reader.strips, seam_damage_v2, seam_topology)
    paths = [SPEC, RAY_PLAN, PRIOR, review.PRIOR, RAY_RESULT, Path(__file__), run.RIG, run.PLAN]
    paths.extend(Path(m.__file__) for m in code)
    paths.extend(ROOT/'scripts/vision'/(name+'.py') for name in (
        'm5_v3_corridor_v1', 'm5_v3_corridor_v2', 'm5_v3_corridor_v3', 'cell_certificate_v1',
        'm5_guided_bank_corridor_v1', 'ruler_readout'))
    paths.extend(ROOT/'src/tissue'/(name+'.lua') for name in (
        'cell_certificate_print', 'bilateral_contact_v1', 'bilateral_cut_rim_v1',
        'bilateral_marked_face_v3', 'bilateral_marked_rim_v2', 'surface_seam'))
    return dict(plan=plan, sources={p.resolve().relative_to(ROOT).as_posix(): base.sha256(p) for p in paths})


def crop(rgb, depth):
    y, x = np.nonzero(reader.strips.inks(rgb) >= 0)
    check(len(y) > 0, 'missing printed bank')
    roi = np.s_[y.min():y.max()+1, x.min():x.max()+1]
    return rgb[roi], depth[roi]


def compare(observed, projected, far):
    rgb, z = observed
    synth, depths = projected
    _, _, _, owner = reader.grid(rgb, z, far)
    mask = (owner >= 0) & (owner < 5)
    scores = {}
    for name, code in [('wall', lambda a: reader.color(a, reader.RIM)),
                       ('face', lambda a: reader.strips.decode(a)[1] >= 0)]:
        one, two = mask & code(rgb), mask & code(synth)
        both = one & two
        iou = float(both.sum()/max(1, int((one | two).sum())))
        error = float(1000*np.percentile(abs(z[both]-depths[both]), 95)) if both.any() else None
        scores[name] = dict(observed=int(one.sum()), projected=int(two.sum()), iou=iou,
                            depth_p95_mm=error, passed=bool(iou >= .95 and error is not None and error <= .05))
    return scores


def ablate(rgb, z, far):
    """Run each negative separately on an in-memory copy. Leave the real input untouched."""
    _, _, anchors, owner = reader.grid(rgb, z, far)
    wall = reader.color(rgb, reader.RIM)
    no_color = rgb.copy()
    no_color[wall] = reader.SKIN
    flat = z.copy()
    for j in range(3):
        active = wall & (owner == j)
        plane, _ = reader.plane(z, anchors[0][j] | anchors[1][j], active)
        if plane is not None:
            flat[active] = plane[active]
    invalid = z.copy()
    invalid[owner == 2] = np.nan
    return {name: reader.measure(c, d, far) for name, c, d in [
        ('remove_wall_ink', no_color, z), ('flatten_wall', rgb, flat), ('invalid_third', rgb, invalid)]}


def read_frame(folder, data, name, prior):
    meta = data['captures'][name]
    with camera.file_for(folder, name, meta) as z:
        frame = SimpleNamespace(rgb=z['rgb'], depth=z['depth'], far=float(z['far']))
    check(not meta['alternate'] and meta['closed'] and meta['closures'] == int(prior is not None),
          'unexpected review history')
    with camera.file_for(folder, name, data['review_sidecars'][name], True) as side:
        check(side['frame_sha256'].item() == meta['sha256'] and side['closed'].item()
              and side['closures'].item() == meta['closures'], 'unbound exposure')
        table = side['edges'].copy()
    return frame, table, camera.receipt(frame, prior, 0.)


def assess(folder, case, masks, matrix):
    data = base.load(optics.verify(folder/'run.json', case['run_sha256']))
    before, initial, original_before = read_frame(folder, data, '002_review', None)
    after, final, original_after = read_frame(folder, data, '006_review', 0)
    check(original_before == ('UNCUT', 0) and original_after == ('UNKNOWN', None), 'old reader drift')
    check(seam_damage_v2.DamageBaseline(initial).score(final)['prefix_rows'] == 3
          and np.array_equal(final.ravel(), np.asarray(base.load(folder/'final.json')).ravel()),
          'review topology mismatch')
    vertices = controls.rays.geometry(folder, case, matrix)
    engine = controls.Projector(vertices, matrix, after.far)
    pre = reader.measure(*crop(before.rgb, before.depth), before.far)
    cropped = crop(after.rgb, after.depth)
    post = reader.measure(*cropped, after.far)
    negatives = ablate(*cropped, after.far)
    samples, counts = [], Counter()
    for mask, faces, expected in masks:
        synth = engine.render(faces)
        if mask == 63:
            fidelity = compare((after.rgb[engine.region], after.depth[engine.region]), synth, after.far)
        result = reader.measure(*crop(*synth), after.far)
        for truth, seen in zip(expected, result['states'], strict=True):
            counts[truth+'_'+seen] += 1
        samples.append(dict(mask=mask, expected=expected, states=result['states'],
                            continuous=result['continuous'], candidate=result['candidate'],
                            rows_correct=expected == result['states'],
                            reasons=[r['reason'] for r in result['rows']]))
    accepted = [s['mask'] for s in samples if s['candidate']]
    gates = dict(fidelity=all(x['passed'] for x in fidelity.values()),
                 observed=pre['states'] == ['INTACT']*5 and not pre['candidate'] and post['candidate'],
                 all_rows=all(s['rows_correct'] for s in samples), sole_exact=accepted == [63],
                 ablations=not any(m['candidate'] for m in negatives.values()))
    return dict(name=case['name'], original=[original_before, original_after],
                inputs={n: data['captures'][n]['sha256'] for n in ('002_review', '006_review')},
                fidelity=fidelity, before=pre, after=post, ablations=negatives,
                counts=dict(sorted(counts.items())), accepted_masks=accepted, gates=gates,
                passed=all(gates.values())), samples


def verify(root, out):
    reg = registration()
    out.mkdir(parents=True, exist_ok=False)
    base.write(out/'registration.json', reg)
    cases = base.load(review.PRIOR)['cases']
    check([r['name'] for r in cases] == reg['plan']['cases'], 'missing preparation')
    matrix = run.pose(base.load(RAY_PLAN)['reference'], run.rig(),
                      base.load(run.PLAN)['camera_frame_world'])
    masks = list(controls.controls())
    check({0, 15, 31, 63, 127} <= {r[0] for r in masks}, 'missing control')
    results = []
    for case in cases:
        result, samples = assess(root/case['name'], case, masks, matrix)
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

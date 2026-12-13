"""Rebuild image decisions, motion and contact evidence for the calibrated no-closure preview."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'task'))
import run_phase3_marker_preview as trial
from run_phase3_marker_preview import base, check, first, live, optics
from verify_phase3_ecm_screen import assess, audit, camera
from m5_v3_controller_v7 import aligned

STEPS = ['001_work', '002_review', '003_work', '004_work', '005_work']


def original_margin(w, model):
    rotation = np.column_stack((w['hinge'], np.cross(w['jaw'], w['hinge']), w['jaw']))
    bound = max(first.visual.v7.sweep_projection(rotation@p, first.visual.v7.unit(rotation@h),
                                                np.zeros(3), w['axis']) for p, h in model.blade_local())
    return float(w['estimate']@w['axis'])-bound-.0003-camera.LIMIT*.001


def rebuild(folder, data, fk, work):
    # Re-estimate the complete approach, including the pre-open planning
    # exposure. Do not consult scoring geometry for these decisions.
    limits = np.asarray(data['tool_limits'])
    check(limits.shape == (2, 6) and np.all(limits[0] < limits[1]), 'invalid limits')
    for i, (name, offset) in enumerate([('001_work', .005), ('003_work', .001)]):
        with camera.file_for(folder, name, data['captures'][name]) as z:
            g, _ = first.visual.observe(z['rgb'], z['depth'], float(z['focal']), float(z['far']), 0., 0)
            R, t = z['cam_R'], z['cam_t']
            direction, opening = first.visual.v7.unit(R@g.direction), first.visual.v7.unit(R@g.opening)
            point = R@g.front+t-offset*direction
            solution = first.visual.v7.ik.solve(fk.pose, z['q'], limits, point, direction, opening,
                                                axis_col=2, yaw_col=0)
        command = data['moves'][i]
        check(command['closed'] and command['accepted'] and solution['converged']
              and np.allclose(solution['q'], command['q'], atol=1e-9, rtol=0)
              and np.allclose(command['q'], work[STEPS[i+2]]['q'], atol=1e-6, rtol=0),
              'different approach command or readback')
    closed, opened = work['004_work'], work['005_work']
    views = {}
    for name, stage, w in [('004_work', 'closed', closed), ('005_work', 'open', opened)]:
        meta = data['captures'][name]
        check(meta['closed'] == (stage == 'closed') and meta['moves'] == (2 if stage == 'closed' else 3)
              and meta['closures'] == 0 and meta['work_prefix'] == 0, 'unbound exposure')
        with camera.file_for(folder, name, meta) as z:
            obs = views[stage] = assess(z, fk, stage)
            if stage == 'closed':
                target, rec = live.midpoint.centered(z, fk, limits)
                check(rec == data['midpoint'] and rec['bisector']['admissible']
                      and np.allclose(data['moves'][2]['q'], target, atol=1e-9, rtol=0)
                      and not data['moves'][2]['closed'] and data['moves'][2]['accepted']
                      and np.allclose(opened['q'], target, atol=1e-6, rtol=0), 'different midpoint')
            if not w['valid']:
                continue
            g, _ = first.visual.observe(z['rgb'], z['depth'], float(z['focal']), float(z['far']), 0., 0)
            world = first.visual.v7.perception.WorkChart(0, z['cam_R']@g.front+z['cam_t'], w['axis'],
                         first.visual.v7.unit(z['cam_R']@g.opening), w['aim'], w['limit'])
            pose = first.visual.v7.Work(world, w['tip'], w['jaw'], w['hinge'], meta['tick'], 0)
            obs['alignment'] = bool(aligned(pose, .0004, True) if stage == 'closed' else aligned(pose, .0015))
            if stage == 'open' and 'fresh' in data:
                check(live.fresh_check(z, w, fk) == data['fresh'], 'different open guard')
    for entry in data['clearances']:
        check(entry['tick'] in (4, 5) and entry['closed'] == (entry['tick'] == 4), 'sweep binding')
        w = closed if entry['closed'] else opened
        room = original_margin(w, fk)
        check(camera.close(entry['room_m'], room)
              and camera.close(entry['allowed_m'], min(room, .00315) if entry['closed'] else room),
              'changed original margin')
    allowed = min(.003, float((closed['aim']-closed['tip'])@closed['axis'])/(closed['jaw']@closed['axis']),
                  original_margin(closed, fk)-.00015)
    check(rec['advance_mm'] <= 1000*allowed+1e-10, 'excessive displacement')
    return views


def score(folder, batch, fk):
    pin = optics.digest(batch)
    r = base.load(folder/'result.json')
    protocol = base.load(folder/'protocol.json')
    data = base.load(optics.verify(folder/'run.json', r['run_sha256']))
    check(data['slot'] == folder.name == r['scenario'] and r['mode'] == batch['mode'] == 'fixed'
          and r['batch_sha256'] == data['registration_sha256'] == protocol['batch_sha256'] == pin
          and r['stage_id'] == batch['stage'] and data['input'] == batch['optical']['plan']['cases']['center_3']
          and data['mode'] == 'control' and data['case'] == 'nominal' and not r['events'] and not data['event']
          and all(protocol[k] == r[k] for k in ('grip', 'placement', 'recovery', 'hashes', 'protocol'))
          and r['dedicated']['exited'] and r['dedicated']['ports_free'], 'wrong run binding or live processes')
    work, reviews = camera.replay(folder, data, fk)
    prefix = list(data['captures'])[:5]
    views = {}
    if prefix == STEPS and len(data['moves']) >= 3:
        views = rebuild(folder, data, fk, work)
    optical = (prefix == STEPS and all(w['valid'] for w in work.values()) and 'fresh' in data
               and [r['tick'] for r in data['clearances']] == [4, 5] and data['clearances'][1]['room_m'] >= 0
               and all(views.get(key, {}).get('passed') and views[key].get('alignment') for key in ('closed', 'open'))
               and reviews['002_review']['verdict'] == 'UNCUT' and not reviews['002_review']['alternate'])
    # Join sidecars only after completing the optical and motion replay.
    camera.evaluate_work(folder, data, work, fk)
    initial = base.load(optics.verify(folder/'uncut.json', data['uncut_sha256']))
    baseline = base.DamageBaseline(initial)
    edges = base.load(optics.verify(folder/'final.json', r['final_sha256']))
    final = {k: v for k, v in baseline.score(edges).items() if k not in ('faces', 'separated')}
    history = audit.supports(folder, r, data, batch, final)
    review, progress = audit.review(folder, data, reviews, baseline, edges)
    preview = batch['stage'] == batch['preview']['id']
    closures = data['closures']
    if not closures:
        check(initial == edges and not r['tissue']['cut_events'], 'damage without closure')
    check(closures <= int(not preview) and not history['triggers'] and not review['withdrawal'],
          'out-of-budget motion')
    extra = audit.off_centre(edges)
    if not extra:
        first.cut.inspect_edges(baseline, edges, r['tissue'], closures, 9)
    check(len(r['rcm']) == 4 and not r['tissue']['torn']
          and all(s['failures'] == s['collision_blocks'] == 0 and s['max_drift_m'] <= .0005
                  for s in r['rcm']) and all(m['accepted'] for m in data['moves']), 'mechanical fault')
    check(audit.isolated(data, len(work), int('hold_1' in r['checkpoints'])), 'unregistered truth read')
    stopped = bool(data['state'] == 'FAILED' and r['outcome'] == 'rejected' and
                   r.get('error') == data['reason'] == trial.STOP and not closures and not data['closed']
                   and len(data['moves']) == 3 and progress == [0] and list(data['captures']) == STEPS)
    return dict(name=folder.name, run_sha256=r['run_sha256'], result_sha256=base.sha256(folder/'result.json'),
                controller_sha256=r['controller_sha256'], reason=r.get('error'), progress=progress, views=views,
                frames={key: data['captures'][key]['sha256'] for key in prefix},
                moves_sha256=optics.digest(data['moves'][:3]), optical=bool(optical),
                primary_agreement=review['agreement'], support=history, closures=closures, final=final,
                off_centre=extra, stopped=stopped, preview_qualified=bool(preview and stopped and optical
                                                                       and review['agreement']))


def verify(root):
    batch = trial.registration()
    check(optics.digest(batch) == base.sha256(root/'registration.json') and
          base.load(root/'outcomes.json') == dict.fromkeys(batch['cases'], 'rejected'), 'unexpected preview')
    fk = camera.model()
    with trial.calibration(batch['center_m']):
        rows = [score(root/name, batch, fk) for name in batch['cases']]
    return dict(id=batch['stage'], registration_sha256=optics.digest(batch), verifier_sha256=base.sha256(Path(__file__)),
                center_m=batch['center_m'], cases=rows, qualified=sum(r['preview_qualified'] for r in rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.write(args.out, result)
    print('qualified previews', result['qualified'])

"""Rebuild the first advance and primary optical receipt before checking actual damage."""
import argparse
from pathlib import Path

import numpy as np

import verify_phase3_bilateral_vision as audit
from verify_phase3_bilateral_vision import base, camera, check, cut, optics, write
import run_phase3_first_closure as live

PRIOR = optics.ROOT/'validation/task/phase3_bilateral_vision_v3/summary.json'


def visibility(frame, fk):
    """Offline-only occlusion diagnostic. Test the whole calibrated sphere silhouette."""
    focal, far = float(frame['focal']), float(frame['far'])
    image, depth = frame['rgb'], frame['depth']
    chart, _ = camera.parent.observe(image, depth, focal, far, 0., 0)
    reader = camera.parent.reader_for(fk, focal, far)
    marker = camera.parent.read(reader, image, depth)
    pose = fk.pose(frame['q'])
    world = pose[:, 3]+pose[:, :3]@fk.tip_R.T@(np.asarray(reader.marker_offsets[1])-fk.tip_Y)
    center = frame['cam_R'].T@(world-frame['cam_t'])
    h, w = depth.shape
    uv = np.array([w, h])*.5-.5-center[:2]*focal/center[2]
    y, x = np.ogrid[:h, :w]
    a, b = (w*.5-.5-x)/focal, (h*.5-.5-y)/focal
    dot = a*center[0]+b*center[1]+center[2]
    length = a*a+b*b+1
    disc = dot*dot-length*(center@center-reader.marker_radius**2)
    mask = (disc >= 0) & (dot > 0)
    surface = (dot[mask]-np.sqrt(disc[mask]))/length[mask]
    observed = depth[mask]
    front = (observed > 0) & (observed < far) & (observed < surface)
    return dict(chart=chart is not None, marker=marker['valid'], reason=marker.get('reason'),
                predicted_uv=uv.tolist(), projected_pixels=int(mask.sum()), nearer_pixels=int(front.sum()),
                median_gap_mm=float(1000*np.median(surface-observed)) if mask.any() else None)


def score(folder, batch, pin, fk):
    r = base.load(folder/'result.json')
    d = base.load(optics.verify(folder/'run.json', r['run_sha256']))
    protocol = base.load(folder/'protocol.json')
    check(r['batch_sha256'] == protocol['batch_sha256'] == d['registration_sha256'] == pin
          and d['slot'] == r['scenario'] == folder.name and d['case'] == 'nominal'
          and r['stage_id'] == 'first_closure' and r['mode'] == 'fixed' and d['mode'] == 'control'
          and d['input'] == batch['optical']['plan']['cases']['center_3']
          and r['control'] == base.load(audit.pilot.live.tension.SPEC)
          and all(protocol[k] == r[k] for k in ('grip', 'placement', 'recovery', 'hashes', 'protocol'))
          and r['dedicated']['exited'] and r['dedicated']['ports_free'] and not d['event'] and not r['events'],
          'unregistered pilot')
    prior = next(x for x in base.load(PRIOR)['cases'] if x['name'] == folder.name and x['mode'] == 'fixed')
    check(r['controller_sha256'] == prior['controller_sha256'] and d['closures'] in (0, 1),
          'different controller or closure budget')
    work, reviews = camera.replay(folder, d, fk)
    check(list(work) == ['001_work', '003_work', '004_work', '005_work']
          and all(work[k]['valid'] for k in ('001_work', '003_work', '004_work'))
          and d['captures']['001_work']['sha256'] == prior['first_work_sha256']
          and reviews['002_review']['verdict'] == 'UNCUT', 'invalid first work sequence')
    ref = next(x for x in base.load(live.PROOF/'summary.json')['cases']
               if x['name'] == folder.name and x['mode'] == 'fixed')
    meta = d['captures']['004_work']
    check(meta['sha256'] == ref['image_sha256'] and meta['closed'] and meta['moves'] == 2, 'changed initial pose')
    with camera.file_for(folder, '004_work', meta) as frame:
        before = visibility(frame, fk)
        q, info = live.midpoint.centered(frame, fk, np.asarray(d['tool_limits']))
    check(info == d['midpoint'] and info['bisector']['admissible']
          and info['advance_mm'] == ref['advance_mm'] and info['shift_mm'] == ref['shift_mm']
          and len(d['moves']) >= 3 and not d['moves'][2]['closed']
          and np.allclose(q, d['moves'][2]['q'], rtol=0, atol=1e-9)
          and np.allclose(q, work['005_work']['q'], rtol=0, atol=1e-6), 'different midpoint command')
    open_work = work['005_work']
    check(not d['captures']['005_work']['closed'] and d['captures']['005_work']['moves'] == 3
          and d['captures']['005_work']['closures'] == 0 and len(d['clearances']) == 1+int(open_work['valid']),
          'missing fresh open measurement')
    with camera.file_for(folder, '005_work', d['captures']['005_work']) as frame:
        after = visibility(frame, fk)
        fresh = live.fresh_check(frame, open_work, fk) if open_work['valid'] else None
    check(fresh == d.get('fresh'), 'different open recheck')
    if fresh is None:
        check(d['state'] == 'FAILED' and not d['closed'] and not d['closures'] and len(d['moves']) == 3
              and not r['passed'] and d['reason'] == r['error'] == 'missing chart or optical marker at tick 5'
              and not r['tissue']['cut_events'], 'unobserved advance or closure')
    for frame, entry in zip(('004_work', '005_work'), d['clearances']):
        w = work[frame]
        rot = np.column_stack((w['hinge'], np.cross(w['jaw'], w['hinge']), w['jaw']))
        bound = max(camera.parent.v7.sweep_projection(rot@p, camera.parent.v7.unit(rot@h), np.zeros(3),
                                                     w['axis']) for p, h in fk.blade_local())
        room = float(w['estimate']@w['axis'])-bound-.0003-camera.LIMIT*.001
        check(entry['tick'] == d['captures'][frame]['tick'] and camera.close(room, entry['room_m'])
              and camera.close(entry['allowed_m'], min(room, .00315) if entry['closed'] else room),
              'sweep changed')
    check(info['advance_mm'] <= (d['clearances'][0]['allowed_m']-.00015)*1000, 'advance limit')
    fresh_ok = (fresh is not None and fresh['room_mm'] >= 0 and fresh['blade_deg'] <= 5.
                and d['clearances'][1]['room_m'] >= 0)
    check(not d['closures'] or fresh_ok, 'closure after veto')

    camera.evaluate_work(folder, d, work, fk)
    baseline = base.DamageBaseline(base.load(optics.verify(folder/'uncut.json', d['uncut_sha256'])))
    edges = base.load(optics.verify(folder/'final.json', r['final_sha256']))
    if not d['closures']:
        check(np.array_equal(edges, base.load(folder/'uncut.json')), 'damage without closure')
    state = baseline.score(edges)
    extra = audit.off_centre(edges)
    final = {k: v for k, v in state.items() if k not in ('faces', 'separated')}
    if not extra:
        cut.inspect_edges(baseline, edges, r['tissue'], d['closures'], 9)
    history = audit.supports(folder, r, d, batch, final)
    flags, progress = audit.review(folder, d, reviews, baseline, edges)
    check(not flags['withdrawal'] and not history['triggers'], 'unexpected withdrawal or correction')
    exact = not extra and cut.exact_endpoint(final, 3)
    if exact:
        audit.tension.parent.check_table(baseline, edges, 3)
    reverse = (len(d['moves']) == 5 and all(d['moves'][i]['closed'] and np.allclose(
        d['moves'][i]['q'], d['moves'][4-i]['q'], atol=1e-6, rtol=0) for i in (0, 1)))
    last = reviews.get('006_review', {})
    gates = dict(unchanged_support=history['preload_sha256'] == prior['support']['preload_sha256'],
                 fresh_open=bool(fresh_ok), exact_three=bool(exact and d['closures'] == 1),
                 receipt=bool(flags['agreement'] and progress == [0, 3] and last.get('verdict') == 'BELOW'
                              and last.get('alternate') is False and list(d['captures'])[-1] == '006_review'),
                 parked=bool(reverse and d['closed'] and not d['ready'] and
                             np.allclose(d['q'], d['entrance_q'], atol=1e-6, rtol=0)),
                 isolation=audit.isolated(d, len(work), int('hold_1' in r['checkpoints'])),
                 mechanics=bool(not extra and not r['tissue']['torn'] and all(m['accepted'] for m in d['moves'])
                                and len(r['rcm']) == 4 and all(s['failures'] == s['collision_blocks'] == 0
                                and s['max_drift_m'] <= .0005 for s in r['rcm'])))
    return dict(name=folder.name, run_sha256=r['run_sha256'], result_sha256=base.sha256(folder/'result.json'),
                first_only=True, reason=r.get('error'), closures=d['closures'], progress=progress,
                planned=info, fresh=fresh, closed_view=before, open_view=after,
                final=final, off_centre=extra, support=history,
                gates=gates, verified=bool(r['passed'] and all(gates.values())))


def verify(root):
    batch = live.registration()
    pin = optics.digest(batch)
    outcomes = base.load(root/'outcomes.json')
    check(base.sha256(root/'registration.json') == pin and set(outcomes) == set(batch['cases']),
          'missing pilot slot')
    fk = camera.model()
    rows = [score(root/n, batch, pin, fk) for n in batch['cases']]
    check(all(outcomes[n] == base.load(root/n/'result.json')['outcome'] for n in batch['cases']),
          'changed outcome')
    return dict(id=batch['pilot_spec']['id'], registration_sha256=pin, verifier_sha256=base.sha256(Path(__file__)),
                scheduled=len(rows), verified=sum(r['verified'] for r in rows), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, report)
    print(report['id'], report['verified'], '/', report['scheduled'])

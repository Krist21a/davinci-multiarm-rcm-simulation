"""Retrospective two-shutter prediction at a stationary, uncut entry. No actuator interface."""
import argparse
from pathlib import Path

import numpy as np

import phase4_sag_hold as hold
from phase4_sag_hold import (ROOT, SLOTS, KEYS, trial, delay, sag, entry, lip, check,
                             read, write, sha, require)

ID = 'phase4_sag_forecast_v1'
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = '72c7cfc3d0c9004e68894e3b415210fa76b48e4788ce530e28752fb874b83fcd'
HOME = ROOT/'validation/task'/ID
OUT = trial.DATA/ID
PAIRS = [(i-1, i) for i in range(9) if i%3]
rotation = check.depth.rotation
geometry = rotation.reach


def registration():
    spec = read(SPEC)
    require(sha(SPEC) == PIN and spec['id'] == ID and spec['ticks'] == trial.plan()['hold_ticks']
            and spec['dt_s'] == .05 and spec['follow'] == 15 and spec['gain'] == .5
            and spec['limit_mm'] == .05, 'changed comparison')
    with hold.layout():
        previous = hold.readers.verify(hold.ESTIMATES, spec['projections'])
        require(previous == dict(optical=spec['optical'])
                and hold.readers.verify(hold.LIGHT, spec['optical']) == hold.setup(spec['capture']),
                'changed shutter archive')
    files = [SPEC, Path(__file__), check.CAL, trial.SPEC]
    files.extend(Path(m.__file__) for m in (hold, trial, sag, delay, entry, check, check.depth,
                                            rotation, geometry, geometry.tool_pose, sag.reach))
    return dict(protocol=spec, sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                pairs=[[KEYS[a], KEYS[b]] for a,b in PAIRS], slots=SLOTS)


def observed(photo, estimate):
    require(estimate['compatible'] and not estimate['issue'] and estimate['optical']['ok']
            and photo['sha256'] == estimate['sha256'], 'missing or mismatched pose')
    for field in ('blade', 'edge'):
        part = photo[field]
        require(not part['issue'], 'missing sensor')
        call = part['call']
        require(call['bound'] and not call['late'] and 0. <= call['reader_ms'] <= call['ms'] == part['ms'] <= 200.
                and call['observation']['bound'] and call['observation']['digest'] == photo['digest'],
                'unbound or late shutter')
    blade = photo['blade']['call']
    prefix, advance, _ = geometry.visible(blade)
    obs = blade['observation']
    require(prefix == 0 and not advance and obs['uncut_hypothesis']
            and np.allclose(geometry.orthogonal(obs['chart']['axes']),
                            geometry.orthogonal(photo['edge']['call']['observation']['axes']),
                            atol=1.e-6, rtol=0.), 'invalid optical references')
    return geometry.array(obs['landmark']['point_m'], (3,))


def correction(previous, current, interval):
    """Camera-frame millimetres. Only the two measured points supply motion."""
    before, after = previous[0], current[0]
    require(np.isfinite(interval) and abs(interval-.75) < 1.e-8 and before['sha256'] != after['sha256']
            and before['digest'] != after['digest'], 'wrong interval or reused image')
    q0, q1 = [geometry.array(pair[1]['joints'], (6,)) for pair in (previous, current)]
    require(np.allclose(q0, q1, rtol=0., atol=1.e-6), 'moving cutter')
    shift = 500.*(observed(*current)-observed(*previous))
    require(np.linalg.norm(shift) < .05, 'motion too large')
    return shift


def solve(config, current, axes, offset_mm):
    """Solve a new request without changing the measured landmark or its certification."""
    model, limits, plan = config
    photo, estimate = current
    q = geometry.array(estimate['joints'], (6,))
    require(geometry.in_limits(q, limits, plan['shaft_abs_max_deg']), 'invalid initial joints')
    view = geometry.orthogonal(axes)
    frame = geometry.orthogonal(photo['blade']['call']['observation']['chart']['axes']) @ view.T
    z, x = rotation.desired_axes(model, frame)
    start = model.pose(q)[:,3]
    request = geometry.array(estimate['optical']['request_mm'], (3,)) + view @ offset_mm
    require(request @ frame[1] > 0., 'nonforward proposal')
    result = geometry.tool_pose.solve(model.pose, q, limits, start+.001*request, z, x, yaw_col=0,
                                      tol_p=geometry.POSITION_M, tol_axis=geometry.ANGLE_RAD)
    answer = geometry.array(result['q'], (6,))
    pose = model.pose(answer)
    require(result['converged'] and result['pos_err_m'] < geometry.POSITION_M
            and max(result['axis_err_rad'], result['yaw_axis_err_rad']) < geometry.ANGLE_RAD
            and pose[:,0] @ x > 0. and pose[:,2] @ z > 0. and (pose[:,3]-start) @ frame[1] > 0.
            and geometry.in_limits(answer, limits, plan['shaft_abs_max_deg']), 'failed pose')
    return dict(ok=True, q=answer.tolist(), request_mm=request.tolist(),
                position_mm=float(result['pos_err_m']*1000.), iterations=result['iterations'],
                z_rad=result['axis_err_rad'], x_rad=result['yaw_axis_err_rad'])


def forecast(config, previous, current, interval, axes):
    try:
        offset = correction(previous, current, interval)
        proposal = solve(config, current, axes, offset)
        return dict(compatible=True, issue=None, forecast=proposal, offset_mm=offset.tolist())
    except (ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(compatible=False, issue=str(exc))


def project_slot(slot):
    folder = hold.OUT/slot
    axes = lip.station(folder)['rotation']
    images, estimates = [read(d/(slot+'.json')) for d in (hold.LIGHT, hold.ESTIMATES)]
    captures = read(folder/'run.json')['captures']
    config = sag.reach.constants()
    rows = []
    for a,b in PAIRS:
        first, second = KEYS[a], KEYS[b]
        require(all(images[k]['sha256'] == captures[k]['sha256'] for k in (first, second)),
                'wrong timestamp source')
        interval = captures[second]['stamp']-captures[first]['stamp']
        item = forecast(config, (images[first], estimates[first]), (images[second], estimates[second]),
                        interval, axes)
        rows.append(dict(previous=first, key=second, interval_s=interval,
                         images=[images[k]['sha256'] for k in (first, second)], **item))
    return rows


def project(pin):
    require(pin == PIN and not OUT.exists(), 'changed plan or repeated comparison')
    start = registration()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json', start)
    files = {}
    for slot in SLOTS:
        path = OUT/(slot+'.json')
        write(path, project_slot(slot))
        files[slot] = sha(path)
    require(start == registration(), 'inputs changed')
    lip.seal(OUT, files)


def verify(pin):
    record = read(OUT/'lock.json')
    require(pin == sha(OUT/'lock.json') and record['start'] == sha(OUT/'start.json')
            and list(record['files']) == SLOTS and read(OUT/'start.json') == registration()
            and all(sha(OUT/(s+'.json')) == v for s,v in record['files'].items()), 'changed forecasts')


def score_slot(slot, baseline):
    frame, log, nodes, track, support = hold.physical(slot)
    require(support == baseline['support'], 'different hold')
    estimates = read(hold.ESTIMATES/(slot+'.json'))
    forecasts = read(OUT/(slot+'.json'))
    require(forecasts == project_slot(slot), 'forecast not reproducible')
    config = sag.reach.constants()
    rows = []
    for (a,b), pred in zip(PAIRS, forecasts, strict=True):
        prev, now = [baseline['rows'][k] for k in (a,b)]
        stops = log['stops']
        i = stops[b]['step']
        require(prev['index'] == now['index'] == b//3 and now['tick']-prev['tick'] == 15
                and stops[a]['step']+15 == i == now['step'] and pred['images'] == [prev['sha256'], now['sha256']]
                and abs(track[i]['time_s']-track[i-15]['time_s']-pred['interval_s']) < 1.e-8,
                'wrong plateau or shutter')
        targets = 500.*(nodes[i:i+16,2,11]+nodes[i:i+16,3,12])-3.10*frame[1]
        current = estimates[KEYS[b]]
        original = None
        if current['compatible']:
            original = 1000.*config[0].pose(np.asarray(current['optical']['q']))[:,3]
        require(delay.audit(targets, frame, original) == now['timing'], 'different reference')
        position = None
        stage = dict(ok=False, issue=pred['issue'])
        if pred['compatible']:
            side = dict(q=np.asarray(current['joints']), nodes=nodes[i])
            stage = entry.assess(config, pred, 'forecast', side, frame)
            position = 1000.*config[0].pose(np.asarray(pred['forecast']['q']))[:,3]
        timing = delay.audit(targets, frame, position)
        rows.append(dict(**pred, slot=slot, index=b//3, tick=now['tick'], stage=stage,
                         before_mm=now['timing'].get('worst_mm'), before=now['ok'] and now['timing']['passed'],
                         original_ok=prev['ok'] and now['ok'], timing=timing))
    return rows


def summarize(rows):
    require([(r['slot'], r['index'], r['previous'], r['key'], r['tick']) for r in rows] ==
            [(s, b//3, KEYS[a], KEYS[b], 23 if b%3 == 1 else 38) for s in SLOTS for a,b in PAIRS],
            'wrong schedule')
    groups = {}
    for tick in (23, 38):
        samples = [r for r in rows if r['tick'] == tick]
        errors, before, held = [], [], []
        for row in samples:
            timing = row['timing']
            if row['compatible']:
                curve = geometry.array(timing['errors_mm'], (16,))
                require(np.min(curve) >= 0. and max(curve) == timing['worst_mm']
                        and abs(curve[0]-row['stage']['error_mm']) < 1.e-9
                        and timing['passed'] == bool(max(curve) < .05)
                        and np.linalg.norm(geometry.array(row['offset_mm'], (3,))) < .05, 'bad forecast')
                errors.append(timing['worst_mm'])
            else:
                require(not timing['passed'] and 'errors_mm' not in timing and not row['stage']['ok'],
                        'accepted missing observation')
            before.append(row['before'])
            held.append(row['original_ok'] and row['stage']['ok'] and timing['passed'])
        groups[str(tick)] = dict(n=len(samples), valid=len(errors), held=sum(held), fixed=sum(before),
                                 gained=sum(y and not x for x,y in zip(before,held)),
                                 lost=sum(x and not y for x,y in zip(before,held)),
                                 max_error_mm=max(errors, default=None),
                                 fixed_max_mm=max(s['before_mm'] for s in samples))
    last = groups['38']
    passed = (last['held'] == 6 and all(v['lost'] == 0 for v in groups.values())
              and last['max_error_mm'] < last['fixed_max_mm'])
    return dict(windows=groups, passed=passed, status='PASS' if passed else 'FAIL')


def score(pin):
    verify(pin)
    cfg = read(SPEC)
    previous = trial.HOME/'estimates'
    parent = read(previous/'summary.json')
    require(sha(previous/'summary.json') == cfg['parent'] and sha(previous/'scores.json') == parent['scores']
            and parent['capture'] == cfg['capture'] and parent['lock'] == cfg['projections']
            and parent['optical'] == cfg['optical'], 'wrong parent')
    source = read(previous/'scores.json')
    old = hold.summarize(source)
    require(all(parent[k] == v for k,v in old.items()) and old['spatial'] == 18
            and all(old['coverage'].values()) and not old['passed'], 'missing baseline checks')
    rows = [r for slot in SLOTS for r in score_slot(slot, source[slot])]
    result = summarize(rows)
    verify(pin)
    write(OUT/'scores.json', rows)
    write(OUT/'summary.json', dict(**result, parent=cfg['parent'], lock=pin, scores=sha(OUT/'scores.json'),
          retrospective=True, new_families=0, online=False, qualification=False,
          closure_authority=False, proposed_stage_executed=False))
    print(sha(OUT/'summary.json'), result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('project','score'))
    parser.add_argument('--pin', required=True)
    args = parser.parse_args()
    dict(project=project, score=score)[args.action](args.pin)

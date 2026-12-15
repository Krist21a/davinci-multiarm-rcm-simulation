"""Lock a three-shutter visual lead before evaluating the full recorded drift interval."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import phase4_sag_settle as source
from phase4_sag_settle import entry, sag, cross, read, sha, write, require, KEYS, SLOTS, trial
import phase4_sag_forecast as pose
import phase4_entry_trend as vision

ID = 'phase4_entry_trend_v1'
ROOT = trial.ROOT
HOME = ROOT/'validation/task'/ID
OUT = trial.DATA/ID
SPEC = ROOT/'config/learn'/(ID+'.json')
PIN = 'fc8fa4dee452280ea0917f36a3c657b50de4790489a33e0eaa188c5babca7b66'
HORIZONS = ('paused','measured','stress')
INPUT = ('stamp','finished_stamp','jaws','joints','photo','estimate','baseline','timing')


def registration():
    cfg = read(SPEC)
    lock = trial.HOME/'shadow-lock.json'
    require(sha(SPEC) == PIN and cfg['id'] == ID
            and cfg['shutters'] == sha(lock) == sha(trial.OUT/'shadow-lock.json')
            and cfg['schedule'] == sha(trial.SPEC) == trial.PIN
            and cfg['calibration'] == sha(cross.check.CAL)
            and list(cfg['stations']) == SLOTS and cfg['ticks'] == list(source.TICKS)
            and cfg['lead_s'] == .375 and cfg['limit_mm'] == .05 and cfg['dt_s'] == .05
            and cfg['approach_ticks'] == 15 and cfg['latency_ticks'] == 16,'unregistered trend')
    originals = read(trial.HOME/'start.json')
    require(sha(trial.HOME/'start.json') == read(lock)['start'] and originals['protocol'] == read(trial.SPEC)
            and all(sha(ROOT/k) == v for k,v in originals['sources'].items()),'different camera sources')
    files = (SPEC,trial.SPEC,lock,cross.check.CAL,trial.HOME/'start.json',Path(__file__),
             Path(pose.__file__),Path(source.__file__),Path(vision.__file__))
    return dict(protocol=cfg,sources={k.relative_to(ROOT).as_posix():sha(k) for k in files})


def inputs(slot,keys):
    records = []
    sealed = read(trial.HOME/'shadow-lock.json')['files'][slot]
    for key in keys:
        path = trial.OUT/slot/'shadow'/(key+'.json')
        require(sha(path) == sealed[key],'changed image record')
        row = read(path)
        require(row['key'] == key and row['slot'] == slot,'crossed frame')
        records.append({name:row[name] for name in INPUT})
    return records


def proposed(config,axes,frames):
    try:
        shift = vision.offset(frames,pose.observed)
        model = config[0]
        def position(solve):
            return 1000.*model.pose(vision.array(solve['q'],(6,)))[:,3]
        prev,last = [position(r['estimate']['optical']) for r in frames[1:]]
        require(np.linalg.norm(prev-last) < .05,'unstable original pair')
        latest = frames[-1]
        result = pose.solve(config,(latest['photo'],latest['estimate']),axes,shift)
        jump = float(np.linalg.norm(position(result)-prev))
        require(jump < .05,'unstable revised pair')
        return dict(compatible=True,issue=None,offset_mm=shift.tolist(),jump_mm=jump,forecast=result)
    except (TypeError,ValueError,KeyError,ArithmeticError,np.linalg.LinAlgError) as exc:
        return dict(compatible=False,issue=str(exc))


def predict(slot,config):
    yaw = read(SPEC)['stations'][slot]
    axes = read(cross.check.CAL)['stations'][yaw]['rotation']
    results = []
    for index in range(3):
        keys = KEYS[3*index:3*index+3]
        frames = inputs(slot,keys)
        start = perf_counter_ns()
        estimate = proposed(config,axes,frames)
        elapsed = perf_counter_ns()-start
        results.append(dict(keys=keys,stamps=[x['stamp'] for x in frames],
                            images=[x['photo']['digest'] for x in frames],elapsed_ns=elapsed,**estimate))
    return results


def project(pin):
    require(pin == PIN and not OUT.exists(),'existing predictions or different protocol')
    start = registration()
    OUT.mkdir(exist_ok=False)
    write(OUT/'start.json',start)
    config = sag.reach.constants()
    for s in SLOTS:
        write(OUT/(s+'.json'),predict(s,config))
    require(registration() == start,'changed inputs')
    write(OUT/'lock.json',dict(start=sha(OUT/'start.json'),files={s:sha(OUT/(s+'.json')) for s in SLOTS}))
    print('lock',sha(OUT/'lock.json'),flush=True)


def verify(pin):
    sealed = read(OUT/'lock.json')
    require(sha(OUT/'lock.json') == pin and read(OUT/'start.json') == registration()
            and sha(OUT/'start.json') == sealed['start'] and list(sealed['files']) == SLOTS
            and all(sha(OUT/(s+'.json')) == v for s,v in sealed['files'].items()),'changed prediction')


def evaluate(curve,elapsed,eligible):
    result = source.horizons(curve,elapsed,eligible)
    return dict(lag=result['lag'],paused=result['paused'],measured=result['continuous'],
                stress=bool(eligible and curve is not None and max(curve) < .05),
                paused_mm=result.get('paused_mm'),measured_mm=result.get('continuous_mm'),
                stress_mm=None if curve is None else max(curve))


def assess(slot,original):
    frame,log,nodes,track,support = source.physical(slot)
    require(support == original['support'] and str(read(trial.OUT/'registration.json')['probes'][slot]['yaw_deg'])
            == read(SPEC)['stations'][slot],'changed physical record')
    config = sag.reach.constants()
    sealed = read(OUT/(slot+'.json'))
    rows = []
    for i,(proposal,replay) in enumerate(zip(sealed,predict(slot,config),strict=True)):
        require(proposal == dict(replay,elapsed_ns=proposal['elapsed_ns']) and proposal['elapsed_ns'] > 0,
                'forecast not reproducible')
        j = 3*i+2
        batch = original['rows'][j-2:j+1]
        witnesses = original['measurements'][j-2:j+1]
        require(proposal['images'] == [x['pixels'] for x in witnesses]
                and proposal['stamps'] == [x['stamp'] for x in witnesses]
                and proposal['keys'] == [x['key'] for x in batch]
                and all(x['index'] == i for x in batch),'crossed plateau')
        last = batch[-1]
        step = last['step']
        require(last['tick'] == 160 and log['holds'][i]['end'] == step+31
                and abs(track[step]['time_s']-proposal['stamps'][-1]) < 1.e-8,'partial horizon')
        window = nodes[step:step+32]
        targets = 500.*(window[:,2,11]+window[:,3,12])-3.10*frame[1]
        duration = witnesses[-1]['host_ns']['total']+proposal['elapsed_ns']
        eligible = all(r['ok'] for r in batch)
        errors = None
        stage = dict(ok=False,issue=proposal['issue'])
        if proposal['compatible']:
            side = dict(q=np.asarray(witnesses[-1]['joints']),nodes=nodes[step])
            stage = entry.assess(config,proposal,'forecast',side,frame)
            position = 1000.*config[0].pose(np.asarray(proposal['forecast']['q']))[:,3]
            errors = np.linalg.norm(targets-position,axis=1).tolist()
        rows.append(dict(slot=slot,index=i,key=last['key'],proposal=proposal,stage=stage,
                         original_ok=eligible,duration_ns=duration,errors_mm=errors,
                         before=evaluate(last['errors_mm'],duration,eligible),
                         after=evaluate(errors,duration,eligible and stage['ok'])))
    return rows


def baseline():
    path = trial.HOME/'audit'
    report = read(path/'summary.json')
    data = read(path/'scores.json')
    require(sha(path/'summary.json') == read(SPEC)['previous'] and sha(path/'scores.json') == report['scores']
            and all(report[k] == v for k,v in source.summarize(data).items())
            and report['spatial'] == report['matched'] == 18 and report['stable'] == 6
            and all(all(v.values()) for v in report['coverage'].values())
            and not report['settled'],'different settling baseline')
    return data


def summarize(rows):
    data = baseline()
    require([(r['slot'],r['index'],r['key']) for r in rows] ==
            [(s,i,KEYS[3*i+2]) for s in SLOTS for i in range(3)],'missing plateau')
    elapsed,seen = [],set()
    for row in rows:
        i = row['index']*3
        original = data[row['slot']]
        captures = original['measurements'][i:i+3]
        base = original['rows'][i+2]
        proposal = row['proposal']
        duration = row['duration_ns']
        require(proposal['keys'] == KEYS[i:i+3] and proposal['images'] == [r['pixels'] for r in captures]
                and proposal['stamps'] == [r['stamp'] for r in captures]
                and type(proposal['elapsed_ns']) is int and proposal['elapsed_ns'] > 0
                and duration == captures[-1]['host_ns']['total']+proposal['elapsed_ns']
                and row['original_ok'] and row['before'] == evaluate(base['errors_mm'],duration,True),
                'wrong reference or time')
        seen.update(proposal['images'])
        elapsed.append(duration)
        curve = row['errors_mm']
        require(proposal['compatible'] == (curve is not None)
                and row['after'] == evaluate(curve,duration,row['stage']['ok']),'changed forecast')
        if curve is not None:
            drift = vision.array(base['drift_mm'],(32,))
            values = vision.array(curve,(32,))
            require(abs(row['stage']['error_mm']-values[0]) < 1.e-9
                    and 0. <= proposal['jump_mm'] < .05
                    and np.linalg.norm(vision.array(proposal['offset_mm'],(3,))) < .05
                    and (np.abs(values-values[0]) <= drift+1.e-9).all()
                    and (drift <= values+values[0]+1.e-9).all(),'invalid displacement')
    require(len(seen) == 18,'reused exposure')
    comparison = {}
    for k in HORIZONS:
        before,after = [[r[method] for r in rows] for method in ('before','after')]
        comparison[k] = dict(fixed=sum(x[k] for x in before),held=sum(x[k] for x in after),
                             gains=sum(not x[k] and y[k] for x,y in zip(before,after,strict=True)),
                             losses=sum(x[k] and not y[k] for x,y in zip(before,after,strict=True)),
                             fixed_max_mm=max((x[k+'_mm'] for x in before if x[k+'_mm'] is not None),default=None),
                             max_mm=max((x[k+'_mm'] for x in after if x[k+'_mm'] is not None),default=None))
    worst = comparison['stress']
    geometric = (all(v['held'] == 6 and v['losses'] == 0 for v in comparison.values())
                 and worst['max_mm'] < worst['fixed_max_mm'])
    return dict(n=6,shutters=len(seen),valid=sum(r['stage']['ok'] for r in rows),
                comparison=comparison,geometric=geometric,within_100ms=sum(v <= 100_000_000 for v in elapsed),
                within_200ms=sum(v <= 200_000_000 for v in elapsed),max_host_ms=max(elapsed)/1.e6,
                max_prediction_ms=max(r['proposal']['elapsed_ns'] for r in rows)/1.e6,
                passed=bool(geometric and max(elapsed) <= 100_000_000))


def score(pin):
    verify(pin)
    control = baseline()
    require(sha(trial.OUT/'finish.json') == sha(trial.HOME/'finish.json')
            == read(trial.HOME/'shadow-lock.json')['capture'],'changed raw study')
    rows = [row for s in SLOTS for row in assess(s,control[s])]
    report = summarize(rows)
    verify(pin)
    write(OUT/'scores.json',rows)
    write(OUT/'summary.json',dict(**report,lock=pin,scores=sha(OUT/'scores.json'),retrospective=True,
                                  new_families=0,online_control=False,qualification=False,motion_authority=False))
    print('summary',sha(OUT/'summary.json'),report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    dict(project=project,score=score)[args.action](args.pin)

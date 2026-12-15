"""Score the complete waiting intervals of two passive, uncut entry trials."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_lip_sampling_replay as lip
from phase4_lip_sampling_replay import check,transfer,delay,sag,entry,readers,read,require,sha,write,sensor
import run_phase4_sag_hold as trial
from run_phase4_sag_hold import OUT,ROOT,SLOTS,KEYS,ARMS

LIGHT,ESTIMATES = OUT/'optical',OUT/'estimates'


def setup(pin):
    plan = trial.plan()
    done,start = read(OUT/'finish.json'),read(OUT/'start.json')
    require(pin==sha(OUT/'finish.json') and done['start']==sha(OUT/'start.json')
            and start['protocol']==plan and start['keys']==KEYS and start['slots']==list(done['slots'])==SLOTS
            and sha(OUT/'registration.json')==plan['reference']
            and all(sha(ROOT/k)==v for k,v in start['sources'].items()),'different registration')
    for slot in SLOTS:
        folder = OUT/slot
        group = done['slots'][slot]
        require(group['preload']==start['preloads'][slot] and sha(folder/'run.json')==group['run']
                and sha(folder/'result.json')==group['result'] and start['references'][slot]==
                sha(trial.prior.VIEWS/slot/'result.json'),'wrong group')
    require(sha(lip.HOME/'estimates/summary.json')==plan['spatial'] and
            sha(check.HOME/'summary.json')==plan['range'] and sha(delay.HOME/'summary.json')==plan['timing']
            and len(set(start['preloads'].values()))==2,'changed parent')
    for module in (trial,sensor,sensor.bent,check,check.depth,sag,readers,sag.direction.sensor,lip,delay,transfer):
        path = Path(module.__file__)
        require(sha(path)==start['sources'][path.relative_to(ROOT).as_posix()],'unbound program')
    return dict(capture=pin,plan=trial.PIN,code=sha(Path(__file__)),keys=KEYS,slots=SLOTS,
                calibration=sha(check.CAL),observer=sha(Path(sensor.__file__)))


@contextmanager
def layout():
    with patch.multiple(readers,OUT=OUT,LIGHT=LIGHT,ESTIMATES=ESTIMATES,KEYS=KEYS,SLOTS=SLOTS,setup=setup):
        yield


def observe(pin):
    require(read(check.CAL)==check.calibration(),'changed axial calibration')
    with patch.object(entry.history,'camera',sensor):
        readers.observe(pin)


def project(pin):
    plan = readers.verify(LIGHT,pin)
    require(plan==setup(plan['capture']),'changed camera output')
    ESTIMATES.mkdir(exist_ok=False)
    write(ESTIMATES/'start.json',dict(optical=pin))
    config = sag.reach.constants()
    files = {}
    for slot in SLOTS:
        folder = OUT/slot
        views = read(LIGHT/(slot+'.json'))
        for photo in views.values():
            if not photo['blade']['issue']:
                observation = photo['blade']['call']['observation']
                require(observation['uncut_hypothesis'] and len(observation['chart']['levels_px'])==19,
                        'different camera inference')
        results = check.project_slot(folder,views,KEYS,lip.station(folder),config)
        path = ESTIMATES/(slot+'.json')
        write(path,results)
        files[slot] = sha(path)
    require(readers.verify(LIGHT,pin)==plan==setup(plan['capture']),'observations changed')
    readers.lock(ESTIMATES,files)


def trajectory(log,track,tcp,frame):
    """Check every hold and ramp against applied motion, not just shutter times."""
    cfg = trial.plan()
    holds,stops,commands = log['holds'],log['stops'],log['commands']
    require(len(holds)==3 and len(stops)==9 and len(commands)==160 and len(tcp)==len(track)
            and [r['key'] for r in stops]==KEYS and holds[0]['begin']>=128 and
            holds[-1]['end']+16==len(track),'incomplete plateau sequence')
    base = tcp[holds[0]['begin'],:,:,3]
    first = holds[0]['begin']
    timeline = []
    movements = []
    for index,(hold,level) in enumerate(zip(holds,cfg['levels_um'],strict=True)):
        begin,end = hold['begin'],hold['end']
        require(hold['index']==index and hold['down_um']==level and end-begin+1==53,
                'different hold')
        if index:
            sequence = trial.sweep(cfg['levels_um'][index-1],level)
            group = commands[(index-1)*80:index*80]
            require([x['step'] for x in group]==list(range(holds[index-1]['end']+1,begin))
                    and [x['down_um'] for x in group]==sequence and all(tuple(c['q'])==ARMS
                    and all(sag.projection.array(c['q'][arm],(6,)).size==6 for arm in ARMS) for c in group),
                    'different ramp')
            timeline.extend((c['step'],c['down_um'],'sweep_'+str(index)) for c in group)
        previous = begin
        for j,tick in enumerate(cfg['hold_ticks']):
            i = index*3+j
            stop = stops[i]
            require(stop==dict(key=KEYS[i],tick=tick,index=index,step=begin+tick-1,down_um=level)
                    and stop['step']+cfg['follow_ticks']<=end,'missing shutter interval')
            timeline.extend((k,level,'entry_'+trial.LEVELS[i]) for k in range(previous,stop['step']+1))
            previous = stop['step']+1
        timeline.extend((k,level,'follow_'+str(index)) for k in range(previous,end+1))
        change = tcp[begin:end+1,:,:,3]-tcp[begin,:,:,3]
        movements.append(float(1000.*np.linalg.norm(change,axis=2).max()))
    require([r[0] for r in timeline]==list(range(first,first+319)) and max(movements)<=.020,
            'unexpected duration or moving support')
    peak = 0.
    for i,value,phase in timeline:
        require(track[i]['phase']==phase and abs(track[i]['time_s']-track[first]['time_s']
                -(i-first)*cfg['dt_s'])<1.e-8,'wrong phase or shutter clock')
        delta = 1000.*(tcp[i,:,:,3]-base)+.001*value*frame[2]
        error = float(np.linalg.norm(delta,axis=1).max())
        require(error<=.020,'support displacement mismatch')
        peak = max(error,peak)
    return dict(motion_steps=len(commands),hold_steps=len(timeline)-len(commands),
                peak_delta_mm=peak,hold_delta_mm=movements)


def physical(slot):
    folder = OUT/slot
    record = read(OUT/'finish.json')['slots'][slot]
    with trial.first.layout():
        frame,stats = entry.support(folder,slot,record)
    log,result = read(folder/'run.json'),read(folder/'result.json')
    with np.load(folder/'support.npz',allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    track = result['tracking']
    require(log['mode']=='closed_plateaus' and log['seed']==trial.plan()['seed_base']+SLOTS.index(slot)
            and not result['decisions'] and all(p['closures']==0 and .04<=p['strain']<=.25 for p in track)
            and all(not any(result['checkpoints']['release_'+str(k)]['counts'].values()) for k in range(5))
            and all(np.array_equal(x[-1],nodes[0,-1]) for x in nodes),'changed sheet, closure, or grip')
    return frame,log,nodes,track,dict(**stats,**trajectory(log,track,tcp,frame))


def score_slot(slot):
    folder = OUT/slot
    frame,log,nodes,track,support = physical(slot)
    initial = np.asarray(read(folder/'uncut.json'))
    config = sag.reach.constants()
    images,estimates = [read(d/(slot+'.json')) for d in (LIGHT,ESTIMATES)]
    rows = []
    for stop in log['stops']:
        key,i = stop['key'],stop['step']
        photo,pred = images[key],estimates[key]
        q = np.array(pred['joints'])
        require(np.allclose(q,estimates[KEYS[0]]['joints'],atol=1.e-6,rtol=0.),'changed closed pose')
        raw = readers.estimate(config,photo,q,lip.station(folder)['rotation'])
        with patch.object(sag,'FOLDER',folder),patch.object(sag,'SLOT',slot):
            ref = sag.judge(config,key,photo,raw,log,frame,initial,track[i]['time_s'],nodes[i])
        row = check.assess(config,folder,log,key,photo,pred,frame,initial)
        require(ref['measurement']==row['raw'] and ref['ok']==transfer.raw_ok(row),'changed original')
        if not photo['blade']['issue']:
            chart = photo['blade']['call']['observation']['chart']
            row['surface'] = {k:chart[k] for k in ('arc_mm','local_mm','margin_mm','min_samples','max_scatter_mm')}
        frozen = None
        if pred['compatible']:
            estimate = sag.projection.array(pred['optical']['q'],(6,))
            frozen = 1000.*config[0].pose(estimate)[:,3]
        targets = 500.*(nodes[i:i+16,2,11]+nodes[i:i+16,3,12])-3.10*frame[1]
        time = delay.audit(targets,frame,frozen)
        if frozen is not None:
            require(abs(time['initial_mm']-row['stage']['error_mm'])<1.e-9,'changed initial stage')
        rows.append(dict(row,index=stop['index'],tick=stop['tick'],step=i,command_um=stop['down_um'],
                         material=sag.material(nodes[i],frame),timing=time))
    return dict(rows=rows,support=support)


def summarize(data):
    spec = trial.plan()
    rows = [r for slot in SLOTS for r in data[slot]['rows']]
    require(list(data)==SLOTS and len(rows)==len({r['sha256'] for r in rows})==18 and
            [(r['slot'],r['index'],r['tick'],r['command_um'],r['key']) for r in rows]==[
                (s,i,t,d,KEYS[3*i+j]) for s in SLOTS for i,d in enumerate(spec['levels_um'])
                for j,t in enumerate(spec['hold_ticks'])],'changed waiting schedule')
    coverage = {}
    for slot in SLOTS:
        points = [r['material']['target_mm'] for r in data[slot]['rows'] if r['tick']==38]
        require(np.isfinite(points).all(),'invalid deflection')
        coverage[slot] = bool(points[1]>=spec['large_mm'] and points[1]-points[0]>=.30)
    periods = {}
    for tick in spec['hold_ticks']:
        samples = [r for r in rows if r['tick']==tick]
        errors = []
        for r in samples:
            series = r['timing']
            if r['compatible']:
                curve = sag.projection.array(series['errors_mm'],(16,))
                require(np.all(curve>=0.) and abs(curve[0]-r['stage']['error_mm'])<1.e-9
                        and series['worst_mm']==float(max(curve))
                        and series['passed']==bool(max(curve)<.05),'inconsistent error series')
                errors.append(series['worst_mm'])
            else:
                require(not r['ok'] and not series['passed'] and 'errors_mm' not in series,'missing pose')
        periods[str(tick)] = dict(n=len(samples),spatial=sum(r['ok'] for r in samples),
                                  held=sum(r['ok'] and r['timing']['passed'] for r in samples),
                                  unknown=sum(not r['compatible'] for r in samples),
                                  max_error_mm=max(errors,default=None),
                                  max_movement_mm=max(r['timing']['max_move_mm'] for r in samples))
    good = sum(r['ok'] for r in rows)
    incorrect = sum(r['compatible'] and not r['ok'] for r in rows)
    passed = all(coverage.values()) and good==18 and incorrect==0 and periods['38']['held']==6
    status = 'INSUFFICIENT_SAG' if not all(coverage.values()) else 'PASS' if passed else 'FAIL'
    return dict(coverage=coverage,n=18,spatial=good,incorrect=incorrect,windows=periods,
                passed=passed,status=status,max_edge_ms=max(r['angle']['ms'] for r in rows),
                max_blade_ms=max(r['blade_ms'] for r in rows))


def score(pin):
    optical = readers.verify(ESTIMATES,pin)['optical']
    plan = readers.verify(LIGHT,optical)
    require(plan==setup(plan['capture']),'changed optical registration')
    data = {slot:score_slot(slot) for slot in SLOTS}
    report = summarize(data)
    require(readers.verify(ESTIMATES,pin)==dict(optical=optical)
            and readers.verify(LIGHT,optical)==plan==setup(plan['capture']),'changed final record')
    write(ESTIMATES/'scores.json',data)
    write(ESTIMATES/'summary.json',dict(**report,capture=plan['capture'],optical=optical,lock=pin,
          scores=sha(ESTIMATES/'scores.json'),new_families=0,online=False,qualification=False,
          closure_authority=False,proposed_stage_executed=False))
    print('summary',sha(ESTIMATES/'summary.json'),report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('observe','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    with layout():
        dict(observe=observe,project=project,score=score)[args.action](args.pin)

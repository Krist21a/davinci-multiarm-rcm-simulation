"""Seal camera-only measurements, then kinematic estimates, then check physical sag."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_entry_challenge_replay as readers
from phase4_entry_challenge_replay import direction,entry,legacy,projection,reach,read,require,seq,sha,write
import run_phase4_sag_entry as trial
from run_phase4_sag_entry import SLOT,KEYS,OUT,ARMS

LIGHT,ESTIMATES = OUT/'optical',OUT/'estimates'
FOLDER = OUT/SLOT


def setup(pin):
    cfg = trial.plan()
    start = read(OUT/'start.json')
    done = read(OUT/'finish.json')
    require(sha(OUT/'finish.json')==pin and sha(OUT/'start.json')==done['start']
            and list(done['slots'])==[SLOT] and start['protocol']==cfg and start['keys']==KEYS
            and all(sha(entry.ROOT/k)==h for k,h in start['sources'].items()),'wrong excursion')
    slot = done['slots'][SLOT]
    require(sha(OUT/'registration.json')==cfg['reference'] and sha(FOLDER/'run.json')==slot['run']
            and sha(FOLDER/'result.json')==slot['result'] and slot['preload']==start['preload']
            and sha(trial.prior.VIEWS/SLOT/'result.json')==start['reference'],'changed fixture')
    anchors = sha(entry.LIGHT/'start.json')
    prior = trial.challenge.HOME
    require(sha(prior/'estimates/summary.json')==cfg['prior'] and read(prior/'estimates/summary.json')['passed']
            and read(prior/'optical/start.json')['anchors']==anchors
            and read(prior/'optical/start.json')['code']==sha(Path(readers.__file__)),'changed readers')
    return dict(capture=pin,plan=sha(trial.SPEC),code=sha(Path(__file__)),anchors=anchors,keys=KEYS,slots=[SLOT])


@contextmanager
def layout():
    # Run the identical two independent readers on a different corpus, in this process only.
    with patch.multiple(readers,OUT=OUT,LIGHT=LIGHT,ESTIMATES=ESTIMATES,SLOTS=[SLOT],KEYS=KEYS,setup=setup):
        yield


def material(nodes,frame):
    """World-independent millimetres in the fixed far edge frame. Positive sag is downward."""
    x = projection.array(nodes,(14,24,3))
    u,v,n = projection.orthogonal(frame)
    origin = x[-1,11:13].mean(axis=0)
    near = x[0,11:13].mean(axis=0)
    target = (x[2,11]+x[3,12])*.5
    return dict(near_mm=-1000.*float((near-origin)@n),target_mm=-1000.*float((target-origin)@n),
                local_mm=(1000.*np.array([u,v,n])@(target-origin)).tolist())


def trajectory(schedule,positions,frame):
    """Compare every ramp update and every settling frame with the two actual TCPs."""
    heights = trial.plan()['steps_um']
    stops,commands = schedule['stops'],schedule['commands']
    require(len(commands)==160 and [p['down_um'] for p in stops]==heights
            and [p['key'] for p in stops]==KEYS and len(positions)>stops[-1]['step']
            and stops[0]['step']>=128+7,'incomplete stops')
    base = positions[stops[0]['step'],:,:,3]
    path = []
    peak = 0.
    for i,item in enumerate(stops):
        first = item['step']-7
        if i:
            group = commands[(i-1)*20:i*20]
            require([c['step'] for c in group]==list(range(stops[i-1]['step']+1,first))
                    and [c['down_um'] for c in group]==trial.ramp(heights[i-1],heights[i],20)
                    and all(tuple(c['q'])==ARMS and all(projection.array(c['q'][k],(6,)).size==6 for k in ARMS)
                            for c in group),'changed ramp or joint sequence')
            path.extend((c['step'],c['down_um']) for c in group)
        path.extend((j,item['down_um']) for j in range(first,item['step']+1))
    for j,um in path:
        delta = 1000.*(positions[j,:,:,3]-base)
        difference = np.linalg.norm(delta+um*.001*frame[2],axis=1)
        require((difference<=.02).all(),'applied displacement mismatch')
        peak = max(peak,float(difference.max()))
    levels = []
    for stop in stops:
        delta = 1000.*(positions[stop['step'],:,:,3]-base)
        levels.append({k:float(-d@frame[2]) for k,d in zip(ARMS,delta,strict=True)})
    return levels,dict(motion_steps=len(commands),settling_steps=len(path)-len(commands),peak_delta_mm=peak)


def mechanical():
    index = read(OUT/'finish.json')['slots'][SLOT]
    with trial.layout():
        frame,support = entry.support(FOLDER,SLOT,index)
    log = read(FOLDER/'run.json')
    result = read(FOLDER/'result.json')
    with np.load(FOLDER/'support.npz',allow_pickle=False) as f:
        nodes,tcp = f['nodes'],f['tcp']
    levels,excursion = trajectory(log,tcp,frame)
    require(not result['decisions'] and all(x['closures']==0 and .04<=x['strain']<=.25
            for x in result['tracking']) and all(
            not any(result['checkpoints']['release_'+str(k)]['counts'].values()) for k in range(5)),
            'unexpected state, strain or retained contact')
    require(all(np.array_equal(nodes[0,-1],x[-1]) for x in nodes),'moving fixed edge')
    return frame,log,nodes,levels,dict(**support,**excursion)


def judge(config,key,photo,row,log,frame,baseline,stamp,nodes):
    pin = photo['sha256']
    jaw,tcp,xyz,side = legacy.labels(FOLDER,log,key,pin)
    require(jaw=='closed' and pin==row['sha256'] and np.array_equal(side['q'],row['joints'])
            and np.array_equal(side['edges'],baseline) and np.array_equal(side['nodes'],nodes)
            and stamp==log['captures'][key]['stamp']
            and entry.pixel_digest(legacy.sensor(FOLDER/(key+'.npz')))==photo['digest'],'mixed exposure')
    angle = direction.assess(config,dict(row,issue=row['edge_issue']),photo['edge'],side['tcp'],frame)
    blade = photo['blade']
    measurement = dict(correct=False)
    if not blade['issue']:
        axes = frame[:2]@np.asarray(log['captures'][key]['cam_R'])
        measurement = seq.prior.measure(SLOT,key,dict(result=blade['call']['observation'],ms=blade['ms']),
                                        tcp,xyz,axes,0)
    stage = entry.assess(config,row,'optical',side,frame)
    ok = (row['compatible'] and angle['ok'] and angle['state']=='compatible' and blade['ms']<=200.
          and measurement['correct'] and max(measurement[k+'_mm'] for k in ('tip','target','vector'))<.05
          and stage['ok'])
    return dict(key=key,sha256=pin,angle=angle,measurement=measurement,stage=stage,blade_ms=blade['ms'],
                blade_issue=row['issue'],compatible=row['compatible'],ok=bool(ok))


def summarize(rows):
    heights = trial.plan()['steps_um']
    require([r['key'] for r in rows]==KEYS and [r['command_um'] for r in rows]==heights
            and len({r['sha256'] for r in rows})==9,'incomplete timeline')
    initial = rows[0]['material']['target_mm']
    values = [r['material']['target_mm'] for r in rows]
    require(np.isfinite(values).all(),'invalid sag')
    large = [r['key'] for r in rows if r['material']['target_mm']>=trial.plan()['large_mm']
             and r['material']['target_mm']-initial>=.30]
    good = sum(r['ok'] for r in rows)
    unsafe = sum(r['compatible'] and not r['ok'] for r in rows)
    return dict(coverage=bool(large),large=large,n=len(rows),ok=good,false_compatible=unsafe,
                unknown=sum(not r['compatible'] for r in rows),max_sag_mm=max(values),start_mm=initial,
                final_mm=values[-1],down_mm=max(values)-initial,max_blade_ms=max(r['blade_ms'] for r in rows),
                max_edge_ms=max(r['angle']['ms'] for r in rows),
                status='INSUFFICIENT_SAG' if not large else 'PASS' if good==9 else 'FAIL',
                passed=bool(large) and good==9 and not unsafe)


def score(pin):
    light = readers.verify(ESTIMATES,pin)['optical']
    plan = readers.verify(LIGHT,light)
    require(plan==setup(plan['capture']),'changed observations')
    frame,log,nodes,levels,stats = mechanical()
    observations,predictions = [read(x/(SLOT+'.json')) for x in (LIGHT,ESTIMATES)]
    baseline = np.asarray(read(FOLDER/'uncut.json'))
    trace = read(FOLDER/'result.json')['tracking']
    config = reach.constants()
    rows = []
    for stop,measured in zip(log['stops'],levels,strict=True):
        key,i = stop['key'],stop['step']
        require(np.allclose(predictions[key]['joints'],predictions[KEYS[0]]['joints'],atol=1.e-6,rtol=0.),
                'cutter changed position')
        row = judge(config,key,observations[key],predictions[key],log,frame,baseline,trace[i]['time_s'],nodes[i])
        rows.append(dict(row,step=i,command_um=stop['down_um'],arms_mm=measured,material=material(nodes[i],frame)))
    report = summarize(rows)
    require(readers.verify(ESTIMATES,pin)==dict(optical=light)
            and readers.verify(LIGHT,light)==plan==setup(plan['capture']),'changed final record')
    write(ESTIMATES/'scores.json',dict(rows=rows,support=stats))
    write(ESTIMATES/'summary.json',dict(capture=plan['capture'],optical=light,lock=pin,**report,
                                       scores=sha(ESTIMATES/'scores.json'),new_families=0,
                                       online=False,qualification=False,closure_authority=False))
    print('summary',sha(ESTIMATES/'summary.json'),report,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('observe','project','score'))
    parser.add_argument('--pin',required=True)
    args = parser.parse_args()
    with layout():
        dict(observe=readers.observe,project=readers.project,score=score)[args.action](args.pin)

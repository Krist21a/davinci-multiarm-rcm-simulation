"""Score sealed optical histories without treating noise repeats as independent mechanics."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import phase4_noise_predict as forecast
from phase4_noise_predict import (live,camera,trend,cross,sag,entry,read,write,sha,check,COUNT,
                                  OUT,HOME,KEYS,SLOTS,PRED)
from run_phase4_noise_work import mapped,CONTROL
from run_phase4_mapped_work import recovery
import phase4_mapped_work as before

AUDIT = OUT/'audit'
HORIZONS = (15,21,31)


def registration(pin):
    start = forecast.verify(pin)
    lock = read(OUT/'shadow-lock.json')
    check(live.verify(start['capture']) == lock,'unverified shutter')
    previous = read(CONTROL/'summary.json')
    check(sha(CONTROL/'scores.json') == previous['scores'] and
          all(previous[k] == v for k,v in before.summarize(read(CONTROL/'scores.json')).items())
          and sha(mapped.OUT/'finish.json') == sha(mapped.HOME/'finish.json')
          and sha(mapped.OUT/'shadow-lock.json') == sha(mapped.HOME/'shadow-lock.json'),
          'changed prior baseline')
    return dict(**start,predictions=pin,analysis=sha(Path(__file__)),previous=sha(CONTROL/'summary.json'))


def physical(slot):
    folder,old = OUT/slot,mapped.OUT/slot
    prior = read(mapped.HOME/'finish.json')['slots'][slot]
    check(all(sha(old/name) == prior[field] for name,field in
              [('result.json','result'),('support.npz','support'),('run.json','run')]),'wrong baseline')
    with (patch.multiple(trend.source,OUT=OUT,trial=live),patch.object(entry,'support',recovery.support),
          patch.multiple(recovery,OUT=OUT,PROOF=mapped.PROOF.parent)):
        frame,log,nodes,tracking,support = trend.source.physical(slot)
    a,b = [read(p/'result.json') for p in (old,folder)]
    check(set(a) == set(b) and all(a[k] == b[k] for k in a if k not in ('dedicated','run_sha256'))
          and support == read(CONTROL/'scores.json')[slot]['support'],'mechanical changes')
    source = read(old/'run.json')
    check(all(log[k] == source[k] for k in ('commands','stops','holds','settings','native_serials'))
          and str(read(OUT/'registration.json')['probes'][slot]['yaw_deg']) ==
          read(trend.SPEC)['stations'][slot],'changed camera or support steps')
    mapped.guard.check_pairs(log)
    mapped.validate_settings(log['settings'])
    sides,coverage = {},{}
    initial = np.asarray(read(folder/'uncut.json'))
    for key,stop in zip(KEYS,log['stops'],strict=True):
        image = log['captures'][key]
        anchor = live.primary(folder,key,log)
        control = live.primary(old,key,source)
        jaw,tcp,xyz,side = cross.check.legacy.labels(folder,log,key,image['sha256'])
        step = stop['step']
        check(image['stamp'] == source['captures'][key]['stamp']
              and all(image[k] == source['captures'][key][k] for k in ('cam_R','cam_t','focal','role'))
              and np.array_equal(anchor[0],control[0]) and not np.array_equal(anchor[1],control[1])
              and jaw == 'closed' and np.array_equal(initial,side['edges'])
              and abs(tracking[step]['time_s']-image['stamp']) < 1.e-8
              and np.array_equal(side['nodes'],nodes[step]),'wrong shutter or physical state')
        sides[key] = (tcp,xyz,side)
        coverage[key] = sag.material(nodes[step],frame)['target_mm']
    for i in (0,2):
        a,b = [coverage[KEYS[j]] for j in (i,i+3)]
        check(b >= .5 and b-a >= .30,'insufficient sag')
    return frame,log,nodes,sides,support,coverage


def independent(arrays,token,q,view,config,edge,blade):
    """Repeat the two readers and original sequential solvers directly on decoded noisy arrays."""
    pixels,a,b = cross.pair.observe(arrays,edge,blade,None)
    check(pixels == token,'unverified input')
    photo = dict(sha256=token,digest=pixels,edge=a,blade=b)
    raw = cross.readers.estimate(config,photo,q,view['rotation'])
    assisted = cross.check.depth.estimate(config,photo,q,view,raw)
    return dict(photo=photo,baseline=raw,estimate=assisted)


def spatial(config,view,meta,pose,reference,frame,sidecar):
    """Original range and orientation predicates, with the noisy token bound to its parent shutter."""
    tcp,xyz,side = sidecar
    photo,row,raw = [pose[k] for k in ('photo','estimate','baseline')]
    check(np.array_equal(side['q'],row['joints']) and np.array_equal(side['grip'],pose['jaws']),
          'different encoder or jaw state')
    solved = cross.readers.estimate(config,photo,side['q'],view['rotation'])
    check(raw == solved and row == cross.check.depth.estimate(config,photo,side['q'],view,raw),
          'unreproducible original solve')
    angle = sag.direction.assess(config,dict(raw,issue=raw['edge_issue']),photo['edge'],side['tcp'],frame)
    solver = bool(raw.get('estimate',{}).get('ok') and sag.projection.in_limits(
                  np.asarray(raw['estimate']['q']),config[1],config[2]['shaft_abs_max_deg']))
    blade = photo['blade']
    def measure(call):
        axes = frame[:2]@np.asarray(meta['cam_R'])
        return cross.check.seq.prior.measure(meta['slot'],meta['key'],
                        dict(result=call['observation'],ms=blade['ms']),tcp,xyz,axes,0)
    original = assisted = dict(correct=False)
    if not blade['issue']:
        obs = blade['call']['observation']
        check(obs['uncut_hypothesis'] and len(obs['chart']['levels_px']) == 19,'wrong optical setup')
        original = measure(blade['call'])
    if 'depth_mm' in row:
        assisted = measure(cross.check.depth.reproject(blade['call'],row['depth_mm']))
        check(original['target_mm'] == assisted['target_mm'],'changed target')
    stage = entry.assess(config,row,'optical',side,frame)
    good = (row['compatible'] and raw['compatible'] and angle['ok'] and solver
            and angle['state'] == 'compatible' and blade['ms'] <= 200. and original['correct']
            and assisted['correct'] and original['tip_mm'] < .05
            and max(assisted[k+'_mm'] for k in ('tip','target','vector')) < .05 and stage['ok'])
    timing = pose['timing']
    elapsed = [timing['edge_ms'],timing['blade_ms'],reference['photo']['edge']['ms'],
               reference['photo']['blade']['ms']]
    return dict(pixels=photo['digest'],stamp=pose['stamp'],candidate=cross.evidence(pose),
                reference=cross.evidence(reference),compatible=row['compatible'],ok=bool(good),
                issue=timing['issue'],stage=stage,edge_ok=bool(angle['ok'] and solver),
                tip_mm=assisted.get('tip_mm'),target_mm=assisted.get('target_mm'),
                vector_mm=assisted.get('vector_mm'),read_ms=elapsed,memory_ns=timing['ns']['wall'])


def position(config,solve):
    return 1000.*config[0].pose(trend.vision.array(solve['q'],(6,)))[:,3]


def evaluate(plateau,config,frame,window,side,view,frames,measurements,proposal):
    check([r['photo']['digest'] for r in frames] == proposal['images']
          and [r['stamp'] for r in frames] == proposal['stamps'] and len(window) == 32
          and proposal == dict(forecast.propose(config,view['rotation'],frames),
                               elapsed_ns=proposal['elapsed_ns']),'forecast changed')
    targets = 500.*(window[:,2,11]+window[:,3,12])-3.10*frame[1]
    errors = jump = revised = None
    stage = dict(ok=False,issue=proposal['issue'])
    if frames[-1]['estimate']['compatible']:
        point = position(config,frames[-1]['estimate']['optical'])
        errors = np.linalg.norm(targets-point,axis=1).tolist()
        if frames[1]['estimate']['compatible']:
            jump = float(np.linalg.norm(point-position(config,frames[1]['estimate']['optical'])))
    if proposal['compatible']:
        stage = entry.assess(config,proposal,'forecast',side,frame)
        estimate = position(config,proposal['forecast'])
        revised = np.linalg.norm(targets-estimate,axis=1).tolist()
    return dict(index=plateau,proposal=proposal,stage=stage,jump_mm=jump,fixed_mm=errors,trend_mm=revised,
                drift_mm=np.linalg.norm(targets-targets[0],axis=1).tolist(),observations=measurements)


def station_score(slot,config,edge,blade):
    frame,log,nodes,sides,support,coverage = physical(slot)
    view = forecast.station(slot)
    chains = [read(PRED/f'{slot}_{i:02d}.json') for i in range(COUNT)]
    check(all(list(r['frames']) == KEYS and len(r['forecasts']) == 3 for r in chains),
          'missing prediction')
    folder = OUT/slot
    initial = np.asarray(read(folder/'uncut.json'))
    observed,clocks = [[] for _ in chains],[]
    for key,i,token,arrays,primary in forecast.frames(slot):
        row = chains[i]['frames'][key]
        forecast.bind(row,token,primary)
        meta = dict(log['captures'][key],key=key,slot=slot)
        reference = independent(arrays,token,np.asarray(primary['joints']),view,config,edge,blade)
        record = spatial(config,view,meta,row,reference,frame,sides[key])
        observed[i].append(dict(record,key=key,draw=i))
        if i == 0:
            check(row == {k:primary[k] for k in trend.INPUT},'replaced live draw')
            camera.validate_clock(primary['host_ns'],row['timing'])
            clocks.append(dict(key=key,pixels=token,stamp=primary['stamp'],host_ns=primary['host_ns'],
                               timing=row['timing'],shadow=log['shadow'][key],guard=log['guard_pairs'][key],
                               image=meta['sha256']))
            original = cross.check.assess(config,folder,log,key,dict(row['photo'],sha256=meta['sha256']),
                                      dict(row['estimate'],sha256=meta['sha256']),frame,initial)
            check(all(record[k] == original[k] for k in ('ok','compatible','stage')),
                  'anchor differs from original scoring')
        if i == COUNT-1:
            print('checked',slot,key,flush=True)
    cases = []
    for i,chain in enumerate(chains):
        for level,proposal in enumerate(chain['forecasts']):
            first = 3*level
            last = first+2
            step = log['stops'][last]['step']
            check(log['holds'][level]['end'] == step+31,'incomplete window')
            frames = [chain['frames'][key] for key in KEYS[first:last+1]]
            result = evaluate(level,config,frame,nodes[step:step+32],sides[KEYS[last]][2],view,
                              frames,observed[i][first:last+1],proposal)
            cases.append(dict(result,draw=i))
    return dict(support=support,coverage=coverage,clocks=clocks,rows=cases)


def digest(value):
    return isinstance(value,str) and len(value) == 64 and len(bytes.fromhex(value)) == 32


def validate_clock(row,obs):
    host,guard,timing = row['host_ns'],row['guard'],row['timing']
    camera.validate_clock(host,timing)
    a,b = guard['packed'],guard['ordinary']
    check(a['stamp'] == b['stamp'] == row['stamp'] == obs['stamp'] == timing['stamp']
          and digest(a['digest']) and a['digest'] == b['digest']
          and 0 < a['ns'] <= host['initial'] and b['ns'] > 0
          and row['key'] == obs['key'] and digest(row['shadow']) and digest(row['image'])
          and timing['image'] == timing['pixels'] == row['pixels'] == obs['pixels']
          and timing['compatible'] == obs['compatible'] and timing['issue'] == obs['issue']
          and timing['ns']['wall'] == obs['memory_ns']
          and [timing['edge_ms'],timing['blade_ms']] == obs['read_ms'][:2],'wrong primary clock')


def curve(values,active,stage,drift):
    check(active == (values is not None),'missing trace')
    if not active:
        return
    v = trend.vision.array(values,(32,))
    check(v.min() >= 0. and abs(v[0]-stage['error_mm']) < 1.e-9
          and (np.abs(v-v[0]) <= drift+1.e-9).all() and (drift <= v+v[0]+1.e-9).all(),'impossible error trajectory')


def eligibility(case):
    observations = case['observations']
    proposal = case['proposal']
    drift = trend.vision.array(case['drift_mm'],(32,))
    check(len(observations) == 3 and drift[0] == 0. and drift.min() >= 0.
          and proposal['images'] == [r['pixels'] for r in observations]
          and proposal['stamps'] == [r['stamp'] for r in observations]
          and np.allclose(np.diff(proposal['stamps']),[5.3,.8],rtol=0.,atol=1.e-8)
          and type(proposal['elapsed_ns']) is int and proposal['elapsed_ns'] > 0,'unbound history')
    previous,last = observations[1:]
    curve(case['fixed_mm'],last['compatible'],last['stage'],drift)
    curve(case['trend_mm'],proposal['compatible'],case['stage'],drift)
    jump = case['jump_mm']
    check((jump is not None) == (previous['compatible'] and last['compatible'])
          and (jump is None or (np.isfinite(jump) and jump >= 0.)),'wrong displacement')
    fixed = bool(previous['ok'] and last['ok'] and jump is not None and jump < .05)
    eligible = bool(fixed and observations[0]['ok'] and proposal['compatible'] and case['stage']['ok']
                    and 0. <= proposal['jump_mm'] < .05
                    and np.linalg.norm(trend.vision.array(proposal['offset_mm'],(3,))) < .05)
    return fixed,eligible


def window(case,allowed,end):
    def maximum(name):
        trace = case[name]
        return None if trace is None or end > 31 else max(trace[:end+1])
    a,b = maximum('fixed_mm'),maximum('trend_mm')
    left = bool(allowed[0] and a is not None and a < .05)
    right = bool(allowed[1] and b is not None and b < .05)
    return dict(fixed=left,trend=right,gain=right and not left,loss=left and not right,
                fixed_mm=a,trend_mm=b,overrun=end>31,end=end)


def comparison(rows):
    def maximum(name):
        return max((r[name] for r in rows if r[name] is not None),default=None)
    return dict(n=len(rows),fixed_max_mm=maximum('fixed_mm'),trend_max_mm=maximum('trend_mm'),
                **{k:sum(row[k] for row in rows) for k in ('fixed','trend','gain','loss','overrun')})


def clocks(ns):
    check(all(type(t) is int and t > 0 for t in ns),'missing clock')
    return dict(n=len(ns),within_100=sum(t <= 100_000_000 for t in ns),
                within_200=sum(t <= 200_000_000 for t in ns),
                median_ms=float(np.median(ns))/1.e6,max_ms=max(ns)/1.e6)


def aggregate(rows):
    observations = [obs for r in rows for obs in r['observations']]
    timed = [r for r in rows if 'measured' in r]
    counts = {str(h):comparison([r[h] for r in rows]) for h in HORIZONS}
    counts['measured'] = comparison([r['measured'] for r in timed])
    return dict(samples=len(observations),correct=sum(r['ok'] for r in observations),
                matched=sum(r['candidate'] == r['reference'] for r in observations),
                abstained=sum(not r['compatible'] for r in observations),
                false_accepts=sum(r['compatible'] and not r['ok'] for r in observations),
                late=sum(max(r['read_ms']) > 200. for r in observations),
                late_calls=sum(t > 200. for r in observations for t in r['read_ms']),
                forecasts=len(rows),eligible=sum(r['eligible'] for r in rows),
                forecast_abstained=sum(not r['proposed'] for r in rows),
                forecast_false_accepts=sum(r['proposed'] and not r['eligible'] for r in rows),
                comparison=counts)


def summarize(data):
    check(list(data) == SLOTS,'missing station')
    previous = read(CONTROL/'scores.json')
    seen,rows,host,memory,extra,extended = set(),[],[],[],[],[]
    groups = {}
    for slot,group in data.items():
        support = group['support']
        captures = group['clocks']
        coverage = group['coverage']
        check(support == previous[slot]['support'] and support['steps'] == 891
              and all(support[k]['min_deep_nodes'] >= 2 and support[k]['retained'] >= 3
                      for k in ('psm1','psm3'))
              and list(coverage) == [r['key'] for r in captures] == KEYS
              and all(coverage[KEYS[i+3]] >= .5 and coverage[KEYS[i+3]]-coverage[KEYS[i]] >= .30
                      for i in (0,2)),'wrong fixture')
        check([(r['draw'],r['index']) for r in group['rows']] ==
              [(i,j) for i in range(COUNT) for j in range(3)],'missing plateau or draw')
        baselines = group['rows'][:3]
        for case in group['rows']:
            i,level = case['draw'],case['index']
            first = level*3
            check(case['drift_mm'] == baselines[level]['drift_mm'],'trajectory differs by draw')
            for j,obs in enumerate(case['observations'],first):
                clock = captures[j]
                durations = trend.vision.array(obs['read_ms'],(4,))
                check(obs['draw'] == i and obs['key'] == clock['key'] and obs['stamp'] == clock['stamp']
                      and durations.min() >= 0. and obs['pixels'] not in seen
                      and all(digest(obs[k]) for k in ('candidate','reference','pixels'))
                      and (not obs['ok'] or (obs['compatible'] and obs['edge_ok'] and obs['stage']['ok']
                           and not obs['issue'] and max(obs[k+'_mm'] for k in ('tip','target','vector')) < .05)),
                      'inconsistent exposure')
                seen.add(obs['pixels'])
                if i == 0:
                    validate_clock(clock,obs)
                    memory.append(obs['memory_ns'])
                    host.append(clock['host_ns']['total'])
                else:
                    extra.append(obs['memory_ns'])
            allowed = eligibility(case)
            record = dict(slot=slot,level=level,observations=case['observations'],
                          proposed=case['proposal']['compatible'],eligible=allowed[1])
            for h in HORIZONS:
                record[h] = window(case,allowed,h)
            if i == 0:
                elapsed = captures[first+2]['host_ns']['total']+case['proposal']['elapsed_ns']
                extended.append(elapsed)
                record['measured'] = window(case,allowed,15+(elapsed+49_999_999)//50_000_000)
            rows.append(record)
        groups[slot] = [aggregate([r for r in rows if r['slot'] == slot and r['level'] == j])
                        for j in range(3)]
    check(len(seen) == 288 and len(rows) == 96 and len(host) == len(memory) == 18
          and len(extended) == 6 and len(extra) == 270,'missing observations or timings')
    stats = aggregate(rows)
    comparison = stats['comparison']
    optical = (stats['correct'] == stats['matched'] == 288 and stats['late'] == 0
               and stats['false_accepts'] == 0)
    worst = comparison['31']
    geometry = (optical and stats['eligible'] == 96 and not stats['forecast_false_accepts']
                and all(r['trend'] == r['n'] and not r['loss'] for r in comparison.values())
                and worst['trend_max_mm'] < worst['fixed_max_mm'])
    timing = dict(host=clocks(host),memory=clocks(memory),additional=clocks(extra),extended=clocks(extended))
    deadline = all(t['within_100'] == t['n'] for t in timing.values())
    return dict(**stats,by_station_plateau=groups,timing=timing,mechanics=True,
                optical=optical,geometric=geometry,deadline=deadline,passed=geometry and deadline)


def score(pin):
    start = registration(pin)
    AUDIT.mkdir(exist_ok=False)
    write(AUDIT/'start.json',start)
    constants = entry.archive.constants()
    config = sag.reach.constants()
    with (sag.direction.sensor.channel(*constants) as edge,cross.hold.sensor.channel(*constants) as blade):
        data = {s:station_score(s,config,edge,blade) for s in SLOTS}
    report = summarize(data)
    check(registration(pin) == start,'changed observations or predictions')
    write(AUDIT/'scores.json',data)
    write(AUDIT/'summary.json',dict(**report,start=sha(AUDIT/'start.json'),scores=sha(AUDIT/'scores.json'),
          new_families=0,live_shutters=18,additional_memory_only=270,online_control=False,
          motion_authority=False,qualification=False,proposed_stage_executed=False))
    print(sha(AUDIT/'summary.json'),{k:v for k,v in report.items() if k != 'by_station_plateau'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin',required=True)
    score(parser.parse_args().pin)
